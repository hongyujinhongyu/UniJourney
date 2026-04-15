"""Mixture-of-Tokens (MoT) encoder for navigation context.

Encodes past waypoints, past velocities, and navigation commands into a
compact set of context tokens using mode-specific embeddings and a
Transformer encoder.  The output tokens can be consumed by downstream
modules (e.g. FlowMatchingNetwork, LLM adapters).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class MixtureOfTokens(nn.Module):
    """Mixture-of-Tokens encoder for navigation context.

    Each input modality (past waypoints, past velocities, navigation
    command) is projected into the shared ``d_model`` space.  Mode
    embeddings are added so that the Transformer can attend differently
    to different modalities.

    The Transformer encoder produces ``seq_len`` output tokens, where
    ``seq_len = 2 * waypoint_seq_len + 1`` (waypoints + velocities + command).

    Args:
        d_model: Dimensionality of the shared embedding space.
        n_heads: Number of attention heads in the Transformer.
        n_layers: Number of Transformer encoder layers.
        n_modes: Number of modality modes (used for mode embeddings).
        waypoint_dim: Dimensionality of each waypoint (2 for x, y).
        waypoint_seq_len: Length of the past waypoint/velocity sequence.
            Defaults to 16.
        dropout: Dropout probability.  Defaults to 0.1.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        n_modes: int = 4,
        waypoint_dim: int = 2,
        waypoint_seq_len: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_modes = n_modes
        self.waypoint_dim = waypoint_dim
        self.waypoint_seq_len = waypoint_seq_len
        self.dropout_rate = dropout

        # Sequence length: waypoint_seq_len (waypoints) + waypoint_seq_len (velocities) + 1 (command)
        self.seq_len = 2 * waypoint_seq_len + 1

        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )
        self.dim_per_head = d_model // n_heads

        # Mode embeddings: one learned vector per modality type
        self.mode_embeddings = nn.Embedding(n_modes, d_model)

        # Learnable position embeddings for the full sequence
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, self.seq_len, d_model)
        )

        # Input projections for each modality
        self.waypoint_encoder = nn.Linear(waypoint_dim, d_model)
        self.velocity_encoder = nn.Linear(waypoint_dim, d_model)

        # Navigation command embedding: uses n_modes vocabulary size
        self.command_embeddings = nn.Embedding(n_modes, d_model)
        self.command_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, d_model),
        )

        # Layer norms for each modality after projection
        self.waypoint_norm = nn.LayerNorm(d_model)
        self.velocity_norm = nn.LayerNorm(d_model)
        self.command_norm = nn.LayerNorm(d_model)

        # Transformer encoder stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Final output layer norm
        self.output_norm = nn.LayerNorm(d_model)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize all learnable parameters."""
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        nn.init.normal_(self.mode_embeddings.weight, std=0.02)
        nn.init.normal_(self.command_embeddings.weight, std=0.02)
        nn.init.xavier_uniform_(self.waypoint_encoder.weight)
        nn.init.zeros_(self.waypoint_encoder.bias)
        nn.init.xavier_uniform_(self.velocity_encoder.weight)
        nn.init.zeros_(self.velocity_encoder.bias)

    def forward(
        self,
        past_waypoints: torch.Tensor,
        past_velocity: torch.Tensor,
        nav_command: torch.Tensor,
    ) -> torch.Tensor:
        """Encode navigation context into context tokens.

        Args:
            past_waypoints: Past waypoint coordinates,
                shape ``[B, waypoint_seq_len, waypoint_dim]``.
            past_velocity: Past velocity vectors,
                shape ``[B, waypoint_seq_len, waypoint_dim]``.
            nav_command: Navigation command indices,
                shape ``[B]`` with integer values in ``[0, n_modes)``.

        Returns:
            Context token tensor of shape ``[B, seq_len, d_model]``,
            where ``seq_len = 2 * waypoint_seq_len + 1``.
        """
        B = past_waypoints.shape[0]
        device = past_waypoints.device
        dtype = past_waypoints.dtype

        # Project waypoints: [B, S, waypoint_dim] -> [B, S, d_model]
        wp_emb = self.waypoint_norm(self.waypoint_encoder(past_waypoints))

        # Project velocities: [B, S, waypoint_dim] -> [B, S, d_model]
        vel_emb = self.velocity_norm(self.velocity_encoder(past_velocity))

        # Embed navigation command: [B] -> [B, d_model] -> [B, 1, d_model]
        cmd_emb = self.command_embeddings(nav_command)  # [B, d_model]
        cmd_emb = self.command_proj(cmd_emb)
        cmd_emb = self.command_norm(cmd_emb).unsqueeze(1)  # [B, 1, d_model]

        # Add mode embeddings to each modality
        # Mode 0: waypoints, Mode 1: velocities, Mode 2: command
        wp_mode = self.mode_embeddings(
            torch.zeros(B, self.waypoint_seq_len, device=device, dtype=torch.long)
        )
        vel_mode = self.mode_embeddings(
            torch.ones(B, self.waypoint_seq_len, device=device, dtype=torch.long)
        )
        cmd_mode = self.mode_embeddings(
            2 * torch.ones(B, 1, device=device, dtype=torch.long)
        )

        # Combine content + mode embeddings
        wp_tokens = wp_emb + wp_mode
        vel_tokens = vel_emb + vel_mode
        cmd_tokens = cmd_emb + cmd_mode

        # Concatenate into a single sequence: [B, seq_len, d_model]
        tokens = torch.cat([wp_tokens, vel_tokens, cmd_tokens], dim=1)

        # Add position embeddings
        tokens = tokens + self.position_embeddings[:, : tokens.shape[1], :]

        # Pass through Transformer encoder
        tokens = self.transformer(tokens)

        # Final layer norm
        tokens = self.output_norm(tokens)

        return tokens
