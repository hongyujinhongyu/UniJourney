"""
Planning Expert for UniUGP.

Predicts future 2-D waypoint trajectories conditioned on:
    - Visual features from the shared vision encoder.
    - Past waypoints and velocity information.
    - A discrete navigation command.

The planning expert uses Mixture-of-Tokens (MoT) to encode the past trajectory
and navigation command into a context vector, projects the vision features to
the conditioning dimension, and feeds both into a Flow Matching network that
generates future trajectories.
"""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Dict, Optional

from .flow_matching import FlowMatchingNetwork
from .mot import MixtureOfTokens
from .projector import FeatureProjector

logger = logging.getLogger(__name__)


class PlanningExpert(nn.Module):
    """Trajectory planning expert using MoT + Flow Matching.

    Pipeline::

        past_waypoints [B, T, 2]
        past_velocity  [B, T, 2]
        nav_command    [B,]
            |
            v
        MixtureOfTokens  ->  mot_tokens [B, seq_len, d_model]  ->  mean_pool -> [B, d_model]
            |
        vision_features [B, vision_dim]
            |
            v
        FeatureProjector  ->  vision_cond [B, d_cond]
            |
            v
        Concat & project  ->  fm_condition [B, d_cond]
            |
            v
        FlowMatchingNetwork  ->  loss / trajectory

    Args:
        d_model: Hidden dimension for MoT and internal processing.
        n_heads: Number of attention heads in MoT.
        n_layers: Number of Transformer layers in MoT.
        n_modes: Number of mixture tokens in MoT.
        horizon: Number of future waypoints to predict.
        waypoint_dim: Dimensionality of each waypoint (2 for x, y).
        d_cond: Dimensionality of the flow matching conditioning vector.
        vision_dim: Dimensionality of input vision features (from
                    SharedVisionEncoder).  Defaults to ``d_model``.
        waypoint_seq_len: Length of past waypoint/velocity sequence.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        n_modes: int = 4,
        horizon: int = 20,
        waypoint_dim: int = 2,
        d_cond: int = 256,
        vision_dim: int = 256,
        waypoint_seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.horizon = horizon
        self.waypoint_dim = waypoint_dim
        self.d_cond = d_cond

        # Mixture-of-Tokens encoder for past trajectory + nav command
        self.mot = MixtureOfTokens(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            n_modes=n_modes,
            waypoint_dim=waypoint_dim,
            waypoint_seq_len=waypoint_seq_len,
        )

        # Project vision features to d_cond
        self.vision_projector = FeatureProjector(
            in_dim=vision_dim,
            out_dim=d_cond,
        )

        # Project MoT context (d_model) to d_cond for flow matching
        self.mot_projector = FeatureProjector(
            in_dim=d_model,
            out_dim=d_cond,
        )

        # Project combined context to d_cond
        self.context_fusion = nn.Sequential(
            nn.Linear(d_cond * 2, d_cond),
            nn.GELU(),
            nn.Linear(d_cond, d_cond),
        )

        # Flow Matching network for trajectory generation
        self.flow_matching = FlowMatchingNetwork(
            d_model=d_cond,
            d_cond=d_cond,
            horizon=horizon,
            dim=waypoint_dim,
        )

    def forward(
        self,
        vision_features: torch.Tensor,
        past_waypoints: torch.Tensor,
        past_velocity: torch.Tensor,
        navigation_command: torch.Tensor,
        target_trajectory: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for trajectory prediction.

        Training mode (``target_trajectory`` provided):
            Computes the OT-CFM loss against the ground-truth trajectory.

        Inference mode (``target_trajectory is None``):
            Generates a predicted trajectory via Euler ODE integration.

        Args:
            vision_features: Visual features from SharedVisionEncoder,
                             shape ``[B, vision_dim]``.
            past_waypoints: Past trajectory waypoints,
                            shape ``[B, T, waypoint_dim]``.
            past_velocity: Past velocity at each waypoint,
                           shape ``[B, T, waypoint_dim]``.
            navigation_command: Discrete navigation command indices,
                                shape ``[B]`` of type ``torch.long``.
            target_trajectory: Optional ground-truth future trajectory,
                               shape ``[B, horizon, waypoint_dim]``.

        Returns:
            Training: ``{'loss': scalar_tensor}``
            Inference: ``{'trajectory': tensor [B, horizon, waypoint_dim]}``
        """
        B = vision_features.shape[0]

        # --- MoT encoding: past trajectory + velocity + nav command ---
        mot_tokens = self.mot(
            past_waypoints=past_waypoints,     # [B, T, waypoint_dim]
            past_velocity=past_velocity,       # [B, T, waypoint_dim]
            nav_command=navigation_command,     # [B]
        )  # [B, seq_len, d_model]

        # Mean-pool over sequence to get context: [B, d_model]
        mot_context = mot_tokens.mean(dim=1)

        # --- Vision projection: [B, vision_dim] -> [B, d_cond] ---
        vision_cond = self.vision_projector(vision_features)  # [B, d_cond]

        # --- MoT projection: [B, d_model] -> [B, d_cond] ---
        mot_cond = self.mot_projector(mot_context)  # [B, d_cond]

        # --- Fuse vision + MoT contexts: concat + MLP -> [B, d_cond] ---
        combined = torch.cat([vision_cond, mot_cond], dim=-1)  # [B, d_cond * 2]
        fm_condition = self.context_fusion(combined)  # [B, d_cond]

        if target_trajectory is not None:
            # --- Training: compute flow matching loss ---
            loss = self.flow_matching.compute_loss(
                condition=fm_condition,
                target_trajectory=target_trajectory,
            )
            return {"loss": loss}
        else:
            # --- Inference: sample trajectory ---
            trajectory = self.flow_matching.sample(
                condition=fm_condition,
                n_steps=10,
                return_trajectory=False,
            )  # [B, horizon, waypoint_dim]
            return {"trajectory": trajectory}
