"""
Cascaded VAE for future frame generation.

Decomposes video prediction into a spatial VAE (encode individual frames into a
compact latent space) and a temporal predictor (forecast future latents given
past latents and optional vision/conditioning features).

Components:
    - :class:`SpatialEncoder` -- ConvNet that maps a single RGB frame to a
      spatial latent tensor of shape ``[B, latent_channels, 32, 32]``.
    - :class:`SpatialDecoder` -- Transposed-ConvNet that reconstructs an RGB
      frame from a spatial latent.
    - :class:`TemporalPredictor` -- Transformer-based forecaster that predicts
      future latent frames given a sequence of past latents and conditioning.
    - :class:`GenerationExpert` -- High-level wrapper that combines all three.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Spatial VAE components
# ---------------------------------------------------------------------------

class SpatialEncoder(nn.Module):
    """Convolutional encoder that maps an RGB frame to a compact latent space.

    progressively downsamples the spatial resolution from the input size
    down to 32x32 through four convolutional stages.  Each stage halves the
    spatial dimensions via stride-2 convolutions.

    Architecture (for input 256x256)::

        [B, 3, 256, 256]
          -> Conv(3, 64, 4, s=2, p=1) + BN + ReLU  -> [B, 64, 128, 128]
          -> Conv(64, 128, 4, s=2, p=1) + BN + ReLU -> [B, 128, 64, 64]
          -> Conv(128, 256, 4, s=2, p=1) + BN + ReLU -> [B, 256, 32, 32]
          -> Conv(256, 64, 1)                        -> [B, 64, 32, 32]

    Args:
        in_channels: Number of input channels (3 for RGB).
        latent_channels: Number of latent channels in the output.
        base_channels: Base channel count for the first conv layer.
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 64,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels

        # 4 downsampling conv layers: 256x256 -> 128 -> 64 -> 32 -> 16 (final conv keeps 32x32)
        self.encoder = nn.Sequential(
            # Stage 1: [B, in_channels, H, W] -> [B, base_channels, H/2, W/2]
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # Stage 2: -> [B, base_channels*2, H/4, W/4]
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # Stage 3: -> [B, base_channels*4, H/8, W/8]
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # Stage 4: -> [B, base_channels*4, H/16, W/16]
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        # Adaptive pool to guarantee exactly 32x32 regardless of input size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((32, 32))

        # Final 1x1 conv to project to latent_channels
        self.final_conv = nn.Conv2d(base_channels * 4, latent_channels, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an RGB frame to spatial latents.

        Args:
            x: Input frame, shape ``[B, in_channels, H, W]``.

        Returns:
            Spatial latent, shape ``[B, latent_channels, 32, 32]``.
        """
        h = self.encoder(x)          # [B, base_channels*4, H/16, W/16]
        h = self.adaptive_pool(h)    # [B, base_channels*4, 32, 32]
        z = self.final_conv(h)       # [B, latent_channels, 32, 32]
        return z


class SpatialDecoder(nn.Module):
    """Convolutional decoder that reconstructs an RGB frame from a latent.

    Upsamples the 32x32 latent back to 256x256 through four transposed
    convolution stages.

    Architecture::

        [B, latent_channels, 32, 32]
          -> Conv(64, 256, 1)                         -> [B, 256, 32, 32]
          -> ConvT(256, 256, 4, s=2, p=1) + BN + ReLU -> [B, 256, 64, 64]
          -> ConvT(256, 128, 4, s=2, p=1) + BN + ReLU -> [B, 128, 128, 128]
          -> ConvT(128, 64, 4, s=2, p=1) + BN + ReLU  -> [B, 64, 256, 256]
          -> ConvT(64, 3, 4, s=2, p=1) + Tanh          -> [B, 3, 256, 256]

    Args:
        latent_channels: Number of input latent channels.
        out_channels: Number of output channels (3 for RGB).
        base_channels: Base channel count (mirrors the encoder).
    """

    def __init__(
        self,
        latent_channels: int = 64,
        out_channels: int = 3,
        base_channels: int = 64,
    ) -> None:
        super().__init__()

        # Initial 1x1 conv to project from latent_channels to base_channels*4
        self.init_conv = nn.Conv2d(latent_channels, base_channels * 4, kernel_size=1)

        # 4 upsampling transposed-conv layers: 32 -> 64 -> 128 -> 256
        self.decoder = nn.Sequential(
            # Stage 1: [B, 256, 32, 32] -> [B, 256, 64, 64]
            nn.ConvTranspose2d(
                base_channels * 4, base_channels * 4,
                kernel_size=4, stride=2, padding=1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # Stage 2: -> [B, 128, 128, 128]
            nn.ConvTranspose2d(
                base_channels * 4, base_channels * 2,
                kernel_size=4, stride=2, padding=1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # Stage 3: -> [B, 64, 256, 256]
            nn.ConvTranspose2d(
                base_channels * 2, base_channels,
                kernel_size=4, stride=2, padding=1, bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # Stage 4: -> [B, out_channels, 256, 256]
            nn.ConvTranspose2d(
                base_channels, out_channels,
                kernel_size=4, stride=2, padding=1, bias=True,
            ),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode spatial latents to an RGB frame.

        Args:
            z: Spatial latent, shape ``[B, latent_channels, 32, 32]``.

        Returns:
            Reconstructed frame, shape ``[B, out_channels, 256, 256]``.
        """
        h = self.init_conv(z)   # [B, 256, 32, 32]
        x = self.decoder(h)     # [B, out_channels, 256, 256]
        return x


# ---------------------------------------------------------------------------
# Temporal predictor
# ---------------------------------------------------------------------------

class TemporalPredictor(nn.Module):
    """Transformer-based temporal forecaster for latent video prediction.

    Takes a sequence of past spatial latents (flattened to vectors), optionally
    conditioned on vision features, and predicts a sequence of future spatial
    latents.

    The flattened spatial latent dimension is
    ``latent_channels * 32 * 32`` (default = 64 * 1024 = 65536).  To keep the
    Transformer tractable, we first project this to ``d_model`` before the
    Transformer, then project back after.

    Args:
        latent_channels: Channels in the spatial latent (from SpatialEncoder).
        d_model: Transformer hidden dimension.
        n_layers: Number of Transformer encoder layers.
        n_heads: Number of attention heads.
        context_dim: Dimensionality of external conditioning (e.g. vision features).
        n_future: Number of future frames to predict.
    """

    def __init__(
        self,
        latent_channels: int = 64,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        context_dim: int = 256,
        n_future: int = 20,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.d_model = d_model
        self.n_future = n_future

        # Flattened spatial latent dimension: latent_channels * 32 * 32
        self.spatial_dim = latent_channels * 32 * 32

        # Input projection: flatten spatial dims -> d_model
        self.input_proj = nn.Linear(self.spatial_dim, d_model)

        # Context conditioning: [B, context_dim] -> [B, d_model]
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Learnable positional encoding for time steps
        self.pos_embed = nn.Parameter(torch.zeros(1, 128, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Learnable query tokens for future prediction
        self.future_queries = nn.Parameter(torch.zeros(1, n_future, d_model))
        nn.init.trunc_normal_(self.future_queries, std=0.02)

        # Transformer encoder (processes past + future queries together)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # Output projection: d_model -> flattened spatial dim
        self.output_proj = nn.Linear(d_model, self.spatial_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        past_latents: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict future latent frames.

        Args:
            past_latents: Encoded past frames (flattened),
                          shape ``[B, T_past, latent_channels * 32 * 32]``.
            context: Optional conditioning features,
                     shape ``[B, context_dim]``.

        Returns:
            Predicted future latent frames (flattened),
            shape ``[B, n_future, latent_channels * 32 * 32]``.
        """
        B, T_past, _ = past_latents.shape

        # Project past latents to d_model -> [B, T_past, d_model]
        past_tokens = self.input_proj(past_latents)

        # Add positional encoding
        past_tokens = past_tokens + self.pos_embed[:, :T_past, :]

        # Add context conditioning (broadcast-add)
        if context is not None:
            ctx_emb = self.context_proj(context)  # [B, d_model]
            past_tokens = past_tokens + ctx_emb.unsqueeze(1)

        # Expand future query tokens -> [B, n_future, d_model]
        future_tokens = self.future_queries.expand(B, -1, -1)

        # Add context to future queries as well
        if context is not None:
            future_tokens = future_tokens + ctx_emb.unsqueeze(1)

        # Concatenate past + future queries
        # -> [B, T_past + n_future, d_model]
        all_tokens = torch.cat([past_tokens, future_tokens], dim=1)

        # Transformer encoding
        encoded = self.transformer(all_tokens)  # [B, T_past + n_future, d_model]

        # Extract only the future token outputs
        future_encoded = encoded[:, T_past:, :]  # [B, n_future, d_model]

        # Project back to spatial latent dimension
        future_latents = self.output_proj(future_encoded)  # [B, n_future, spatial_dim]
        return future_latents


# ---------------------------------------------------------------------------
# Generation Expert (wrapper)
# ---------------------------------------------------------------------------

class GenerationExpert(nn.Module):
    """High-level generation expert that combines spatial VAE + temporal predictor.

    During training, encodes past and future frames, predicts future latents
    from past latents, and returns reconstruction losses.  During inference,
    decodes the predicted future latents into RGB frames.

    Args:
        in_channels: Input image channels (3 for RGB).
        latent_channels: Latent channels in the spatial VAE.
        base_channels: Base channel count for encoder/decoder conv layers.
        d_model: Transformer hidden dimension in the temporal predictor.
        n_layers: Number of Transformer layers.
        n_heads: Number of Transformer attention heads.
        context_dim: Dimensionality of vision conditioning features.
        n_future: Number of future frames to predict.
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 64,
        base_channels: int = 64,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        context_dim: int = 256,
        n_future: int = 20,
    ) -> None:
        super().__init__()
        self.n_future = n_future
        self.latent_channels = latent_channels

        self.spatial_encoder = SpatialEncoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
        )
        self.spatial_decoder = SpatialDecoder(
            latent_channels=latent_channels,
            out_channels=in_channels,
            base_channels=base_channels,
        )
        self.temporal_predictor = TemporalPredictor(
            latent_channels=latent_channels,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            context_dim=context_dim,
            n_future=n_future,
        )

    def _flatten_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Flatten spatial latent: [B, C, 32, 32] -> [B, C*32*32]."""
        return z.reshape(z.shape[0], -1)

    def _unflatten_latent(self, z_flat: torch.Tensor) -> torch.Tensor:
        """Unflatten: [B, C*32*32] -> [B, C, 32, 32]."""
        B = z_flat.shape[0]
        return z_flat.reshape(B, self.latent_channels, 32, 32)

    def forward(
        self,
        past_frames: torch.Tensor,
        vision_features: Optional[torch.Tensor] = None,
        future_frames: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run the generation expert.

        Training mode (``future_frames`` provided):
            Encodes both past and future frames, predicts future latents from
            past latents + conditioning, and returns a loss dict containing:

            - ``'latent_loss'``: MSE between predicted and ground-truth future latents.
            - ``'recon_loss'``: MSE between decoded predictions and ground-truth frames.
            - ``'loss'``: weighted sum of the above.

        Inference mode (``future_frames is None``):
            Returns ``{'future_frames': tensor [B, n_future, C, H, W]}``.

        Args:
            past_frames: Past RGB frames, shape ``[B, T_past, C, H, W]``.
            vision_features: Optional vision conditioning,
                             shape ``[B, context_dim]``.
            future_frames: Optional future RGB frames for supervision,
                           shape ``[B, n_future, C, H, W]``.

        Returns:
            Dictionary with loss values (training) or generated frames (inference).
        """
        B, T_past, C, H, W = past_frames.shape

        # --- Encode past frames ---
        # Reshape for batched encoding: [B*T_past, C, H, W]
        past_flat = past_frames.reshape(B * T_past, C, H, W)
        past_z = self.spatial_encoder(past_flat)       # [B*T_past, latent_channels, 32, 32]
        past_z = past_z.reshape(B, T_past, -1)         # [B, T_past, latent_channels*32*32]

        # --- Predict future latents ---
        pred_future_z_flat = self.temporal_predictor(
            past_latents=past_z,
            context=vision_features,
        )  # [B, n_future, latent_channels*32*32]

        # --- Decode predicted future latents ---
        n_future = pred_future_z_flat.shape[1]
        pred_z = self._unflatten_latent(
            pred_future_z_flat.reshape(B * n_future, -1)
        )  # [B*n_future, latent_channels, 32, 32]
        pred_frames = self.spatial_decoder(pred_z)  # [B*n_future, C, H_out, W_out]
        _, _, H_out, W_out = pred_frames.shape
        pred_frames = pred_frames.reshape(B, n_future, C, H_out, W_out)

        if future_frames is None:
            # Inference mode -- return generated frames
            return {"future_frames": pred_frames}

        # --- Training mode: compute losses ---
        Bf, Tf, Cf, Hf, Wf = future_frames.shape
        future_flat = future_frames.reshape(Bf * Tf, Cf, Hf, Wf)
        future_z = self.spatial_encoder(future_flat)       # [Bf*Tf, latent_channels, 32, 32]
        future_z = future_z.reshape(Bf, Tf, -1)            # [Bf, Tf, latent_channels*32*32]

        # Latent prediction loss (MSE)
        latent_loss = F.mse_loss(pred_future_z_flat, future_z)

        # Reconstruction loss (MSE on decoded frames)
        # Resize ground truth to match decoder output size if needed
        if Hf != H_out or Wf != W_out:
            future_flat_resized = F.interpolate(
                future_flat, size=(H_out, W_out), mode="bilinear", align_corners=False
            )
        else:
            future_flat_resized = future_flat
        recon_loss = F.mse_loss(
            pred_frames.reshape(B * n_future, Cf, H_out, W_out),
            future_flat_resized,
        )

        total_loss = latent_loss + 0.5 * recon_loss

        return {
            "loss": total_loss,
            "latent_loss": latent_loss,
            "recon_loss": recon_loss,
        }
