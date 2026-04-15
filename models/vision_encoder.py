"""
Shared Vision Encoder for UniUGP.

A lightweight 4-layer CNN that extracts a global feature vector from RGB images.
This encoder is shared across the planning and generation experts so that visual
representations are consistent.

The architecture follows a simple Conv2d -> BatchNorm -> ReLU pattern with
progressive channel expansion and spatial downsampling, ending with adaptive
average pooling and a linear projection to the desired output dimension.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SharedVisionEncoder(nn.Module):
    """Shared CNN-based vision encoder.

    Extracts a fixed-size feature vector from an RGB image.  Designed to be
    lightweight so it can run alongside other experts without being a bottleneck.

    Architecture::

        Input  [B, 3, H, W]
          -> Conv(3, 32, 7, stride=2, pad=3) + BN + ReLU      -> [B, 32, H/2, W/2]
          -> Conv(32, 64, 5, stride=2, pad=2) + BN + ReLU     -> [B, 64, H/4, W/4]
          -> Conv(64, 128, 3, stride=2, pad=1) + BN + ReLU    -> [B, 128, H/8, W/8]
          -> Conv(128, 256, 3, stride=2, pad=1) + BN + ReLU   -> [B, 256, H/16, W/16]
          -> AdaptiveAvgPool2d(1)                              -> [B, 256, 1, 1]
          -> Flatten                                           -> [B, 256]
          -> Linear(256, out_dim)                              -> [B, out_dim]

    Args:
        out_dim: Dimensionality of the output feature vector.
        image_size: Expected input image size (used only for documentation;
                    the network is fully convolutional before the adaptive pool).
    """

    def __init__(self, out_dim: int = 256, image_size: int = 224) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.image_size = image_size

        # 4-layer CNN backbone
        self.features = nn.Sequential(
            # Layer 1: [B, 3, H, W] -> [B, 32, H/2, W/2]
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 2: [B, 32, H/2, W/2] -> [B, 64, H/4, W/4]
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 3: [B, 64, H/4, W/4] -> [B, 128, H/8, W/8]
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Layer 4: [B, 128, H/8, W/8] -> [B, 256, H/16, W/16]
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Global average pooling -> [B, 256]
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Projection head -> [B, out_dim]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize convolutional and linear weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract visual features from an RGB image.

        Args:
            pixel_values: Batch of RGB images, shape ``[B, 3, H, W]``.
                          Values are expected to be in ``[0, 1]`` or
                          ImageNet-normalised.  The network is fully
                          convolutional before the adaptive pool, so *H* and
                          *W* may differ from ``image_size``.

        Returns:
            Feature vector, shape ``[B, out_dim]``.
        """
        # CNN backbone -> [B, 256, H', W']
        x = self.features(pixel_values)

        # Global average pool -> [B, 256, 1, 1]
        x = self.pool(x)

        # Flatten + project -> [B, out_dim]
        x = self.head(x)
        return x
