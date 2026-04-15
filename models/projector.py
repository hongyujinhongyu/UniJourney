"""Feature Projector for UniUGP.

A lightweight two-layer MLP that projects features from one dimensionality
to another (e.g. vision encoder output -> language model hidden size).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FeatureProjector(nn.Module):
    """Two-layer MLP projection head with GELU activation.

    Maps an input feature tensor of dimension ``in_dim`` to an output
    feature tensor of dimension ``out_dim`` via an intermediate hidden
    representation of dimension ``hidden_dim``.

    Args:
        in_dim: Dimensionality of the input features.
        out_dim: Dimensionality of the output features.
        hidden_dim: Dimensionality of the hidden layer.  Defaults to
            ``2 * in_dim`` when *None*.
        dropout: Dropout probability applied after the hidden layer.
            Defaults to 0.1.
        layer_norm: If ``True``, applies ``LayerNorm`` to both the input
            and the output.  Defaults to ``True``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()

        if hidden_dim is None:
            hidden_dim = 2 * in_dim

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

        self.layer_norm = layer_norm
        if layer_norm:
            self.input_norm = nn.LayerNorm(in_dim)
            self.output_norm = nn.LayerNorm(out_dim)

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize weights with Xavier uniform and biases to zero."""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input features.

        Args:
            x: Input tensor of shape ``(..., in_dim)``.  The leading
                dimensions are arbitrary (e.g. ``[B, S, in_dim]`` for a
                sequence or ``[B, in_dim]`` for a single vector).

        Returns:
            Projected tensor of shape ``(..., out_dim)``.
        """
        if self.layer_norm:
            x = self.input_norm(x)

        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)

        if self.layer_norm:
            x = self.output_norm(x)

        return x
