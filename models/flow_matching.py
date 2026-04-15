"""Optimal Transport Conditional Flow Matching for trajectory generation.

Implements the OT-CFM formulation from *Flow Matching for Generative
Modeling* (Lipman et al., 2023) adapted for 2-D waypoint trajectory
prediction conditioned on a latent context vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatchingNetwork(nn.Module):
    """Optimal Transport Conditional Flow Matching for trajectory generation.

    The model learns a velocity field  v(x_t, t, condition)  that
    transports samples from a standard normal prior to the data
    distribution of 2-D trajectories over *horizon* future waypoints.

    Training loss (OT-CFM):
        1. Sample  t ~ Uniform(0, 1)
        2. Sample  noise ~ N(0, I)  with shape [B, horizon, dim]
        3. Interpolate  x_t = (1 - t) * noise + t * target_trajectory
        4. Predict  v_pred = velocity_net(x_t, t, condition)
        5. Loss = MSE(v_pred, target_trajectory - noise)

    Sampling (Euler integration):
        x_{t_{i+1}} = x_{t_i} + (t_{i+1} - t_i) * v(x_{t_i}, t_i, c)

    Args:
        d_model: Dimensionality of the condition embedding.
        d_cond: Dimensionality of the conditioning vector (must match the
            output of the upstream encoder).
        horizon: Number of future waypoints to predict.  Defaults to 20.
        dim: Dimensionality of each waypoint (2 for x, y).  Defaults to 2.
    """

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        horizon: int = 20,
        dim: int = 2,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.d_cond = d_cond
        self.horizon = horizon
        self.dim = dim

        # Flatten the trajectory for the MLP: each sample is [horizon * dim]
        traj_flat_dim = horizon * dim

        # Time embedding: project scalar t -> d_model
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Condition projection: d_cond -> d_model
        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Velocity network: 4 hidden layers
        # Input = flattened trajectory (horizon*dim) + d_model (time) + d_model (condition)
        self.velocity_net = nn.Sequential(
            nn.Linear(traj_flat_dim + d_model + d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, traj_flat_dim),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize weights with Xavier uniform and biases to zero."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def _velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the conditional velocity field.

        Args:
            x_t: Noisy trajectory at time *t*, shape ``[B, horizon, dim]``.
            t: Time scalar(s), shape ``[B, 1]``.
            condition: Conditioning vector, shape ``[B, d_cond]``.

        Returns:
            Predicted velocity, shape ``[B, horizon, dim]``.
        """
        B = x_t.shape[0]

        # Flatten trajectory: [B, horizon * dim]
        x_flat = x_t.reshape(B, self.horizon * self.dim)

        # Embed time: [B, 1] -> [B, d_model]
        t_emb = self.time_mlp(t)

        # Project condition: [B, d_cond] -> [B, d_model]
        c_emb = self.cond_proj(condition)

        # Concatenate: [B, horizon*dim + d_model + d_model]
        h = torch.cat([x_flat, t_emb, c_emb], dim=-1)

        # Predict velocity: [B, horizon * dim] -> [B, horizon, dim]
        v_flat = self.velocity_net(h)
        v_pred = v_flat.reshape(B, self.horizon, self.dim)

        return v_pred

    def compute_loss(
        self,
        condition: torch.Tensor,
        target_trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the OT-CFM training loss.

        Args:
            condition: Conditioning vector from the upstream encoder,
                shape ``[B, d_cond]``.
            target_trajectory: Ground-truth future trajectory,
                shape ``[B, horizon, dim]``.

        Returns:
            Scalar MSE loss, shape ``[]``.
        """
        B = target_trajectory.shape[0]
        device = target_trajectory.device
        dtype = target_trajectory.dtype

        # Sample t ~ Uniform(0, 1): [B, 1]
        t = torch.rand(B, 1, device=device, dtype=dtype)

        # Sample noise: [B, horizon, dim]
        noise = torch.randn(
            B, self.horizon, self.dim, device=device, dtype=dtype
        )

        # OT-CFM interpolation: x_t = (1 - t) * noise + t * target
        # t has shape [B, 1], broadcast over [B, horizon, dim]
        x_t = (1.0 - t) * noise + t * target_trajectory

        # Target velocity under OT-CFM: v = target - noise
        target_velocity = target_trajectory - noise

        # Predict velocity
        v_pred = self._velocity(x_t, t, condition)

        # MSE loss averaged over batch, horizon, and dim
        loss = F.mse_loss(v_pred, target_velocity)
        return loss

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        n_steps: int = 10,
        return_trajectory: bool = True,
    ) -> torch.Tensor:
        """Generate a trajectory via Euler ODE integration.

        Integrates the learned velocity field from t=0 (noise) to t=1
        (data distribution) using the forward Euler method.

        Args:
            condition: Conditioning vector from the upstream encoder,
                shape ``[B, d_cond]``.
            n_steps: Number of Euler integration steps.  More steps yield
                higher quality at the cost of speed.  Defaults to 10.
            return_trajectory: If ``True``, returns the full sequence of
                intermediate states ``[n_steps+1, B, horizon, dim]``.
                If ``False``, returns only the final sample
                ``[B, horizon, dim]``.  Defaults to ``True``.

        Returns:
            Generated trajectory.  Shape is ``[B, horizon, dim]`` when
            *return_trajectory* is ``False``, otherwise
            ``[n_steps+1, B, horizon, dim]``.
        """
        B = condition.shape[0]
        device = condition.device
        dtype = condition.dtype

        # Start from standard normal noise at t=0
        x = torch.randn(
            B, self.horizon, self.dim, device=device, dtype=dtype
        )

        if return_trajectory:
            trajectory = [x.clone()]

        # Euler integration from t=0 to t=1
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = torch.full((B, 1), step * dt, device=device, dtype=dtype)
            v = self._velocity(x, t, condition)
            x = x + dt * v

            if return_trajectory:
                trajectory.append(x.clone())

        if return_trajectory:
            # Stack: [n_steps+1, B, horizon, dim]
            return torch.stack(trajectory, dim=0)

        return x
