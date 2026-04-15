"""L2 distance metrics for trajectory evaluation.

Provides Average Displacement Error (ADE) and Final Displacement Error (FDE)
between predicted and ground-truth trajectories.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch


def compute_ade(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Average Displacement Error (ADE).

    ADE is the mean L2 distance between predicted and ground-truth waypoints
    averaged over all time steps.

    Args:
        pred: Predicted trajectory, shape ``[B, horizon, 2]`` or
            ``[horizon, 2]``.
        gt: Ground-truth trajectory, same shape as *pred*.

    Returns:
        Scalar ADE value (lower is better).
    """
    pred = _to_numpy(pred)
    gt = _to_numpy(gt)

    if pred.ndim == 2:
        pred = pred[np.newaxis]  # [1, horizon, 2]
    if gt.ndim == 2:
        gt = gt[np.newaxis]

    # L2 distance per timestep: [B, horizon]
    l2 = np.sqrt(np.sum((pred - gt) ** 2, axis=-1))

    # Mean over timesteps, then mean over batch
    return float(np.mean(l2))


def compute_fde(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Final Displacement Error (FDE).

    FDE is the L2 distance between the last predicted and ground-truth
    waypoints.

    Args:
        pred: Predicted trajectory, shape ``[B, horizon, 2]`` or
            ``[horizon, 2]``.
        gt: Ground-truth trajectory, same shape as *pred*.

    Returns:
        Scalar FDE value (lower is better).
    """
    pred = _to_numpy(pred)
    gt = _to_numpy(gt)

    if pred.ndim == 2:
        pred = pred[np.newaxis]
    if gt.ndim == 2:
        gt = gt[np.newaxis]

    # L2 distance at the last timestep: [B]
    l2_final = np.sqrt(np.sum((pred[:, -1, :] - gt[:, -1, :]) ** 2, axis=-1))

    return float(np.mean(l2_final))


def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Convert to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.cpu().detach().numpy()
    return np.asarray(x)
