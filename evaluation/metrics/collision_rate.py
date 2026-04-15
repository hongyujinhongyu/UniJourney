"""Collision rate metric for trajectory evaluation.

Checks whether predicted trajectories intersect with obstacle bounding boxes.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import torch


def compute_collision_rate(
    pred: Union[torch.Tensor, np.ndarray],
    obstacles: List[Tuple[float, float, float, float]],
    threshold: float = 0.5,
    vehicle_radius: float = 1.0,
) -> float:
    """Compute collision rate for predicted trajectories.

    For each predicted trajectory, checks if any waypoint falls within
    ``threshold`` distance of any obstacle bounding box (expanded by
    ``vehicle_radius``).  The collision rate is the fraction of trajectories
    that have at least one collision.

    Args:
        pred: Predicted trajectories, shape ``[B, horizon, 2]`` or
            ``[horizon, 2]``.
        obstacles: List of obstacle bounding boxes, each a tuple
            ``(x_min, y_min, x_max, y_max)`` in the same coordinate frame
            as the trajectories.
        threshold: Distance threshold for collision detection (default 0.5).
            A collision is flagged when the minimum distance from a waypoint
            to an obstacle edge is less than this threshold.
        vehicle_radius: Additional safety margin around the vehicle
            (default 1.0 meter).

    Returns:
        Collision rate as a float in ``[0, 1]`` (lower is better).
    """
    pred = _to_numpy(pred)

    if pred.ndim == 2:
        pred = pred[np.newaxis]  # [1, horizon, 2]

    B = pred.shape[0]
    n_collisions = 0

    for b in range(B):
        traj = pred[b]  # [horizon, 2]
        if _trajectory_has_collision(traj, obstacles, threshold, vehicle_radius):
            n_collisions += 1

    return n_collisions / max(B, 1)


def _trajectory_has_collision(
    trajectory: np.ndarray,
    obstacles: List[Tuple[float, float, float, float]],
    threshold: float,
    vehicle_radius: float,
) -> bool:
    """Check if a single trajectory collides with any obstacle."""
    for t in range(trajectory.shape[0]):
        x, y = trajectory[t]
        for (ox_min, oy_min, ox_max, oy_max) in obstacles:
            # Expand obstacle by vehicle radius
            ex_min = ox_min - vehicle_radius
            ey_min = oy_min - vehicle_radius
            ex_max = ox_max + vehicle_radius
            ey_max = oy_max + vehicle_radius

            # Check if point is inside expanded obstacle
            if ex_min - threshold <= x <= ex_max + threshold and \
               ey_min - threshold <= y <= ey_max + threshold:
                return True
    return False


def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Convert to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.cpu().detach().numpy()
    return np.asarray(x)
