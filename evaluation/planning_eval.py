"""Evaluate the planning expert on trajectory prediction.

Runs the planning expert on a dataset of planning samples and reports
ADE, FDE, and collision rate metrics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from evaluation.metrics.l2_distance import compute_ade, compute_fde
from evaluation.metrics.collision_rate import compute_collision_rate

logger = logging.getLogger(__name__)


def evaluate_planning(
    model: Any,
    dataloader: Any,
    device: torch.device = torch.device("cpu"),
    obstacles: Optional[List[Tuple[float, float, float, float]]] = None,
) -> Dict[str, float]:
    """Evaluate the planning expert.

    Args:
        model: A :class:`UniUGP` model instance.
        dataloader: DataLoader yielding batches of planning samples.
            Each batch should have ``pixel_values``, ``past_waypoints``,
            ``past_velocity``, ``nav_command`` (or ``navigation_command``),
            and ``future_trajectory`` (or ``target_trajectory``).
        device: Device for inference.
        obstacles: Optional list of obstacle bounding boxes for collision
            rate computation.  Each box is ``(x_min, y_min, x_max, y_max)``.

    Returns:
        Dictionary with ``"ade"``, ``"fde"``, and ``"collision_rate"`` scores.
    """
    model.eval()

    all_pred_trajectories: List[torch.Tensor] = []
    all_gt_trajectories: List[torch.Tensor] = []

    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            past_waypoints = batch["past_waypoints"].to(device)
            past_velocity = batch.get("past_velocity")
            if past_velocity is not None:
                past_velocity = past_velocity.to(device)

            # Handle nav_command vs navigation_command key naming
            nav_command = batch.get("navigation_command") or batch.get("nav_command")
            if nav_command is not None:
                nav_command = nav_command.to(device)

            # Get GT trajectory (handle both key names)
            gt_traj = batch.get("target_trajectory") or batch.get("future_trajectory")
            if gt_traj is not None:
                gt_traj = gt_traj.to(device)

            # Vision features
            vision_feats = model.vision_encoder(pixel_values)

            # Planning inference
            planning_out = model.planning_expert(
                vision_features=vision_feats,
                past_waypoints=past_waypoints,
                past_velocity=past_velocity if past_velocity is not None else torch.zeros_like(past_waypoints),
                navigation_command=nav_command,
            )

            if "trajectory" in planning_out:
                all_pred_trajectories.append(planning_out["trajectory"].cpu())
            if gt_traj is not None:
                all_gt_trajectories.append(gt_traj.cpu())

    if not all_pred_trajectories or not all_gt_trajectories:
        logger.warning("No trajectories collected for evaluation.")
        return {"ade": 0.0, "fde": 0.0, "collision_rate": 0.0, "num_samples": 0}

    pred_cat = torch.cat(all_pred_trajectories, dim=0)
    gt_cat = torch.cat(all_gt_trajectories, dim=0)

    # Ensure same number of samples
    n = min(pred_cat.shape[0], gt_cat.shape[0])
    pred_cat = pred_cat[:n]
    gt_cat = gt_cat[:n]

    # Compute metrics
    ade = compute_ade(pred_cat, gt_cat)
    fde = compute_fde(pred_cat, gt_cat)

    metrics: Dict[str, float] = {
        "ade": ade,
        "fde": fde,
        "num_samples": n,
    }

    # Collision rate
    if obstacles is not None:
        collision_rate = compute_collision_rate(pred_cat, obstacles)
        metrics["collision_rate"] = collision_rate
    else:
        metrics["collision_rate"] = 0.0

    logger.info("Planning evaluation: %s", metrics)
    return metrics
