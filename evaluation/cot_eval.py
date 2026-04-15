"""Evaluate CoT reasoning on chain-of-thought tasks.

Runs the understanding expert (with planning conditioning) on CoT samples
and reports keyword accuracy metrics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from evaluation.metrics.accuracy import exact_match_accuracy, keyword_match_accuracy

logger = logging.getLogger(__name__)

# Keywords that indicate correct CoT reasoning
_COT_KEYWORDS = [
    "scene",
    "object",
    "pedestrian",
    "vehicle",
    "trajectory",
    "action",
    "decision",
    "slow",
    "stop",
    "turn",
    "yield",
    "lane",
    "speed",
    "hazard",
    "safety",
]


def evaluate_cot(
    model: Any,
    dataloader: Any,
    device: torch.device = torch.device("cpu"),
    max_new_tokens: int = 256,
) -> Dict[str, float]:
    """Evaluate CoT reasoning.

    Args:
        model: A :class:`UniUGP` model instance.
        dataloader: DataLoader yielding batches of CoT samples.
            Each batch should have ``pixel_values``, ``input_ids``,
            ``attention_mask``, ``answer`` (list of reference strings),
            ``past_waypoints``, ``past_velocity``, and ``nav_command``
            (or ``navigation_command``).
        device: Device for inference.
        max_new_tokens: Maximum tokens to generate per sample.

    Returns:
        Dictionary with ``"exact_match"``, ``"keyword_match"``, and
        ``"cot_keyword_accuracy"`` scores.
    """
    model.eval()

    all_predictions: List[str] = []
    all_references: List[str] = []

    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            # Get vision features
            vision_feats = model.vision_encoder(pixel_values)

            # Run planning to get trajectory conditioning
            past_waypoints = batch.get("past_waypoints")
            past_velocity = batch.get("past_velocity")
            nav_command = batch.get("navigation_command") or batch.get("nav_command")

            if past_waypoints is not None:
                past_waypoints = past_waypoints.to(device)
                if past_velocity is not None:
                    past_velocity = past_velocity.to(device)
                else:
                    past_velocity = torch.zeros_like(past_waypoints)
                if nav_command is not None:
                    nav_command = nav_command.to(device)

                planning_out = model.planning_expert(
                    vision_features=vision_feats,
                    past_waypoints=past_waypoints,
                    past_velocity=past_velocity,
                    navigation_command=nav_command,
                )
                trajectory = planning_out.get("trajectory")
            else:
                trajectory = None

            # Project trajectory to text conditioning
            if trajectory is not None:
                if trajectory.dim() == 3:
                    traj_flat = trajectory.reshape(trajectory.shape[0], -1)
                else:
                    traj_flat = trajectory
                planning_cond = model.planning_to_text(traj_flat)
            else:
                planning_cond = None

            # Combine conditioning
            vision_cond = model.vision_to_understanding(vision_feats)
            if planning_cond is not None:
                combined_cond = vision_cond + planning_cond
            else:
                combined_cond = vision_cond

            # Generate text
            batch_size = pixel_values.shape[0]
            for i in range(batch_size):
                ids_i = input_ids[i:i+1]
                mask_i = attention_mask[i:i+1] if attention_mask is not None else None
                cond_i = combined_cond[i:i+1]

                text = model.understanding_expert.generate(
                    input_ids=ids_i,
                    attention_mask=mask_i,
                    pixel_values=cond_i,
                    max_new_tokens=max_new_tokens,
                )

                all_predictions.append(text.strip())

            # Collect references
            if "answer" in batch:
                answers = batch["answer"]
                if isinstance(answers, (list, tuple)):
                    all_references.extend(answers)
                else:
                    all_references.extend(answers.tolist() if hasattr(answers, 'tolist') else list(answers))

    # Compute metrics
    min_len = min(len(all_predictions), len(all_references))
    predictions = all_predictions[:min_len]
    references = all_references[:min_len]

    exact_acc = exact_match_accuracy(predictions, references)
    keyword_acc = keyword_match_accuracy(predictions, references)
    cot_keyword_acc = keyword_match_accuracy(predictions, references, keywords=_COT_KEYWORDS)

    metrics = {
        "exact_match": exact_acc,
        "keyword_match": keyword_acc,
        "cot_keyword_accuracy": cot_keyword_acc,
        "num_samples": min_len,
    }

    logger.info("CoT evaluation: %s", metrics)
    return metrics
