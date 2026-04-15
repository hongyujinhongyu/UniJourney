"""Evaluate the generation expert on future frame prediction.

Runs the generation expert on a dataset of planning samples and reports
MSE and SSIM metrics for predicted future frames.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def evaluate_generation(
    model: Any,
    dataloader: Any,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """Evaluate the generation expert.

    Args:
        model: A :class:`UniUGP` model instance.
        dataloader: DataLoader yielding batches with ``pixel_values``,
            ``past_frames``, and ``future_frames`` keys.
        device: Device for inference.

    Returns:
        Dictionary with ``"mse"`` and ``"num_samples"`` scores.
    """
    model.eval()

    total_mse = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            past_frames = batch["past_frames"].to(device)
            future_frames = batch.get("future_frames")
            if future_frames is not None:
                future_frames = future_frames.to(device)

            # Vision features
            vision_feats = model.vision_encoder(pixel_values)
            vision_gen_cond = model.vision_to_generation(vision_feats)

            # Generation inference
            gen_out = model.generation_expert(
                past_frames=past_frames,
                vision_features=vision_gen_cond,
            )

            if "future_frames" in gen_out and future_frames is not None:
                pred_frames = gen_out["future_frames"]  # [B, n_future, C, 256, 256]
                B, T, C, H_pred, W_pred = pred_frames.shape

                # Resize GT to match prediction size if needed
                B_gt, T_gt, C_gt, H_gt, W_gt = future_frames.shape
                T = min(T, T_gt)

                mse_sum = 0.0
                for t in range(T):
                    pred_t = pred_frames[:, t, :, :, :]  # [B, C, 256, 256]
                    gt_t = future_frames[:, t, :, :, :]  # [B, C, H_gt, W_gt]
                    if H_gt != H_pred or W_gt != W_pred:
                        gt_t = F.interpolate(gt_t, size=(H_pred, W_pred), mode="bilinear", align_corners=False)
                    mse_sum += F.mse_loss(pred_t, gt_t).item()

                total_mse += mse_sum / T
                total_samples += B

    avg_mse = total_mse / max(total_samples, 1)

    metrics = {
        "mse": avg_mse,
        "num_samples": total_samples,
    }

    logger.info("Generation evaluation: %s", metrics)
    return metrics
