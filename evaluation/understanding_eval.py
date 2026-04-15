"""Evaluate the understanding expert on QA tasks.

Runs the understanding expert on a dataset of QA samples and reports
exact match and keyword match accuracy.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from evaluation.metrics.accuracy import exact_match_accuracy, keyword_match_accuracy

logger = logging.getLogger(__name__)


def evaluate_understanding(
    model: Any,
    dataloader: Any,
    device: torch.device = torch.device("cpu"),
    max_new_tokens: int = 128,
) -> Dict[str, float]:
    """Evaluate the understanding expert.

    Args:
        model: A :class:`UniUGP` model instance.
        dataloader: DataLoader yielding batches of understanding samples.
            Each batch should have ``pixel_values``, ``input_ids``,
            ``attention_mask``, and ``answer`` (list of reference strings).
        device: Device for inference.
        max_new_tokens: Maximum tokens to generate per sample.

    Returns:
        Dictionary with ``"exact_match"`` and ``"keyword_match"`` scores.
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
            vision_cond = model.vision_to_understanding(vision_feats)

            # Generate text
            batch_size = pixel_values.shape[0]
            for i in range(batch_size):
                ids_i = input_ids[i:i+1]
                mask_i = attention_mask[i:i+1] if attention_mask is not None else None
                cond_i = vision_cond[i:i+1]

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
    # Ensure same length
    min_len = min(len(all_predictions), len(all_references))
    predictions = all_predictions[:min_len]
    references = all_references[:min_len]

    exact_acc = exact_match_accuracy(predictions, references)
    keyword_acc = keyword_match_accuracy(predictions, references)

    metrics = {
        "exact_match": exact_acc,
        "keyword_match": keyword_acc,
        "num_samples": min_len,
    }

    logger.info("Understanding evaluation: %s", metrics)
    return metrics
