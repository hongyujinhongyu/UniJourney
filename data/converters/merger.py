"""
Merge multiple per-task JSON files into a single unified JSONL file.

The merger reads JSON files containing sample dicts, normalises their fields,
and writes them out as one JSONL file where each line is assigned a ``stage``
field corresponding to the task type.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Mapping from task type to training stage.
_TASK_TO_STAGE: Dict[str, int] = {
    "small_object": 1,
    "accident_prediction": 1,
    "accident_relationship": 1,
    "trajectory_planning": 2,
    "causal_cot": 3,
    "instruction_following": 4,
}


def merge_to_jsonl(
    input_paths: List[str],
    output_path: str,
    stage_override: Optional[int] = None,
) -> int:
    """Merge multiple JSON files into a single unified JSONL.

    Each input file may contain either a single JSON object or a JSON array of
    objects.  Objects are written line-by-line to *output_path*.  If a sample
    already has a ``"stage"`` field it is preserved (unless *stage_override* is
    set).  Otherwise, the stage is inferred from the ``"task"`` field using
    :data:`_TASK_TO_STAGE`.

    Parameters
    ----------
    input_paths : list[str]
        Paths to the input JSON files.
    output_path : str
        Destination JSONL file path.
    stage_override : int, optional
        If provided, all samples are assigned this stage value regardless of
        their task type.

    Returns
    -------
    int
        Total number of samples written.
    """
    total_samples = 0

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out_fh:
        for path in input_paths:
            if not os.path.isfile(path):
                logger.warning("Input file not found, skipping: %s", path)
                continue

            logger.info("Processing '%s' ...", path)

            with open(path, "r", encoding="utf-8") as in_fh:
                raw = json.load(in_fh)

            # Normalise to a list of dicts.
            if isinstance(raw, dict):
                items: List[Dict[str, Any]] = [raw]
            elif isinstance(raw, list):
                items = raw
            else:
                logger.warning("Unexpected type in '%s': %s -- skipping.", path, type(raw))
                continue

            for item in items:
                sample = dict(item)  # shallow copy

                # Assign stage.
                if stage_override is not None:
                    sample["stage"] = stage_override
                elif "stage" not in sample:
                    task = sample.get("task", "")
                    if task in _TASK_TO_STAGE:
                        sample["stage"] = _TASK_TO_STAGE[task]
                    else:
                        logger.warning(
                            "Unknown task '%s' for sample '%s'; defaulting to stage 1.",
                            task, sample.get("id", "<unknown>"),
                        )
                        sample["stage"] = 1

                out_fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
                total_samples += 1

    logger.info(
        "Merged %d samples from %d file(s) -> '%s'.",
        total_samples, len(input_paths), output_path,
    )
    return total_samples
