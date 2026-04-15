"""Post-processing utilities for UniUGP inference.

Provides:
- :class:`TrajectorySmoother` -- moving-average smoothing for predicted
  trajectories to reduce jitter and improve drivability.
- :class:`TextParser` -- extract structured output (JSON, keywords, etc.)
  from the raw text produced by the VLM understanding expert.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


class TrajectorySmoother:
    """Apply moving-average smoothing to predicted trajectories.

    Smooths a 2-D waypoint trajectory using a configurable window size.
    This reduces high-frequency jitter in the predicted path, producing
    more realistic and drivable trajectories.

    Args:
        window_size: Number of waypoints in the smoothing window (default 5).
            Must be odd; if even, it is incremented by 1.
        keep_endpoints: If ``True``, the first and last waypoints are kept
            at their original positions (default ``True``).
    """

    def __init__(self, window_size: int = 5, keep_endpoints: bool = True) -> None:
        if window_size % 2 == 0:
            window_size += 1
        self.window_size = window_size
        self.keep_endpoints = keep_endpoints

    def __call__(
        self,
        trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """Smooth a trajectory.

        Args:
            trajectory: Predicted trajectory, shape ``[B, horizon, 2]``
                or ``[horizon, 2]`` or ``[horizon, 2]`` as a numpy array.

        Returns:
            Smoothed trajectory with the same shape and dtype.
        """
        if isinstance(trajectory, np.ndarray):
            arr = torch.from_numpy(trajectory)
            return self._smooth(arr).numpy()

        return self._smooth(trajectory)

    def _smooth(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Core smoothing logic operating on a torch tensor."""
        was_2d = trajectory.dim() == 2
        if was_2d:
            trajectory = trajectory.unsqueeze(0)  # [1, horizon, 2]

        B, H, D = trajectory.shape
        device = trajectory.device
        dtype = trajectory.dtype

        result = trajectory.clone()
        half_w = self.window_size // 2

        for i in range(H):
            if self.keep_endpoints and (i == 0 or i == H - 1):
                continue
            lo = max(0, i - half_w)
            hi = min(H, i + half_w + 1)
            result[:, i, :] = trajectory[:, lo:hi, :].mean(dim=1)

        if was_2d:
            result = result.squeeze(0)

        return result


class TextParser:
    """Parse structured output from VLM-generated text.

    The understanding expert produces free-form text.  This utility extracts
    structured information such as JSON blocks, yes/no answers, and keyword
    matches.

    Args:
        task_type: The task type for this parse (e.g. ``"small_object"``,
            ``"accident_prediction"``).  Determines the parsing strategy.
    """

    def __init__(self, task_type: str = "understanding") -> None:
        self.task_type = task_type

    def __call__(self, text: str) -> Dict[str, Any]:
        """Parse VLM output text into a structured dict.

        Args:
            text: Raw generated text from the understanding expert.

        Returns:
            Dictionary with at least ``"raw_text"`` and ``"answer"`` keys.
            For CoT tasks, also includes ``"reasoning"`` and ``"action"``.
        """
        result: Dict[str, Any] = {
            "raw_text": text,
            "answer": text.strip(),
        }

        # Try to extract JSON
        json_data = self._extract_json(text)
        if json_data is not None:
            result["json"] = json_data
            # For CoT tasks, extract action and reasoning
            if "action_decision" in json_data:
                action = json_data["action_decision"]
                if isinstance(action, dict):
                    result["action"] = action.get("action", "")
                    result["reason"] = action.get("reason", "")
                elif isinstance(action, str):
                    result["action"] = action
            if "scene_analysis" in json_data:
                result["scene_analysis"] = json_data["scene_analysis"]
            if "key_object" in json_data:
                result["key_objects"] = json_data["key_object"]

        # Extract yes/no answer
        result["is_yes"] = self._extract_yes_no(text)

        # Extract choice answer (A, B, C, D)
        result["choice"] = self._extract_choice(text)

        return result

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Try to parse a JSON object from the text.

        Looks for JSON between triple backticks (```json ... ```) or
        the first ``{`` ... ``}`` block.
        """
        # Try fenced JSON block
        match = re.search(r"```json\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try first { ... } block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    def _extract_yes_no(self, text: str) -> Optional[bool]:
        """Extract a yes/no answer from text.

        Returns ``True`` for yes, ``False`` for no, ``None`` if unclear.
        """
        text_lower = text.lower().strip()
        if text_lower.startswith("yes"):
            return True
        if text_lower.startswith("no"):
            return False
        # Check first line
        first_line = text_lower.split("\n")[0].strip()
        if "yes" in first_line and "no" not in first_line:
            return True
        if "no" in first_line and "yes" not in first_line:
            return False
        return None

    def _extract_choice(self, text: str) -> Optional[str]:
        """Extract a multiple-choice answer (A/B/C/D) from text.

        Returns the letter (e.g. ``"A"``) or ``None``.
        """
        # Look for patterns like "A.", "(A)", "Answer: A"
        match = re.search(r"(?:^|\s)(?:\(?([A-D])\.?\)?|\bAnswer:\s*([A-D])\b)", text, re.IGNORECASE)
        if match:
            return (match.group(1) or match.group(2) or "").upper()
        # Check if the text starts with a single letter
        stripped = text.strip()
        if len(stripped) >= 1 and stripped[0] in "ABCD":
            return stripped[0]
        return None
