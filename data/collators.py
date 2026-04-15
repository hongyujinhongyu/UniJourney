"""
Custom collators for UniUGP data loading.

``UniUGPCollator`` inspects the task type of the first sample in a batch and
dispatches to the appropriate collation strategy:

- **Text tasks** (understanding, causal_cot): pad ``input_ids``,
  ``attention_mask``, and ``labels``; stack ``pixel_values``.
- **Trajectory tasks** (trajectory_planning, instruction_following): stack
  waypoints / velocity tensors and convert navigation commands to a tensor.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from models.tokenizers import NAV_COMMANDS

logger = logging.getLogger(__name__)

# Task sets used to decide which collation path to follow.
_TEXT_TASKS = {"small_object", "accident_prediction", "accident_relationship", "causal_cot"}
_TRAJECTORY_TASKS = {"trajectory_planning", "instruction_following"}


class UniUGPCollator:
    """Batch collator for ``UniUGPDataset``.

    Parameters
    ----------
    pad_value : int
        Padding token id for ``input_ids`` and ``attention_mask`` (default
        ``0``).
    label_pad_value : int
        Padding value for ``labels`` (default ``-100`` so that padded
        positions are ignored by the cross-entropy loss).
    """

    def __init__(
        self,
        pad_value: int = 0,
        label_pad_value: int = -100,
    ) -> None:
        self.pad_value = pad_value
        self.label_pad_value = label_pad_value

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate a list of sample dicts into a batch dict.

        Parameters
        ----------
        batch : list[dict]
            List of dicts as returned by ``UniUGPDataset.__getitem__``.

        Returns
        -------
        dict
            Batched tensors.
        """
        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        # Determine the dominant task type from the first sample.
        task = batch[0].get("task", "")

        if task in _TRAJECTORY_TASKS:
            return self._collate_trajectory(batch)
        else:
            # Default: text collation (covers understanding + cot tasks).
            return self._collate_text(batch)

    # ------------------------------------------------------------------
    # Text collation (understanding, causal_cot)
    # ------------------------------------------------------------------

    def _collate_text(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Pad and stack text-oriented samples.

        Returns a dict with:
        - ``pixel_values``: ``(B, 3, H, W)``
        - ``input_ids``: ``(B, max_seq_len)`` -- padded with ``pad_value``
        - ``attention_mask``: ``(B, max_seq_len)``
        - ``labels``: ``(B, max_seq_len)`` -- padded with ``label_pad_value``
        - ``sample_id``: list of raw id strings
        - ``task``: list of task strings
        - ``question``: list of question strings
        - ``answer``: list of answer strings
        """
        pixel_values_list: List[torch.Tensor] = []
        input_ids_list: List[torch.Tensor] = []
        attention_mask_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []
        sample_ids: List[str] = []
        tasks: List[str] = []
        questions: List[str] = []
        answers: List[str] = []

        # Optional trajectory fields (may be present in CoT samples)
        has_waypoints = False
        past_wp_list: List[torch.Tensor] = []
        future_wp_list: List[torch.Tensor] = []

        for sample in batch:
            pixel_values_list.append(sample["pixel_values"])
            sample_ids.append(sample.get("sample_id", ""))
            tasks.append(sample.get("task", ""))
            questions.append(sample.get("question", ""))
            answers.append(sample.get("answer", ""))

            # Text tensors -- handle the case where tokeniser was not used
            # (dataset returns {"text": ...} instead of {"input_ids": ...}).
            if "input_ids" in sample:
                input_ids_list.append(sample["input_ids"])
                attention_mask_list.append(sample["attention_mask"])
            else:
                # Wrap raw text as a single-token placeholder so that
                # pad_sequence does not crash.
                input_ids_list.append(torch.tensor([0], dtype=torch.long))
                attention_mask_list.append(torch.tensor([1], dtype=torch.long))

            if "labels" in sample:
                labels_list.append(sample["labels"])
            else:
                labels_list.append(torch.tensor([self.label_pad_value], dtype=torch.long))

            # Optional waypoint fields (CoT samples)
            if "past_waypoints" in sample:
                has_waypoints = True
                past_wp_list.append(sample["past_waypoints"])
            if "future_waypoints" in sample:
                future_wp_list.append(sample["future_waypoints"])

        # Pad text sequences
        padded_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=self.pad_value)
        padded_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=self.pad_value)
        padded_labels = pad_sequence(labels_list, batch_first=True, padding_value=self.label_pad_value)

        result: Dict[str, Any] = {
            "pixel_values": torch.stack(pixel_values_list, dim=0),
            "input_ids": padded_ids,
            "attention_mask": padded_mask,
            "labels": padded_labels,
            "sample_id": sample_ids,
            "task": tasks,
            "question": questions,
            "answer": answers,
        }

        if has_waypoints and past_wp_list:
            result["past_waypoints"] = torch.stack(past_wp_list, dim=0)
        if has_waypoints and future_wp_list:
            result["future_waypoints"] = torch.stack(future_wp_list, dim=0)

        return result

    # ------------------------------------------------------------------
    # Trajectory collation (trajectory_planning, instruction_following)
    # ------------------------------------------------------------------

    def _collate_trajectory(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Stack trajectory-oriented samples.

        Returns a dict with:
        - ``pixel_values``: ``(B, 3, H, W)``
        - ``past_waypoints``: ``(B, T_past, 2)``
        - ``past_velocity``: ``(B, T_past, 2)`` (may be absent)
        - ``future_trajectory``: ``(B, T_future, 2)``
        - ``nav_command``: ``(B,)``
        - ``sample_id``, ``task``, ``question``, ``answer``, ``instruction``: lists
        - ``input_ids``, ``attention_mask``, ``labels``: padded tensors (if present)
        """
        pixel_values_list: List[torch.Tensor] = []
        past_wp_list: List[torch.Tensor] = []
        past_vel_list: List[torch.Tensor] = []
        future_traj_list: List[torch.Tensor] = []
        nav_cmd_list: List[torch.Tensor] = []
        sample_ids: List[str] = []
        tasks: List[str] = []
        questions: List[str] = []
        answers: List[str] = []
        instructions: List[str] = []

        input_ids_list: List[torch.Tensor] = []
        attention_mask_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []
        has_text_tokens = False

        for sample in batch:
            pixel_values_list.append(sample["pixel_values"])
            sample_ids.append(sample.get("sample_id", ""))
            tasks.append(sample.get("task", ""))
            questions.append(sample.get("question", ""))
            answers.append(sample.get("answer", ""))
            instructions.append(sample.get("instruction", ""))

            past_wp_list.append(sample["past_waypoints"])
            future_traj_list.append(sample["future_trajectory"])
            nav_cmd_list.append(sample["nav_command"])

            if "past_velocity" in sample:
                past_vel_list.append(sample["past_velocity"])

            if "input_ids" in sample:
                has_text_tokens = True
                input_ids_list.append(sample["input_ids"])
                attention_mask_list.append(sample["attention_mask"])
            if "labels" in sample:
                labels_list.append(sample["labels"])

        result: Dict[str, Any] = {
            "pixel_values": torch.stack(pixel_values_list, dim=0),
            "past_waypoints": torch.stack(past_wp_list, dim=0),
            "future_trajectory": torch.stack(future_traj_list, dim=0),
            "nav_command": torch.stack(nav_cmd_list, dim=0),
            "sample_id": sample_ids,
            "task": tasks,
            "question": questions,
            "answer": answers,
            "instruction": instructions,
        }

        if past_vel_list:
            result["past_velocity"] = torch.stack(past_vel_list, dim=0)

        if has_text_tokens and input_ids_list:
            result["input_ids"] = pad_sequence(
                input_ids_list, batch_first=True, padding_value=self.pad_value
            )
            result["attention_mask"] = pad_sequence(
                attention_mask_list, batch_first=True, padding_value=self.pad_value
            )
        if has_text_tokens and labels_list:
            result["labels"] = pad_sequence(
                labels_list, batch_first=True, padding_value=self.label_pad_value
            )

        return result
