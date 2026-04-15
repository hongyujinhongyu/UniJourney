"""Tests for UniUGP dataset loading and collation.

Tests the UniUGPDataset and UniUGPCollator with sample data.

Usage::

    cd /path/to/UniUGP
    python tests/test_data.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import torch

# Ensure the project root is on the Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.unified_dataset import UniUGPDataset
from data.collators import UniUGPCollator


def _create_sample_jsonl(path: str) -> None:
    """Create a small JSONL file with sample data for testing."""
    samples = [
        # Understanding sample
        {
            "id": "test_und_001",
            "task": "small_object",
            "image": "nonexistent_image.jpg",
            "question": "Are there small objects?",
            "answer": "Yes",
            "stage": 1,
        },
        # Planning sample
        {
            "id": "test_plan_001",
            "task": "trajectory_planning",
            "image": "nonexistent_image.jpg",
            "question": "Predict the trajectory.",
            "answer": "[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]",
            "past_waypoints": [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0]],
            "past_velocity": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            "navigation_command": "go_straight",
            "stage": 2,
        },
        # CoT sample
        {
            "id": "test_cot_001",
            "task": "causal_cot",
            "image": "nonexistent_image.jpg",
            "question": "Reason about the driving scene.",
            "answer": "The scene shows normal traffic flow.",
            "past_waypoints": [[0.0, 0.0], [0.5, 0.0]],
            "future_waypoints": [[1.0, 0.0], [1.5, 0.0]],
            "stage": 3,
        },
        # Instruction following sample
        {
            "id": "test_inst_001",
            "task": "instruction_following",
            "image": "nonexistent_image.jpg",
            "question": "Follow the instruction.",
            "answer": "[[0.5, 0.0], [1.0, 0.0]]",
            "instruction": "Go straight.",
            "past_waypoints": [[0.0, 0.0], [0.5, 0.0]],
            "past_velocity": [[1.0, 0.0], [1.0, 0.0]],
            "navigation_command": "go_straight",
            "stage": 4,
        },
    ]

    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")


class TestDatasetLoading(unittest.TestCase):
    """Test UniUGPDataset loading and sample retrieval."""

    @classmethod
    def setUpClass(cls):
        """Create a temporary JSONL file for testing."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.jsonl_path = os.path.join(cls.tmpdir, "test_samples.jsonl")
        _create_sample_jsonl(cls.jsonl_path)

    def test_load_all_samples(self):
        """Dataset should load all samples from JSONL."""
        dataset = UniUGPDataset(self.jsonl_path)
        self.assertEqual(len(dataset), 4)

    def test_load_by_stage(self):
        """Filtering by stage should return only matching samples."""
        dataset = UniUGPDataset(self.jsonl_path, stage=1)
        self.assertEqual(len(dataset), 1)

        dataset = UniUGPDataset(self.jsonl_path, stage=2)
        self.assertEqual(len(dataset), 1)

        dataset = UniUGPDataset(self.jsonl_path, stage=3)
        self.assertEqual(len(dataset), 1)

        dataset = UniUGPDataset(self.jsonl_path, stage=4)
        self.assertEqual(len(dataset), 1)

    def test_file_not_found(self):
        """Non-existent JSONL file should raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            UniUGPDataset("/nonexistent/path/data.jsonl")

    def test_get_understanding_sample(self):
        """Understanding sample should have expected keys."""
        dataset = UniUGPDataset(self.jsonl_path, stage=1)
        sample = dataset[0]

        self.assertEqual(sample["task"], "small_object")
        self.assertIn("pixel_values", sample)
        self.assertIn("question", sample)
        self.assertIn("answer", sample)
        # pixel_values should be a tensor (placeholder since image doesn't exist)
        self.assertIsInstance(sample["pixel_values"], torch.Tensor)
        self.assertEqual(sample["pixel_values"].shape, (3, 224, 224))

    def test_get_planning_sample(self):
        """Planning sample should have trajectory tensors."""
        dataset = UniUGPDataset(self.jsonl_path, stage=2)
        sample = dataset[0]

        self.assertEqual(sample["task"], "trajectory_planning")
        self.assertIn("past_waypoints", sample)
        self.assertIn("future_trajectory", sample)
        self.assertIn("nav_command", sample)

        self.assertIsInstance(sample["past_waypoints"], torch.Tensor)
        self.assertEqual(sample["past_waypoints"].dim(), 2)
        self.assertEqual(sample["past_waypoints"].shape[1], 2)

        self.assertIsInstance(sample["nav_command"], torch.Tensor)
        self.assertEqual(sample["nav_command"].dim(), 0)

    def test_get_cot_sample(self):
        """CoT sample should have waypoints and text."""
        dataset = UniUGPDataset(self.jsonl_path, stage=3)
        sample = dataset[0]

        self.assertEqual(sample["task"], "causal_cot")
        self.assertIn("past_waypoints", sample)
        self.assertIn("future_waypoints", sample)
        self.assertIsInstance(sample["past_waypoints"], torch.Tensor)

    def test_get_instruction_sample(self):
        """Instruction following sample should have instruction and trajectory."""
        dataset = UniUGPDataset(self.jsonl_path, stage=4)
        sample = dataset[0]

        self.assertEqual(sample["task"], "instruction_following")
        self.assertIn("instruction", sample)
        self.assertIn("future_trajectory", sample)
        self.assertIn("nav_command", sample)


class TestCollator(unittest.TestCase):
    """Test UniUGPCollator batch collation."""

    @classmethod
    def setUpClass(cls):
        """Create a temporary JSONL file for testing."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.jsonl_path = os.path.join(cls.tmpdir, "test_collator.jsonl")
        _create_sample_jsonl(cls.jsonl_path)
        cls.collator = UniUGPCollator()

    def test_collate_text_batch(self):
        """Collating understanding samples should produce padded tensors."""
        dataset = UniUGPDataset(self.jsonl_path, stage=1)
        samples = [dataset[0], dataset[0]]  # Two identical samples
        batch = self.collator(samples)

        self.assertIn("pixel_values", batch)
        self.assertIn("input_ids", batch)
        self.assertIn("attention_mask", batch)
        self.assertIn("labels", batch)

        # pixel_values should be [B, 3, H, W]
        self.assertEqual(batch["pixel_values"].shape[0], 2)
        self.assertEqual(batch["pixel_values"].shape[1], 3)

        # input_ids should be [B, S]
        self.assertEqual(batch["input_ids"].dim(), 2)
        self.assertEqual(batch["input_ids"].shape[0], 2)

    def test_collate_trajectory_batch(self):
        """Collating planning samples should stack trajectory tensors."""
        dataset = UniUGPDataset(self.jsonl_path, stage=2)
        samples = [dataset[0], dataset[0]]
        batch = self.collator(samples)

        self.assertIn("pixel_values", batch)
        self.assertIn("past_waypoints", batch)
        self.assertIn("future_trajectory", batch)
        self.assertIn("nav_command", batch)

        # past_waypoints should be [B, T, 2]
        self.assertEqual(batch["past_waypoints"].dim(), 3)
        self.assertEqual(batch["past_waypoints"].shape[0], 2)
        self.assertEqual(batch["past_waypoints"].shape[2], 2)

        # nav_command should be [B]
        self.assertEqual(batch["nav_command"].dim(), 1)
        self.assertEqual(batch["nav_command"].shape[0], 2)

    def test_collate_empty_raises(self):
        """Collating an empty batch should raise ValueError."""
        with self.assertRaises(ValueError):
            self.collator([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
