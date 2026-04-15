"""Tests for evaluation metrics.

Tests L2 distance (ADE/FDE), collision rate, and text accuracy metrics.

Usage::

    cd /path/to/UniUGP
    python tests/test_metrics.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

# Ensure the project root is on the Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.metrics.l2_distance import compute_ade, compute_fde
from evaluation.metrics.collision_rate import compute_collision_rate
from evaluation.metrics.accuracy import exact_match_accuracy, keyword_match_accuracy


class TestL2Distance(unittest.TestCase):
    """Test ADE and FDE computation."""

    def test_ade_identical_trajectories(self):
        """ADE should be zero for identical trajectories."""
        pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        gt = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        ade = compute_ade(pred, gt)
        self.assertAlmostEqual(ade, 0.0, places=5)

    def test_ade_known_offset(self):
        """ADE for a constant offset should equal that offset."""
        pred = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]])
        gt = torch.tensor([[[3.0, 4.0], [3.0, 4.0]]])
        ade = compute_ade(pred, gt)
        self.assertAlmostEqual(ade, 5.0, places=4)  # sqrt(3^2 + 4^2) = 5.0

    def test_ade_batch(self):
        """ADE should average over batch dimension."""
        pred = torch.tensor([
            [[0.0, 0.0], [0.0, 0.0]],  # offset 3,4 -> dist 5
            [[3.0, 4.0], [3.0, 4.0]],  # offset 0,0 -> dist 0
        ])
        gt = torch.tensor([
            [[3.0, 4.0], [3.0, 4.0]],
            [[3.0, 4.0], [3.0, 4.0]],
        ])
        ade = compute_ade(pred, gt)
        self.assertAlmostEqual(ade, 2.5, places=4)  # (5 + 0) / 2

    def test_ade_numpy_input(self):
        """ADE should work with numpy arrays."""
        pred = np.array([[[0.0, 0.0], [0.0, 0.0]]])
        gt = np.array([[[3.0, 4.0], [3.0, 4.0]]])
        ade = compute_ade(pred, gt)
        self.assertAlmostEqual(ade, 5.0, places=4)

    def test_fde_identical(self):
        """FDE should be zero for identical last points."""
        pred = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]])
        gt = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]])
        fde = compute_fde(pred, gt)
        self.assertAlmostEqual(fde, 0.0, places=5)

    def test_fde_known_offset(self):
        """FDE should only consider the last waypoint."""
        pred = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]])
        gt = torch.tensor([[[0.0, 0.0], [3.0, 4.0]]])
        fde = compute_fde(pred, gt)
        self.assertAlmostEqual(fde, 5.0, places=4)

    def test_fde_ignores_middle(self):
        """FDE should ignore differences at non-final timesteps."""
        pred = torch.tensor([[[100.0, 100.0], [3.0, 4.0]]])
        gt = torch.tensor([[[0.0, 0.0], [3.0, 4.0]]])
        fde = compute_fde(pred, gt)
        self.assertAlmostEqual(fde, 0.0, places=5)


class TestCollisionRate(unittest.TestCase):
    """Test collision rate computation."""

    def test_no_collision(self):
        """Trajectory far from obstacles should have zero collision rate."""
        pred = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
        obstacles = [(10.0, 10.0, 12.0, 12.0)]  # far away
        cr = compute_collision_rate(pred, obstacles)
        self.assertAlmostEqual(cr, 0.0)

    def test_collision_inside_obstacle(self):
        """Trajectory inside an obstacle should have collision rate 1.0."""
        pred = torch.tensor([[[5.0, 5.0], [5.5, 5.5], [6.0, 6.0]]])
        obstacles = [(4.0, 4.0, 7.0, 7.0)]  # contains the trajectory
        cr = compute_collision_rate(pred, obstacles)
        self.assertAlmostEqual(cr, 1.0)

    def test_collision_batch(self):
        """Collision rate should be fraction of colliding trajectories."""
        pred = torch.tensor([
            [[0.0, 0.0]],  # no collision
            [[5.0, 5.0]],  # collision
            [[0.0, 0.0]],  # no collision
            [[5.0, 5.0]],  # collision
        ])
        obstacles = [(4.0, 4.0, 7.0, 7.0)]
        cr = compute_collision_rate(pred, obstacles)
        self.assertAlmostEqual(cr, 0.5)

    def test_no_obstacles(self):
        """No obstacles should yield zero collision rate."""
        pred = torch.tensor([[[5.0, 5.0]]])
        cr = compute_collision_rate(pred, obstacles=[])
        self.assertAlmostEqual(cr, 0.0)

    def test_single_trajectory_input(self):
        """Single trajectory (2D input) should work."""
        pred = torch.tensor([[5.0, 5.0]])
        obstacles = [(4.0, 4.0, 7.0, 7.0)]
        cr = compute_collision_rate(pred, obstacles)
        self.assertAlmostEqual(cr, 1.0)


class TestAccuracyMetrics(unittest.TestCase):
    """Test text accuracy metrics."""

    def test_exact_match_perfect(self):
        """All predictions matching references should give accuracy 1.0."""
        preds = ["Yes", "No", "A"]
        refs = ["Yes", "No", "A"]
        acc = exact_match_accuracy(preds, refs)
        self.assertAlmostEqual(acc, 1.0)

    def test_exact_match_none(self):
        """No predictions matching should give accuracy 0.0."""
        preds = ["Yes", "Yes"]
        refs = ["No", "No"]
        acc = exact_match_accuracy(preds, refs)
        self.assertAlmostEqual(acc, 0.0)

    def test_exact_match_partial(self):
        """Partial matches should give correct fraction."""
        preds = ["Yes", "No", "Yes"]
        refs = ["Yes", "Yes", "Yes"]
        acc = exact_match_accuracy(preds, refs)
        self.assertAlmostEqual(acc, 2.0 / 3.0)

    def test_exact_match_case_insensitive(self):
        """Case insensitive comparison should work."""
        preds = ["yes", "NO", "A"]
        refs = ["Yes", "no", "a"]
        acc = exact_match_accuracy(preds, refs, case_sensitive=False)
        self.assertAlmostEqual(acc, 1.0)

    def test_exact_match_empty(self):
        """Empty lists should return 0.0."""
        acc = exact_match_accuracy([], [])
        self.assertAlmostEqual(acc, 0.0)

    def test_keyword_match(self):
        """Keyword match should find matching words."""
        preds = ["The scene shows a pedestrian crossing the road."]
        refs = ["pedestrian crossing road"]
        acc = keyword_match_accuracy(preds, refs)
        self.assertGreater(acc, 0.0)

    def test_keyword_match_explicit(self):
        """Explicit keywords should all need to match."""
        preds = ["The vehicle should slow down for the pedestrian."]
        refs = ["slow down"]
        acc = keyword_match_accuracy(preds, refs, keywords=["slow", "pedestrian"])
        self.assertAlmostEqual(acc, 1.0)

    def test_keyword_match_missing(self):
        """Missing keyword should give 0.0."""
        preds = ["The vehicle should speed up."]
        refs = ["slow down"]
        acc = keyword_match_accuracy(preds, refs, keywords=["slow", "pedestrian"])
        self.assertAlmostEqual(acc, 0.0)


class TestTrajectorySmoother(unittest.TestCase):
    """Test trajectory smoothing postprocessor."""

    def test_smooth_reduces_jitter(self):
        """Smoothing a noisy trajectory should reduce variance."""
        from inference.postprocessor import TrajectorySmoother

        smoother = TrajectorySmoother(window_size=3)
        # Smooth trajectory with some noise
        clean = torch.tensor([[float(i), 0.0] for i in range(10)])
        noise = torch.randn_like(clean) * 0.1
        noisy = clean + noise
        smoothed = smoother(noisy)

        # Smoothed should be closer to clean than noisy
        noisy_error = ((noisy - clean) ** 2).mean().item()
        smooth_error = ((smoothed - clean) ** 2).mean().item()
        self.assertLess(smooth_error, noisy_error)

    def test_smooth_preserves_shape(self):
        """Smoothing should preserve input shape."""
        from inference.postprocessor import TrajectorySmoother

        smoother = TrajectorySmoother(window_size=5)
        traj = torch.randn(2, 20, 2)
        smoothed = smoother(traj)
        self.assertEqual(smoothed.shape, traj.shape)


class TestTextParser(unittest.TestCase):
    """Test text parsing postprocessor."""

    def test_parse_yes_no(self):
        """Parser should extract yes/no answers."""
        from inference.postprocessor import TextParser

        parser = TextParser()
        result = parser("Yes, there is a pedestrian.")
        self.assertTrue(result["is_yes"])

        result = parser("No small objects detected.")
        self.assertFalse(result["is_yes"])

    def test_parse_choice(self):
        """Parser should extract choice letters."""
        from inference.postprocessor import TextParser

        parser = TextParser()
        result = parser("A. A pedestrian crosses the road")
        self.assertEqual(result["choice"], "A")

    def test_parse_json(self):
        """Parser should extract JSON blocks."""
        from inference.postprocessor import TextParser

        parser = TextParser()
        text = 'The answer is: {"action": "slow down", "reason": "pedestrian"}'
        result = parser(text)
        self.assertIn("json", result)
        self.assertEqual(result["json"]["action"], "slow down")


if __name__ == "__main__":
    unittest.main(verbosity=2)
