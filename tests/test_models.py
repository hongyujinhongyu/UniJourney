"""Tests for UniUGP model instantiation and forward pass.

Tests each training stage with a tiny model configuration (small embed dims,
few layers) so that tests run fast on CPU.

Usage::

    cd /path/to/UniUGP
    python tests/test_models.py
"""

from __future__ import annotations

import sys
import os
import unittest

import torch

# Ensure the project root is on the Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.uniugp import UniUGP, UniUGPConfig


# ---------------------------------------------------------------------------
# Small test configuration (fast on CPU)
# ---------------------------------------------------------------------------
def get_test_config() -> UniUGPConfig:
    """Return a small config for fast CPU testing."""
    return UniUGPConfig(
        vision_out_dim=32,
        image_size=32,
        understanding_model_name="Qwen/Qwen2-VL-7B-Instruct",  # will use fallback
        understanding_projector_dim=64,
        understanding_lora_rank=2,
        understanding_lora_alpha=4,
        planning_d_model=32,
        planning_n_heads=2,
        planning_n_layers=1,
        planning_n_modes=2,
        planning_horizon=4,
        planning_waypoint_dim=2,
        planning_d_cond=32,
        generation_latent_channels=4,
        generation_base_channels=4,
        generation_d_model=32,
        generation_n_layers=1,
        generation_n_heads=2,
        generation_n_future=2,
        generation_context_dim=32,
    )


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TestModelInstantiation(unittest.TestCase):
    """Test that the model can be instantiated."""

    def test_config_creation(self):
        """UniUGPConfig can be created with defaults."""
        config = UniUGPConfig()
        self.assertEqual(config.vision_out_dim, 256)
        self.assertEqual(config.planning_horizon, 20)
        self.assertEqual(config.image_size, 224)

    def test_config_small(self):
        """UniUGPConfig can be created with small values."""
        config = get_test_config()
        self.assertEqual(config.vision_out_dim, 32)
        self.assertEqual(config.planning_horizon, 4)
        self.assertEqual(config.generation_n_future, 2)

    def test_model_creation(self):
        """UniUGP model can be instantiated."""
        config = get_test_config()
        model = UniUGP(config)
        self.assertIsInstance(model, torch.nn.Module)

    def test_model_param_count(self):
        """Small model should have relatively few parameters."""
        config = get_test_config()
        model = UniUGP(config)
        n_params = sum(p.numel() for p in model.parameters())
        # Small model should be under 50M parameters (vocab embedding dominates)
        self.assertLess(n_params, 50_000_000, f"Model has {n_params:,} parameters")


class TestUnderstandingStage(unittest.TestCase):
    """Test the understanding stage forward pass."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)
        self.model.eval()
        self.device = get_device()
        self.model.to(self.device)
        self.B = 1
        self.S = 8  # sequence length

    def test_forward_understanding(self):
        """Understanding stage forward pass should return loss and logits."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "input_ids": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "attention_mask": torch.ones(self.B, self.S, device=self.device, dtype=torch.long),
            "labels": torch.randint(0, 1000, (self.B, self.S), device=self.device),
        }

        with torch.no_grad():
            output = self.model(batch, stage="understanding")

        self.assertIn("loss", output)
        self.assertIn("logits", output)
        self.assertFalse(torch.isnan(output["loss"]).any())
        # logits shape: [B, S+1, vocab_size] (S+1 because of prepended vision token)
        self.assertEqual(output["logits"].dim(), 3)
        self.assertEqual(output["logits"].shape[0], self.B)

    def test_forward_understanding_no_labels(self):
        """Understanding stage without labels should not crash."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "input_ids": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "attention_mask": torch.ones(self.B, self.S, device=self.device, dtype=torch.long),
        }

        with torch.no_grad():
            output = self.model(batch, stage="understanding")

        self.assertIn("logits", output)


class TestPlanningGenerationStage(unittest.TestCase):
    """Test the planning + generation stage forward pass."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)
        self.model.eval()
        self.device = get_device()
        self.model.to(self.device)
        self.B = 1
        self.T_past = 2  # past frames count
        # MoT default waypoint_seq_len is 16
        self.wp_seq_len = 16

    def test_forward_planning_generation(self):
        """Planning+generation stage should return loss components."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "past_waypoints": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "past_velocity": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "navigation_command": torch.zeros(self.B, dtype=torch.long, device=self.device),
            "target_trajectory": torch.randn(self.B, 4, 2, device=self.device),
            "past_frames": torch.randn(self.B, self.T_past, 3, 32, 32, device=self.device),
            "future_frames": torch.randn(self.B, 2, 3, 32, 32, device=self.device),
        }

        with torch.no_grad():
            output = self.model(batch, stage="planning_generation")

        self.assertIn("loss", output)
        self.assertIn("planning_loss", output)
        self.assertIn("generation_loss", output)
        self.assertFalse(torch.isnan(output["loss"]).any())

    def test_forward_planning_generation_inference(self):
        """Planning+generation without targets should return predictions."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "past_waypoints": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "past_velocity": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "navigation_command": torch.zeros(self.B, dtype=torch.long, device=self.device),
            "past_frames": torch.randn(self.B, self.T_past, 3, 32, 32, device=self.device),
        }

        with torch.no_grad():
            output = self.model(batch, stage="planning_generation")

        self.assertIn("loss", output)
        # In inference mode, trajectory and future_frames should be present
        if "trajectory" in output:
            self.assertEqual(output["trajectory"].shape[0], self.B)
            self.assertEqual(output["trajectory"].shape[1], self.config.planning_horizon)


class TestCoTStage(unittest.TestCase):
    """Test the chain-of-thought stage forward pass."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)
        self.model.eval()
        self.device = get_device()
        self.model.to(self.device)
        self.B = 1
        self.S = 8
        self.wp_seq_len = 16

    def test_forward_cot(self):
        """CoT stage should return understanding and planning losses."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "input_ids": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "attention_mask": torch.ones(self.B, self.S, device=self.device, dtype=torch.long),
            "labels": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "past_waypoints": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "past_velocity": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "navigation_command": torch.zeros(self.B, dtype=torch.long, device=self.device),
            "target_trajectory": torch.randn(self.B, 4, 2, device=self.device),
        }

        with torch.no_grad():
            output = self.model(batch, stage="cot")

        self.assertIn("loss", output)
        self.assertIn("understanding_loss", output)
        self.assertIn("planning_loss", output)
        self.assertFalse(torch.isnan(output["loss"]).any())


class TestJointStage(unittest.TestCase):
    """Test the joint fine-tuning stage forward pass."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)
        self.model.eval()
        self.device = get_device()
        self.model.to(self.device)
        self.B = 1
        self.S = 8
        self.T_past = 2
        self.wp_seq_len = 16

    def test_forward_joint(self):
        """Joint stage should return all loss components."""
        batch = {
            "pixel_values": torch.randn(self.B, 3, 32, 32, device=self.device),
            "input_ids": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "attention_mask": torch.ones(self.B, self.S, device=self.device, dtype=torch.long),
            "labels": torch.randint(0, 1000, (self.B, self.S), device=self.device),
            "past_waypoints": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "past_velocity": torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            "navigation_command": torch.zeros(self.B, dtype=torch.long, device=self.device),
            "target_trajectory": torch.randn(self.B, 4, 2, device=self.device),
            "past_frames": torch.randn(self.B, self.T_past, 3, 32, 32, device=self.device),
            "future_frames": torch.randn(self.B, 2, 3, 32, 32, device=self.device),
        }

        with torch.no_grad():
            output = self.model(batch, stage="joint")

        self.assertIn("loss", output)
        self.assertIn("understanding_loss", output)
        self.assertIn("planning_loss", output)
        self.assertIn("generation_loss", output)
        self.assertFalse(torch.isnan(output["loss"]).any())


class TestPredictMethod(unittest.TestCase):
    """Test the model's predict() convenience method."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)
        self.model.eval()
        self.device = get_device()
        self.model.to(self.device)
        self.B = 1
        self.wp_seq_len = 16

    def test_predict_planning_only(self):
        """predict() with only planning inputs should return trajectory."""
        results = self.model.predict(
            pixel_values=torch.randn(self.B, 3, 32, 32, device=self.device),
            past_waypoints=torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            past_velocity=torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            navigation_command=torch.zeros(self.B, dtype=torch.long, device=self.device),
        )

        self.assertIn("trajectory", results)
        self.assertEqual(results["trajectory"].shape, (self.B, self.config.planning_horizon, 2))

    def test_predict_with_generation(self):
        """predict() with past_frames should also return future_frames."""
        results = self.model.predict(
            pixel_values=torch.randn(self.B, 3, 32, 32, device=self.device),
            past_waypoints=torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            past_velocity=torch.randn(self.B, self.wp_seq_len, 2, device=self.device),
            navigation_command=torch.zeros(self.B, dtype=torch.long, device=self.device),
            past_frames=torch.randn(self.B, 2, 3, 32, 32, device=self.device),
        )

        self.assertIn("trajectory", results)
        self.assertIn("future_frames", results)


class TestFreezeExperts(unittest.TestCase):
    """Test parameter freezing logic."""

    def setUp(self):
        self.config = get_test_config()
        self.model = UniUGP(self.config)

    def test_freeze_understanding(self):
        """Only understanding expert should be trainable in understanding stage."""
        self.model._freeze_experts("understanding")
        for p in self.model.understanding_expert.parameters():
            self.assertTrue(p.requires_grad)
        for p in self.model.planning_expert.parameters():
            self.assertFalse(p.requires_grad)
        for p in self.model.generation_expert.parameters():
            self.assertFalse(p.requires_grad)

    def test_freeze_planning_generation(self):
        """Only planning and generation experts should be trainable."""
        self.model._freeze_experts("planning_generation")
        for p in self.model.planning_expert.parameters():
            self.assertTrue(p.requires_grad)
        for p in self.model.generation_expert.parameters():
            self.assertTrue(p.requires_grad)
        for p in self.model.understanding_expert.parameters():
            self.assertFalse(p.requires_grad)

    def test_freeze_joint(self):
        """All experts should be trainable in joint stage."""
        self.model._freeze_experts("joint")
        for p in self.model.parameters():
            self.assertTrue(p.requires_grad)


class TestInvalidStage(unittest.TestCase):
    """Test error handling for invalid stage names."""

    def test_invalid_stage_raises(self):
        """Passing an invalid stage should raise ValueError."""
        config = get_test_config()
        model = UniUGP(config)
        batch = {"pixel_values": torch.randn(1, 3, 32, 32)}

        with self.assertRaises(ValueError):
            model(batch, stage="nonexistent_stage")


if __name__ == "__main__":
    unittest.main(verbosity=2)
