"""Model export utilities for UniUGP.

Provides:
- :func:`export_torchscript` -- trace the model and save as a TorchScript file.
- :func:`export_onnx_stub` -- placeholder for ONNX export (requires additional
  work to handle dynamic shapes and custom ops).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.uniugp import UniUGP, UniUGPConfig

logger = logging.getLogger(__name__)


def export_torchscript(
    config: Optional[UniUGPConfig] = None,
    checkpoint_path: Optional[str] = None,
    output_path: str = "uniugp_traced.pt",
    device: str = "cpu",
    image_size: int = 224,
    batch_size: int = 1,
    planning_horizon: int = 20,
    waypoint_seq_len: int = 16,
) -> str:
    """Export the UniUGP model to TorchScript via tracing.

    Traces the full model forward pass for the ``"planning_generation"`` stage
    and saves the result as a portable ``.pt`` file.

    Args:
        config: Model configuration.  If ``None``, the default config is used.
        checkpoint_path: Optional path to a model checkpoint to load before
            export.
        output_path: Path to save the TorchScript file (default
            ``"uniugp_traced.pt"``).
        device: Device for tracing (default ``"cpu"``).
        image_size: Input image size (default 224).
        batch_size: Batch size for tracing (default 1).
        planning_horizon: Number of future waypoints (default 20).
        waypoint_seq_len: Length of past waypoint sequence (default 16).

    Returns:
        Path to the saved TorchScript file.
    """
    if config is None:
        config = UniUGPConfig()

    # Build and load model
    model = UniUGP(config).to(device)
    model.eval()

    if checkpoint_path is not None and os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        logger.info("Loaded checkpoint from '%s'.", checkpoint_path)

    # Create example inputs for the planning_generation stage
    example_batch = {
        "pixel_values": torch.randn(batch_size, 3, image_size, image_size, device=device),
        "past_waypoints": torch.randn(batch_size, waypoint_seq_len, 2, device=device),
        "past_velocity": torch.randn(batch_size, waypoint_seq_len, 2, device=device),
        "navigation_command": torch.zeros(batch_size, dtype=torch.long, device=device),
        "target_trajectory": torch.randn(batch_size, planning_horizon, 2, device=device),
        "past_frames": torch.randn(batch_size, 2, 3, image_size, image_size, device=device),
        "future_frames": torch.randn(batch_size, config.generation_n_future, 3, image_size, image_size, device=device),
    }

    # Trace the model
    logger.info("Tracing model on device '%s'...", device)
    with torch.no_grad():
        traced_model = torch.jit.trace(
            model,
            (example_batch, "planning_generation"),
        )

    # Save
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    traced_model.save(output_path)
    logger.info("TorchScript model saved to '%s'.", output_path)

    return output_path


def export_onnx_stub(
    config: Optional[UniUGPConfig] = None,
    checkpoint_path: Optional[str] = None,
    output_path: str = "uniugp.onnx",
    device: str = "cpu",
    image_size: int = 224,
    batch_size: int = 1,
    planning_horizon: int = 20,
    waypoint_seq_len: int = 16,
    opset_version: int = 17,
) -> str:
    """Export the UniUGP planning expert to ONNX.

    .. note::
        This is a stub implementation that exports the planning expert's
        flow matching network.  The full model (including VLM) requires
        additional handling for dynamic text inputs and is not yet supported.

    Args:
        config: Model configuration.
        checkpoint_path: Optional path to a model checkpoint.
        output_path: Path to save the ONNX file.
        device: Device for export.
        image_size: Input image size.
        batch_size: Batch size for export.
        planning_horizon: Number of future waypoints.
        waypoint_seq_len: Length of past waypoint sequence.
        opset_version: ONNX opset version (default 17).

    Returns:
        Path to the saved ONNX file.
    """
    if config is None:
        config = UniUGPConfig()

    # Build and load model
    model = UniUGP(config).to(device)
    model.eval()

    if checkpoint_path is not None and os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        logger.info("Loaded checkpoint from '%s'.", checkpoint_path)

    # Export the planning expert's flow matching network
    flow_matching = model.planning_expert.flow_matching

    # Example inputs for flow matching
    example_condition = torch.randn(batch_size, config.planning_d_cond, device=device)
    example_trajectory = torch.randn(batch_size, planning_horizon, 2, device=device)

    logger.info("Exporting flow matching network to ONNX...")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    torch.onnx.export(
        flow_matching,
        (example_condition, example_trajectory),
        output_path,
        opset_version=opset_version,
        input_names=["condition", "target_trajectory"],
        output_names=["loss"],
        dynamic_axes={
            "condition": {0: "batch_size"},
            "target_trajectory": {0: "batch_size"},
            "loss": {0: "batch_size"},
        },
    )

    logger.info("ONNX model saved to '%s'.", output_path)
    return output_path
