"""
General-purpose training utilities for UniUGP.

- :func:`set_seed` -- deterministic seeding for reproducibility.
- :func:`get_device` -- automatic device selection (MPS / CUDA / CPU).
- :func:`count_parameters` -- count trainable / total parameters.
- :func:`freeze_module` / :func:`unfreeze_module` -- gradient control.
- :func:`resolve_batch_keys` -- normalise batch dict keys to match model API.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across all libraries for reproducibility.

    Parameters
    ----------
    seed : int
        Seed value (default ``42``).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # NOTE: MPS does not yet support deterministic operations in all cases.
    # We set the flag anyway for CPU / CUDA paths.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the best available device.

    Preference order: CUDA > MPS > CPU.

    Returns
    -------
    torch.device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon MPS device.")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device.")
    return device


def count_parameters(
    model: nn.Module,
    trainable_only: bool = True,
) -> int:
    """Count parameters in a model.

    Parameters
    ----------
    model : nn.Module
    trainable_only : bool
        If ``True`` (default), count only parameters with
        ``requires_grad=True``.

    Returns
    -------
    int
        Number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def freeze_module(module: nn.Module) -> None:
    """Set ``requires_grad=False`` for all parameters in *module*.

    Parameters
    ----------
    module : nn.Module
    """
    for param in module.parameters():
        param.requires_grad = False
    # Also switch to eval mode so batch-norm / dropout are frozen.
    module.eval()


def unfreeze_module(module: nn.Module) -> None:
    """Set ``requires_grad=True`` for all parameters in *module*.

    Parameters
    ----------
    module : nn.Module
    """
    for param in module.parameters():
        param.requires_grad = True


def resolve_batch_keys(
    batch: Dict[str, Any],
    stage: str,
) -> Dict[str, Any]:
    """Normalise batch dict keys to match the model's forward API.

    The data pipeline may use slightly different key names from what the
    model expects.  This function handles the mapping:

    - ``"nav_command"`` -> ``"navigation_command"``
    - ``"future_trajectory"`` -> ``"target_trajectory"``
    - Ensure missing optional keys default appropriately.

    Parameters
    ----------
    batch : dict
        Raw batch from the collator.
    stage : str
        Training stage name.

    Returns
    -------
    dict
        Normalised batch dict.
    """
    batch = dict(batch)  # shallow copy to avoid mutating the original

    # nav_command -> navigation_command
    if "nav_command" in batch and "navigation_command" not in batch:
        batch["navigation_command"] = batch["nav_command"]

    # future_trajectory -> target_trajectory
    if "future_trajectory" in batch and "target_trajectory" not in batch:
        batch["target_trajectory"] = batch["future_trajectory"]

    return batch


def supports_bfloat16(device: torch.device) -> bool:
    """Check whether the device supports bfloat16 autocast.

    Parameters
    ----------
    device : torch.device

    Returns
    -------
    bool
    """
    if device.type == "cpu":
        # CPU bfloat16 autocast is supported on oneDNN builds.
        return True
    if device.type == "cuda":
        # Ampere+ GPUs support bfloat16.
        return torch.cuda.is_bf16_supported()
    if device.type == "mps":
        # MPS autocast with bfloat16 is not fully supported.
        return False
    return False
