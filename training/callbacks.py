"""
Training callbacks for UniUGP.

- :class:`CheckpointSaver` -- persists the best (lowest loss) and latest
  checkpoints to disk.
- :class:`MetricLogger` -- logs training metrics to the console and a
  rolling JSON file.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)


class CheckpointSaver:
    """Save model checkpoints during training.

    Maintains two checkpoint files:
      * ``latest.pt`` -- overwritten at the end of every epoch.
      * ``best.pt``   -- overwritten only when the monitored metric improves.

    Parameters
    ----------
    save_dir : str
        Directory in which to store checkpoints.
    monitor : str
        Key in the metrics dict to monitor (e.g. ``"loss"``, ``"val_loss"``).
    mode : str
        ``"min"`` to minimise the monitored metric, ``"max"`` to maximise.
    save_latest : bool
        Whether to save ``latest.pt`` every epoch.
    """

    def __init__(
        self,
        save_dir: str,
        monitor: str = "loss",
        mode: str = "min",
        save_latest: bool = True,
    ) -> None:
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.save_latest = save_latest

        os.makedirs(save_dir, exist_ok=True)

        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")
        self._best_value: float = float("inf") if mode == "min" else float("-inf")
        self._is_better = (
            (lambda current, best: current < best)
            if mode == "min"
            else (lambda current, best: current > best)
        )

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        metrics: Dict[str, float],
        **extra_state: Any,
    ) -> bool:
        """Callback invoked at the end of each epoch.

        Parameters
        ----------
        epoch : int
            Current epoch number (0-indexed).
        model : nn.Module
            The model to save.
        optimizer : Optimizer
            The optimizer (state is also saved).
        metrics : dict
            Metrics logged during this epoch.
        **extra_state
            Additional state to include in the checkpoint (e.g. scheduler
            state dict, epoch number, etc.).

        Returns
        -------
        bool
            ``True`` if the best checkpoint was updated this epoch.
        """
        current_value = metrics.get(self.monitor, 0.0)

        # -- Save latest --
        if self.save_latest:
            self._save(
                os.path.join(self.save_dir, "latest.pt"),
                model, optimizer, epoch, metrics, extra_state,
            )

        # -- Save best --
        improved = self._is_better(current_value, self._best_value)
        if improved:
            self._best_value = current_value
            self._save(
                os.path.join(self.save_dir, "best.pt"),
                model, optimizer, epoch, metrics, extra_state,
            )
            logger.info(
                "Epoch %d: %s improved to %.6f -- saved best checkpoint.",
                epoch, self.monitor, current_value,
            )
            return True

        return False

    def _save(
        self,
        path: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        extra_state: Dict[str, Any],
    ) -> None:
        """Write a checkpoint file."""
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }
        state.update(extra_state)
        torch.save(state, path)
        logger.debug("Saved checkpoint to '%s'.", path)

    @staticmethod
    def load_checkpoint(
        path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Load a checkpoint from *path* into *model* and optionally *optimizer*.

        Parameters
        ----------
        path : str
            Path to the ``.pt`` checkpoint file.
        model : nn.Module
            Model to load weights into.
        optimizer : Optimizer or None
            If provided, load optimizer state.
        device : device or None
            Map checkpoint tensors to this device.

        Returns
        -------
        dict
            The full checkpoint dict (epoch, metrics, etc.).
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        logger.info(
            "Loaded checkpoint from '%s' (epoch %d, %s=%.6f).",
            path,
            checkpoint.get("epoch", -1),
            "loss",
            checkpoint.get("metrics", {}).get("loss", 0.0),
        )
        return checkpoint


class MetricLogger:
    """Log training metrics to the console and a JSON file.

    Parameters
    ----------
    log_dir : str
        Directory for the JSON log file.
    filename : str
        Name of the JSON log file.
    console : bool
        Whether to print metrics to the console.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        filename: str = "metrics.jsonl",
        console: bool = True,
    ) -> None:
        self.log_dir = log_dir
        self.filename = filename
        self.console = console

        os.makedirs(log_dir, exist_ok=True)
        self._log_path = os.path.join(log_dir, filename)

    def log(
        self,
        epoch: int,
        step: Optional[int] = None,
        **metrics: float,
    ) -> None:
        """Record a set of metrics.

        Parameters
        ----------
        epoch : int
            Current epoch number.
        step : int or None
            Optional step number within the epoch.
        **metrics
            Arbitrary metric name/value pairs.
        """
        entry: Dict[str, Any] = {"epoch": epoch}
        if step is not None:
            entry["step"] = step
        entry.update(metrics)
        entry["timestamp"] = time.time()

        # Append to JSONL
        with open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

        # Console
        if self.console:
            parts = [f"epoch={epoch}"]
            if step is not None:
                parts.append(f"step={step}")
            for k, v in metrics.items():
                if isinstance(v, float):
                    parts.append(f"{k}={v:.6f}")
                else:
                    parts.append(f"{k}={v}")
            logger.info(" ".join(parts))
