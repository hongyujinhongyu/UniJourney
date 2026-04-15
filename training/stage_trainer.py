"""
Per-stage training logic for UniUGP.

:class:`StageTrainer` handles the training loop for a single stage:
    1. Freeze/unfreeze model experts via ``model.get_params(stage)``.
    2. Create the dataloader.
    3. Run the training loop with loss logging, gradient clipping, and
       optional mixed-precision (bfloat16 autocast where supported).
    4. Resume from a checkpoint if requested.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.uniugp import UniUGP, UniUGPConfig
from training.callbacks import CheckpointSaver, MetricLogger
from training.losses import CombinedLoss
from training.schedulers import get_scheduler
from training.utils import (
    count_parameters,
    get_device,
    resolve_batch_keys,
    supports_bfloat16,
)

logger = logging.getLogger(__name__)

# Valid stage names (must match model.forward dispatch keys)
VALID_STAGES: List[str] = [
    "understanding",
    "planning_generation",
    "cot",
    "joint",
]


class StageTrainer:
    """Train a single stage of the UniUGP curriculum.

    Parameters
    ----------
    model : UniUGP
        The UniUGP model instance.
    stage : str
        One of ``"understanding"``, ``"planning_generation"``, ``"cot"``,
        ``"joint"``.
    train_dataloader : DataLoader
        Training data loader.
    val_dataloader : DataLoader or None
        Optional validation data loader.
    optimizer_cls : type
        Optimizer class (default ``torch.optim.AdamW``).
    optimizer_kwargs : dict
        Keyword arguments for the optimizer (default ``{"lr": 1e-4}``).
    scheduler_name : str
        Name of the LR scheduler (passed to :func:`get_scheduler`).
    scheduler_kwargs : dict
        Keyword arguments for the scheduler factory.
    loss_kwargs : dict or None
        Override for :class:`CombinedLoss` weights.
    max_epochs : int
        Maximum number of training epochs.
    gradient_accumulation_steps : int
        Accumulate gradients over this many steps before updating.
    max_grad_norm : float or None
        Clip gradient norm to this value (``None`` disables clipping).
    checkpoint_dir : str
        Directory for saving checkpoints.
    log_dir : str
        Directory for metric logs.
    device : torch.device or None
        Target device (auto-detected if ``None``).
    use_amp : bool
        Whether to use automatic mixed precision (bfloat16 when supported).
    """

    def __init__(
        self,
        model: UniUGP,
        stage: str,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        optimizer_cls: type = torch.optim.AdamW,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        scheduler_name: str = "cosine",
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        loss_kwargs: Optional[Dict[str, float]] = None,
        max_epochs: int = 10,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: Optional[float] = 1.0,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        device: Optional[torch.device] = None,
        use_amp: bool = True,
    ) -> None:
        if stage not in VALID_STAGES:
            raise ValueError(
                f"Unknown stage '{stage}'. Must be one of {VALID_STAGES}."
            )

        self.stage = stage
        self.max_epochs = max_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.use_amp = use_amp

        # Device
        self.device = device or get_device()

        # Model
        self.model = model.to(self.device)

        # Freeze/unfreeze experts and get parameter groups
        param_groups = self.model.get_params(stage)
        self.optimizer = optimizer_cls(
            param_groups, **(optimizer_kwargs or {"lr": 1e-4})
        )

        # Scheduler
        total_steps = (
            len(train_dataloader) // gradient_accumulation_steps
        ) * max_epochs
        sched_kw = dict(scheduler_kwargs or {})
        if "T_max" not in sched_kw and "num_training_steps" not in sched_kw:
            sched_kw["T_max"] = max(total_steps, 1)
        if "num_training_steps" not in sched_kw:
            sched_kw["num_training_steps"] = max(total_steps, 1)
        self.scheduler = get_scheduler(scheduler_name, self.optimizer, **sched_kw)

        # Loss
        self.loss_fn = CombinedLoss(stage=stage, loss_weights=loss_kwargs)

        # Data
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        # Callbacks
        self.checkpoint_saver = CheckpointSaver(
            save_dir=os.path.join(checkpoint_dir, stage),
            monitor="loss",
            mode="min",
        )
        self.metric_logger = MetricLogger(
            log_dir=os.path.join(log_dir, stage),
            filename="metrics.jsonl",
        )

        # AMP context manager
        self._amp_enabled = self.use_amp and supports_bfloat16(self.device)

        # Logging
        n_trainable = count_parameters(self.model, trainable_only=True)
        n_total = count_parameters(self.model, trainable_only=False)
        logger.info(
            "StageTrainer [%s]: %d/%d trainable params, device=%s, amp=%s",
            stage, n_trainable, n_total, self.device, self._amp_enabled,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns
        -------
        dict
            Final training metrics.
        """
        global_step = 0

        for epoch in range(self.max_epochs):
            epoch_start = time.time()
            epoch_metrics = self._train_epoch(epoch, global_step)
            global_step = epoch_metrics.get("global_step", global_step)

            # Validation
            if self.val_dataloader is not None:
                val_metrics = self._validate_epoch(epoch)
                epoch_metrics.update(
                    {f"val_{k}": v for k, v in val_metrics.items()}
                )
                self.metric_logger.log(epoch=epoch, **epoch_metrics)
            else:
                self.metric_logger.log(epoch=epoch, **epoch_metrics)

            # Checkpoint
            self.checkpoint_saver.on_epoch_end(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                metrics=epoch_metrics,
                scheduler_state_dict=(
                    self.scheduler.state_dict()
                    if self.scheduler is not None
                    else None
                ),
            )

            epoch_duration = time.time() - epoch_start
            logger.info(
                "Epoch %d/%d completed in %.1fs -- loss=%.6f",
                epoch + 1,
                self.max_epochs,
                epoch_duration,
                epoch_metrics.get("loss", 0.0),
            )

        return epoch_metrics

    def resume(self, checkpoint_path: str) -> None:
        """Resume training from a checkpoint.

        Parameters
        ----------
        checkpoint_path : str
            Path to the ``.pt`` checkpoint file.
        """
        checkpoint = CheckpointSaver.load_checkpoint(
            checkpoint_path,
            self.model,
            optimizer=self.optimizer,
            device=self.device,
        )

        if (
            self.scheduler is not None
            and "scheduler_state_dict" in checkpoint
            and checkpoint["scheduler_state_dict"] is not None
        ):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        logger.info(
            "Resumed stage '%s' from epoch %d.",
            self.stage,
            checkpoint.get("epoch", -1),
        )

    # ------------------------------------------------------------------
    # Internal training loop
    # ------------------------------------------------------------------

    def _train_epoch(
        self, epoch: int, global_step: int
    ) -> Dict[str, float]:
        """Run one training epoch.

        Returns
        -------
        dict
            Aggregated epoch metrics.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        loss_components: Dict[str, float] = {}

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_dataloader):
            # Move batch to device
            batch = self._move_batch(batch)
            batch = resolve_batch_keys(batch, self.stage)

            # Forward + loss
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self._amp_enabled,
            ):
                model_output = self.model(batch, stage=self.stage)
                losses = self.loss_fn(
                    model_output,
                    batch,
                    model_loss_weights=self.model.loss_weights,
                )

            loss = losses["loss"]
            # Scale by gradient accumulation
            scaled_loss = loss / self.gradient_accumulation_steps
            scaled_loss.backward()

            # Accumulate metrics
            total_loss += loss.item()
            for k, v in losses.items():
                if k != "loss" and isinstance(v, torch.Tensor):
                    loss_components[k] = (
                        loss_components.get(k, 0.0) + v.item()
                    )

            # Step optimizer
            if (step + 1) % self.gradient_accumulation_steps == 0:
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()
                global_step += 1

                # Step-based scheduler (e.g. LambdaLR from linear_warmup_cosine)
                if self.scheduler is not None and isinstance(
                    self.scheduler, torch.optim.lr_scheduler.LambdaLR
                ):
                    self.scheduler.step()

            num_batches += 1

        # Aggregate
        metrics: Dict[str, float] = {
            "loss": total_loss / max(num_batches, 1),
        }
        for k, v in loss_components.items():
            metrics[k] = v / max(num_batches, 1)
        metrics["global_step"] = global_step
        return metrics

    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one validation epoch.

        Returns
        -------
        dict
            Aggregated validation metrics.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        loss_components: Dict[str, float] = {}

        with torch.no_grad():
            for batch in self.val_dataloader:
                batch = self._move_batch(batch)
                batch = resolve_batch_keys(batch, self.stage)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self._amp_enabled,
                ):
                    model_output = self.model(batch, stage=self.stage)
                    losses = self.loss_fn(
                        model_output,
                        batch,
                        model_loss_weights=self.model.loss_weights,
                    )

                loss = losses["loss"]
                total_loss += loss.item()
                for k, v in losses.items():
                    if k != "loss" and isinstance(v, torch.Tensor):
                        loss_components[k] = (
                            loss_components.get(k, 0.0) + v.item()
                        )
                num_batches += 1

        metrics: Dict[str, float] = {
            "loss": total_loss / max(num_batches, 1),
        }
        for k, v in loss_components.items():
            metrics[k] = v / max(num_batches, 1)
        return metrics

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _move_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in the batch to ``self.device``."""
        moved: Dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(self.device, non_blocking=True)
            elif isinstance(value, dict):
                # Nested dict (rare, but handle it)
                moved[key] = {
                    k2: (
                        v2.to(self.device, non_blocking=True)
                        if isinstance(v2, torch.Tensor)
                        else v2
                    )
                    for k2, v2 in value.items()
                }
            else:
                moved[key] = value
        return moved
