"""
Main trainer orchestrator for UniUGP.

:class:`Trainer` coordinates the four-stage training curriculum:

    1. **understanding**        -- fine-tune the VLM on scene-understanding data.
    2. **planning_generation**  -- train planning + generation experts.
    3. **cot**                  -- chain-of-thought reasoning layer.
    4. **joint**                -- end-to-end fine-tuning of all experts.

Each stage is delegated to a :class:`StageTrainer`.  The :class:`Trainer`
can run all stages sequentially, or a subset specified by the caller.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from models.uniugp import UniUGP, UniUGPConfig
from training.stage_trainer import StageTrainer, VALID_STAGES

logger = logging.getLogger(__name__)

# Default training configuration per stage.
DEFAULT_STAGE_CONFIG: Dict[str, Dict[str, Any]] = {
    "understanding": {
        "max_epochs": 10,
        "optimizer_kwargs": {"lr": 1e-4, "weight_decay": 0.01},
        "scheduler_name": "linear_warmup_cosine",
        "gradient_accumulation_steps": 1,
    },
    "planning_generation": {
        "max_epochs": 20,
        "optimizer_kwargs": {"lr": 5e-4, "weight_decay": 0.01},
        "scheduler_name": "linear_warmup_cosine",
        "gradient_accumulation_steps": 2,
    },
    "cot": {
        "max_epochs": 10,
        "optimizer_kwargs": {"lr": 1e-4, "weight_decay": 0.01},
        "scheduler_name": "cosine",
        "gradient_accumulation_steps": 1,
    },
    "joint": {
        "max_epochs": 5,
        "optimizer_kwargs": {"lr": 5e-5, "weight_decay": 0.01},
        "scheduler_name": "cosine",
        "gradient_accumulation_steps": 4,
    },
}

# The canonical stage order.
STAGE_ORDER: List[str] = [
    "understanding",
    "planning_generation",
    "cot",
    "joint",
]


class Trainer:
    """Orchestrate multi-stage training for UniUGP.

    Parameters
    ----------
    model : UniUGP
        The UniUGP model.
    dataloaders : dict
        Mapping from stage name to a dict with ``"train"`` and optionally
        ``"val"`` :class:`DataLoader` instances.  Example::

            dataloaders = {
                "understanding": {"train": train_dl, "val": val_dl},
                "planning_generation": {"train": plan_dl},
                ...
            }
    checkpoint_dir : str
        Root directory for checkpoints (per-stage subdirs are created).
    log_dir : str
        Root directory for metric logs.
    device : torch.device or None
        Target device (auto-detected if ``None``).
    stage_configs : dict or None
        Per-stage overrides merged on top of ``DEFAULT_STAGE_CONFIG``.
    resume_from : dict or None
        Mapping from stage name to checkpoint path for resuming.
    """

    def __init__(
        self,
        model: UniUGP,
        dataloaders: Dict[str, Dict[str, Optional[DataLoader]]],
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        device: Optional[torch.device] = None,
        stage_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        resume_from: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir

        self.dataloaders = dataloaders
        self.resume_from = resume_from or {}

        # Merge per-stage configs
        self.stage_configs: Dict[str, Dict[str, Any]] = {}
        for stage in STAGE_ORDER:
            base = dict(DEFAULT_STAGE_CONFIG.get(stage, {}))
            if stage_configs and stage in stage_configs:
                base.update(stage_configs[stage])
            self.stage_configs[stage] = base

        # Results container
        self.results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_all(self) -> Dict[str, Dict[str, Any]]:
        """Run all four training stages sequentially.

        Returns
        -------
        dict
            Per-stage final metrics.
        """
        return self.train_stages(STAGE_ORDER)

    def train_stages(
        self,
        stages: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Run a specific subset of stages.

        Parameters
        ----------
        stages : list of str
            Stage names to train (in order).

        Returns
        -------
        dict
            Per-stage final metrics.
        """
        for stage in stages:
            logger.info("=" * 60)
            logger.info("Starting stage: %s", stage)
            logger.info("=" * 60)
            metrics = self._run_stage(stage)
            self.results[stage] = metrics
            logger.info(
                "Stage '%s' completed -- final loss=%.6f",
                stage,
                metrics.get("loss", 0.0),
            )

        logger.info("All requested stages completed.")
        return self.results

    def train_single_stage(
        self,
        stage: str,
    ) -> Dict[str, Any]:
        """Train a single stage.

        Parameters
        ----------
        stage : str
            Stage name.

        Returns
        -------
        dict
            Final metrics for this stage.
        """
        if stage not in VALID_STAGES:
            raise ValueError(
                f"Unknown stage '{stage}'. Must be one of {VALID_STAGES}."
            )

        logger.info("Starting single stage: %s", stage)
        metrics = self._run_stage(stage)
        self.results[stage] = metrics
        return metrics

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_stage(self, stage: str) -> Dict[str, Any]:
        """Create a :class:`StageTrainer` and run it for *stage*."""
        # Retrieve dataloaders
        if stage not in self.dataloaders:
            logger.warning(
                "No dataloader configured for stage '%s'. Skipping.", stage
            )
            return {}

        dl_dict = self.dataloaders[stage]
        train_dl = dl_dict.get("train")
        val_dl = dl_dict.get("val")

        if train_dl is None:
            logger.warning(
                "No training dataloader for stage '%s'. Skipping.", stage
            )
            return {}

        # Build stage-specific config
        cfg = self.stage_configs[stage]

        stage_trainer = StageTrainer(
            model=self.model,
            stage=stage,
            train_dataloader=train_dl,
            val_dataloader=val_dl,
            optimizer_kwargs=cfg.get("optimizer_kwargs"),
            scheduler_name=cfg.get("scheduler_name", "cosine"),
            scheduler_kwargs=cfg.get("scheduler_kwargs"),
            max_epochs=cfg.get("max_epochs", 10),
            gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
            max_grad_norm=cfg.get("max_grad_norm", 1.0),
            checkpoint_dir=self.checkpoint_dir,
            log_dir=self.log_dir,
            device=self.device,
            use_amp=cfg.get("use_amp", True),
        )

        # Resume from checkpoint if available
        if stage in self.resume_from:
            ckpt_path = self.resume_from[stage]
            if os.path.isfile(ckpt_path):
                logger.info("Resuming stage '%s' from %s", stage, ckpt_path)
                stage_trainer.resume(ckpt_path)
            else:
                logger.warning(
                    "Checkpoint '%s' not found for stage '%s'. Starting fresh.",
                    ckpt_path, stage,
                )

        # Train
        metrics = stage_trainer.train()
        return metrics
