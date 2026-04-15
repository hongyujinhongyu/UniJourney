"""
Learning-rate schedulers for UniUGP training.

Provides a factory function :func:`get_scheduler` and a thin wrapper around
:class:`torch.optim.lr_scheduler.CosineAnnealingLR` with warm-up support.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    StepLR,
)

logger = logging.getLogger(__name__)


class CosineAnnealingWarmRestartsWrapper:
    """Thin wrapper around :class:`CosineAnnealingWarmRestarts`.

    Adds logging of the current learning rate at each step for convenience.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        T_0: int,
        T_mult: int = 1,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )

    def step(self, epoch: Optional[int] = None) -> None:
        self.scheduler.step(epoch)

    def get_last_lr(self) -> list[float]:
        return self.scheduler.get_last_lr()

    def state_dict(self) -> dict:
        return self.scheduler.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.scheduler.load_state_dict(state_dict)


def _get_linear_warmup_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """Create a linear warm-up followed by cosine decay schedule.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer for which to schedule the learning rate.
    num_warmup_steps : int
        Number of steps for the linear warm-up phase.
    num_training_steps : int
        Total number of training steps (warm-up + cosine decay).
    min_lr_ratio : float
        Minimum LR as a fraction of the initial LR at the end of cosine decay.

    Returns
    -------
    LambdaLR
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear warm-up
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def get_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    **kwargs: Any,
) -> Any:
    """Factory function for learning-rate schedulers.

    Parameters
    ----------
    name : str
        Scheduler name.  Supported values:

        - ``"cosine"`` -- :class:`CosineAnnealingLR`
        - ``"cosine_warm_restarts"`` -- :class:`CosineAnnealingWarmRestarts`
        - ``"linear_warmup_cosine"`` -- linear warm-up + cosine decay
        - ``"step"`` -- :class:`StepLR`
        - ``"none"`` / ``"constant"`` -- no scheduling (returns ``None``)
    optimizer : Optimizer
        The optimizer to wrap.
    **kwargs
        Additional keyword arguments forwarded to the scheduler constructor.

    Returns
    -------
    A scheduler instance (or ``None`` for ``"none"``).

    Examples
    --------
    >>> scheduler = get_scheduler("cosine", optimizer, T_max=10000)
    >>> scheduler = get_scheduler("linear_warmup_cosine", optimizer,
    ...     num_warmup_steps=500, num_training_steps=50000)
    """
    name = name.lower()

    if name in ("none", "constant"):
        logger.info("No LR scheduler configured.")
        return None

    if name == "cosine":
        T_max = kwargs.pop("T_max", 10000)
        eta_min = kwargs.pop("eta_min", 0.0)
        return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)

    if name == "cosine_warm_restarts":
        return CosineAnnealingWarmRestartsWrapper(
            optimizer,
            T_0=kwargs.pop("T_0", 1000),
            T_mult=kwargs.pop("T_mult", 1),
            eta_min=kwargs.pop("eta_min", 0.0),
            last_epoch=kwargs.pop("last_epoch", -1),
        )

    if name == "linear_warmup_cosine":
        num_warmup_steps = kwargs.pop("num_warmup_steps", 0)
        num_training_steps = kwargs.pop("num_training_steps", 10000)
        min_lr_ratio = kwargs.pop("min_lr_ratio", 0.0)
        return _get_linear_warmup_cosine_schedule(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=min_lr_ratio,
        )

    if name == "step":
        step_size = kwargs.pop("step_size", 1000)
        gamma = kwargs.pop("gamma", 0.1)
        return StepLR(optimizer, step_size=step_size, gamma=gamma)

    raise ValueError(
        f"Unknown scheduler '{name}'. "
        f"Supported: cosine, cosine_warm_restarts, linear_warmup_cosine, step, none"
    )
