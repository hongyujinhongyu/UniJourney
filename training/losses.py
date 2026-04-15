"""
Loss functions for UniUGP multi-stage training.

Each loss class wraps a specific expert's loss computation.  The
:class:`CombinedLoss` aggregates per-stage losses according to the weights
defined in :pyattr:`UniUGP.loss_weights`.

Design note
-----------
The model's ``forward()`` already multiplies individual losses by the
corresponding ``loss_weights`` and returns a ``"loss"`` key that is the
weighted sum.  The loss classes here are thin wrappers so that users can:
  1. Inspect individual expert losses for logging / debugging.
  2. Override the default weighting without modifying the model.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class UnderstandingLoss(nn.Module):
    """Cross-entropy loss for the understanding (VLM) expert.

    Reads the ``"loss"`` key directly from the model output dict (which is
    already a scaled cross-entropy from the VLM language modelling head).
    """

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Compute understanding loss.

        Parameters
        ----------
        model_output : dict
            Output from ``model.forward(batch, stage="understanding")``.
            Must contain ``"loss"``.
        batch : dict
            The input batch (kept for API consistency; not used here).

        Returns
        -------
        dict
            ``{"loss": scaled_loss, "understanding_loss": raw_loss}``
        """
        raw_loss = model_output.get("loss", torch.tensor(0.0))
        # model_output["loss"] is already scaled by self.weight inside the
        # model, but we apply the weight again here so callers can adjust.
        scaled_loss = self.weight * raw_loss
        return {
            "loss": scaled_loss,
            "understanding_loss": raw_loss,
        }


class PlanningLoss(nn.Module):
    """MSE loss for the planning (flow-matching) expert.

    Reads the ``"planning_loss"`` key from the model output dict.  Falls back
    to ``"loss"`` when ``"planning_loss"`` is not present (e.g. during the
    understanding stage where planning is not active).
    """

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Compute planning loss.

        Parameters
        ----------
        model_output : dict
            Output from ``model.forward(batch, stage=...)``.
        batch : dict
            The input batch.

        Returns
        -------
        dict
            ``{"loss": scaled_loss, "planning_loss": raw_loss}``
        """
        raw_loss = model_output.get(
            "planning_loss",
            model_output.get("loss", torch.tensor(0.0)),
        )
        scaled_loss = self.weight * raw_loss
        return {
            "loss": scaled_loss,
            "planning_loss": raw_loss,
        }


class GenerationLoss(nn.Module):
    """Reconstruction + KL divergence loss for the generation (cascaded VAE) expert.

    Reads the ``"generation_loss"`` key from the model output dict, which
    already combines MSE reconstruction and KL terms inside the VAE module.
    """

    def __init__(self, weight: float = 0.5) -> None:
        super().__init__()
        self.weight = weight

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Compute generation loss.

        Parameters
        ----------
        model_output : dict
            Output from ``model.forward(batch, stage=...)``.
        batch : dict
            The input batch.

        Returns
        -------
        dict
            ``{"loss": scaled_loss, "generation_loss": raw_loss}``
        """
        raw_loss = model_output.get(
            "generation_loss",
            model_output.get("loss", torch.tensor(0.0)),
        )
        scaled_loss = self.weight * raw_loss
        return {
            "loss": scaled_loss,
            "generation_loss": raw_loss,
        }


class CombinedLoss(nn.Module):
    """Weighted sum of per-expert losses, matching ``model.loss_weights``.

    This loss module dispatches to the appropriate sub-losses based on the
    training stage.  It inspects the model output dict for available loss
    keys and computes the weighted total.

    Parameters
    ----------
    stage : str
        One of ``"understanding"``, ``"planning_generation"``, ``"cot"``,
        ``"joint"``.
    loss_weights : dict or None
        Manual override for per-loss weights.  Keys are loss names
        (e.g. ``"understanding_loss"``, ``"planning_loss"``), values are
        floats.  When *None*, uses the weights from ``model.loss_weights``.
    """

    # Mapping from model output loss keys to the corresponding loss classes.
    _LOSS_REGISTRY: Dict[str, type] = {
        "understanding_loss": UnderstandingLoss,
        "planning_loss": PlanningLoss,
        "generation_loss": GenerationLoss,
    }

    def __init__(
        self,
        stage: str = "understanding",
        loss_weights: Dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.stage = stage
        self._custom_weights = loss_weights

        # Instantiate loss modules (weight=1.0 here; we apply weights below)
        self.understanding_loss = UnderstandingLoss(weight=1.0)
        self.planning_loss = PlanningLoss(weight=1.0)
        self.generation_loss = GenerationLoss(weight=1.0)

    def _get_weights(self, model_loss_weights: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Resolve loss weights for the current stage.

        Priority: explicit override > model.loss_weights[stage] > defaults.
        """
        if self._custom_weights is not None:
            return self._custom_weights

        stage_weights = model_loss_weights.get(self.stage, {})

        # Map model-style keys (e.g. "loss", "planning_loss") to our internal
        # keys (e.g. "understanding_loss", "planning_loss").
        mapping = {
            "understanding": {"understanding_loss": stage_weights.get("loss", 1.0)},
            "planning_generation": {
                "planning_loss": stage_weights.get("planning_loss", 1.0),
                "generation_loss": stage_weights.get("generation_loss", 0.5),
            },
            "cot": {
                "understanding_loss": stage_weights.get("understanding_loss", 1.0),
                "planning_loss": stage_weights.get("planning_loss", 1.0),
            },
            "joint": {
                "understanding_loss": stage_weights.get("understanding_loss", 1.0),
                "planning_loss": stage_weights.get("planning_loss", 1.0),
                "generation_loss": stage_weights.get("generation_loss", 0.5),
            },
        }
        return mapping.get(self.stage, {})

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
        model_loss_weights: Dict[str, Dict[str, float]] | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined weighted loss.

        Parameters
        ----------
        model_output : dict
            Output from ``model.forward(batch, stage=self.stage)``.
        batch : dict
            The input batch.
        model_loss_weights : dict or None
            ``model.loss_weights`` passed in for weight resolution.

        Returns
        -------
        dict
            ``{"loss": total_weighted_loss, ...individual_losses}``
        """
        weights = self._get_weights(
            model_loss_weights or {}
        )

        result: Dict[str, torch.Tensor] = {}
        total_loss = torch.tensor(0.0, device=self._get_device(model_output))
        any_individual = False

        for loss_key, loss_fn in [
            ("understanding_loss", self.understanding_loss),
            ("planning_loss", self.planning_loss),
            ("generation_loss", self.generation_loss),
        ]:
            w = weights.get(loss_key, 0.0)
            if w == 0.0:
                continue
            if loss_key not in model_output:
                # This loss is not applicable for the current stage.
                continue
            any_individual = True
            sub = loss_fn(model_output, batch)
            raw = sub[loss_key]
            weighted = w * raw
            result[loss_key] = raw
            total_loss = total_loss + weighted

        if any_individual:
            result["loss"] = total_loss
        else:
            # No individual loss keys found (e.g. understanding stage returns
            # only "loss").  Fall back to the model's own combined loss.
            result["loss"] = model_output.get("loss", torch.tensor(0.0))

        return result

    @staticmethod
    def _get_device(output: Dict[str, torch.Tensor]) -> torch.device:
        """Extract device from the first tensor found in the output dict."""
        for v in output.values():
            if isinstance(v, torch.Tensor):
                return v.device
        return torch.device("cpu")
