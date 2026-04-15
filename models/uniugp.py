"""
UniUGP -- Unified Universal Grounding and Planning model.

This is the top-level model class that orchestrates all four experts:

    1. **Understanding Expert** -- scene understanding and captioning via a VLM.
    2. **Planning Expert** -- future trajectory prediction via flow matching.
    3. **Generation Expert** -- future frame prediction via a cascaded VAE.
    4. **Vision Encoder** -- shared CNN backbone for visual features.

Training proceeds in stages:
    - ``"understanding"`` -- train the understanding expert (VLM fine-tuning).
    - ``"planning_generation"`` -- train planning + generation experts jointly.
    - ``"cot"`` -- train a chain-of-thought reasoning layer.
    - ``"joint"`` -- fine-tune all experts end-to-end.

Each stage freezes/unfreezes the appropriate expert parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import torch
import torch.nn as nn

from .vision_encoder import SharedVisionEncoder
from .understanding_expert import UnderstandingExpert
from .planning_expert import PlanningExpert
from .cascaded_vae import GenerationExpert
from .projector import FeatureProjector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass (plain Python -- no omegaconf dependency)
# ---------------------------------------------------------------------------

@dataclass
class UniUGPConfig:
    """Configuration for UniUGP.

    All hyperparameters are collected here.  This can be constructed from a
    plain ``dict`` via ``UniUGPConfig(**kwargs)`` so no omegaconf is needed.

    Attributes:
        vision_out_dim: Output dimension of the shared vision encoder.
        image_size: Input image size for the vision encoder.
        understanding_model_name: HuggingFace model ID for the VLM.
        understanding_projector_dim: Vision projector dim for understanding expert.
        understanding_lora_rank: LoRA rank for the VLM.
        understanding_lora_alpha: LoRA alpha for the VLM.
        planning_d_model: Hidden dimension for planning expert.
        planning_n_heads: Attention heads in planning MoT.
        planning_n_layers: Transformer layers in planning MoT.
        planning_n_modes: Mixture tokens in planning MoT.
        planning_horizon: Number of future waypoints to predict.
        planning_waypoint_dim: Dimensionality of each waypoint (2).
        planning_d_cond: Conditioning dim for flow matching.
        generation_latent_channels: Latent channels in the spatial VAE.
        generation_base_channels: Base conv channels in spatial VAE.
        generation_d_model: Transformer dim in temporal predictor.
        generation_n_layers: Transformer layers in temporal predictor.
        generation_n_heads: Attention heads in temporal predictor.
        generation_n_future: Number of future frames to predict.
        generation_context_dim: Vision conditioning dim for generation expert.
    """

    # Vision encoder
    vision_out_dim: int = 256
    image_size: int = 224

    # Understanding expert
    understanding_model_name: str = "Qwen/Qwen2-VL-7B-Instruct"
    understanding_projector_dim: int = 2048
    understanding_lora_rank: int = 16
    understanding_lora_alpha: int = 32

    # Planning expert
    planning_d_model: int = 256
    planning_n_heads: int = 8
    planning_n_layers: int = 4
    planning_n_modes: int = 4
    planning_horizon: int = 20
    planning_waypoint_dim: int = 2
    planning_d_cond: int = 256

    # Generation expert
    generation_latent_channels: int = 64
    generation_base_channels: int = 64
    generation_d_model: int = 256
    generation_n_layers: int = 4
    generation_n_heads: int = 8
    generation_n_future: int = 20
    generation_context_dim: int = 256


# ---------------------------------------------------------------------------
# UniUGP main model
# ---------------------------------------------------------------------------

class UniUGP(nn.Module):
    """Unified Universal Grounding and Planning model.

    Orchestrates four expert sub-modules and dispatches forward passes based
    on the training stage.

    Args:
        config: A :class:`UniUGPConfig` instance (or dict that can be
                unpacked into one).
    """

    def __init__(self, config: UniUGPConfig) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = UniUGPConfig(**config)
        self.config = config

        # ---------------------------------------------------------------
        # Shared vision encoder
        # ---------------------------------------------------------------
        self.vision_encoder = SharedVisionEncoder(
            out_dim=config.vision_out_dim,
            image_size=config.image_size,
        )

        # ---------------------------------------------------------------
        # Understanding expert
        # ---------------------------------------------------------------
        self.understanding_expert = UnderstandingExpert(
            model_name=config.understanding_model_name,
            projector_dim=config.understanding_projector_dim,
            lora_rank=config.understanding_lora_rank,
            lora_alpha=config.understanding_lora_alpha,
        )

        # ---------------------------------------------------------------
        # Planning expert
        # ---------------------------------------------------------------
        self.planning_expert = PlanningExpert(
            d_model=config.planning_d_model,
            n_heads=config.planning_n_heads,
            n_layers=config.planning_n_layers,
            n_modes=config.planning_n_modes,
            horizon=config.planning_horizon,
            waypoint_dim=config.planning_waypoint_dim,
            d_cond=config.planning_d_cond,
            vision_dim=config.vision_out_dim,
        )

        # ---------------------------------------------------------------
        # Generation expert
        # ---------------------------------------------------------------
        self.generation_expert = GenerationExpert(
            in_channels=3,
            latent_channels=config.generation_latent_channels,
            base_channels=config.generation_base_channels,
            d_model=config.generation_d_model,
            n_layers=config.generation_n_layers,
            n_heads=config.generation_n_heads,
            context_dim=config.generation_context_dim,
            n_future=config.generation_n_future,
        )

        # ---------------------------------------------------------------
        # Projectors: bridge vision features to expert conditioning dims
        # ---------------------------------------------------------------
        # Vision -> understanding conditioning (fallback model uses projector_dim)
        self.vision_to_understanding = FeatureProjector(
            in_dim=config.vision_out_dim,
            out_dim=config.understanding_projector_dim,
        )

        # Vision -> generation conditioning
        self.vision_to_generation = FeatureProjector(
            in_dim=config.vision_out_dim,
            out_dim=config.generation_context_dim,
        )

        # Planning context -> understanding text conditioning (for CoT)
        # Maps the planning trajectory to a text-compatible embedding.
        # This is used in the "cot" and "joint" stages.
        self.planning_to_text = nn.Sequential(
            nn.Linear(config.planning_horizon * config.planning_waypoint_dim, config.understanding_projector_dim),
            nn.GELU(),
            nn.Linear(config.understanding_projector_dim, config.understanding_projector_dim),
        )

        # Loss weights per stage
        self.loss_weights = {
            "understanding": {"loss": 1.0},
            "planning_generation": {"planning_loss": 1.0, "generation_loss": 0.5},
            "cot": {"understanding_loss": 1.0, "planning_loss": 1.0},
            "joint": {"understanding_loss": 1.0, "planning_loss": 1.0, "generation_loss": 0.5},
        }

    # ------------------------------------------------------------------
    # Public forward API
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: Dict[str, Any],
        stage: str = "understanding",
    ) -> Dict[str, torch.Tensor]:
        """Dispatch forward pass to the appropriate stage handler.

        Args:
            batch: A dictionary containing the input data for the current
                   stage.  Expected keys vary by stage (see individual
                   ``_forward_*`` methods).
            stage: One of ``"understanding"``, ``"planning_generation"``,
                   ``"cot"``, ``"joint"``.

        Returns:
            Dictionary of losses (training) or predictions (inference).
        """
        dispatch = {
            "understanding": self._forward_understanding,
            "planning_generation": self._forward_planning_generation,
            "cot": self._forward_cot,
            "joint": self._forward_joint,
        }

        if stage not in dispatch:
            raise ValueError(
                f"Unknown stage '{stage}'. Must be one of {list(dispatch.keys())}."
            )

        return dispatch[stage](batch)

    # ------------------------------------------------------------------
    # Stage-specific forward methods
    # ------------------------------------------------------------------

    def _forward_understanding(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Understanding stage: train the VLM on captioning / QA data.

        Expected batch keys:
            - ``"pixel_values"``: ``[B, 3, H, W]`` -- input images.
            - ``"input_ids"``: ``[B, S]`` -- tokenised text prompts.
            - ``"attention_mask"``: ``[B, S]`` -- attention mask for text.
            - ``"labels"``: ``[B, S]`` -- target token IDs (optional).

        Returns:
            Dict with ``'loss'`` and optionally ``'logits'``.
        """
        pixel_values = batch["pixel_values"]  # [B, 3, H, W]

        # Extract vision features for the fallback model
        with torch.no_grad():
            vision_feats = self.vision_encoder(pixel_values)  # [B, vision_out_dim]
        vision_cond = self.vision_to_understanding(vision_feats)  # [B, projector_dim]

        outputs = self.understanding_expert(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            pixel_values=vision_cond,
            labels=batch.get("labels"),
        )

        result: Dict[str, torch.Tensor] = {}
        if "loss" in outputs:
            result["loss"] = outputs["loss"] * self.loss_weights["understanding"]["loss"]
        if "logits" in outputs:
            result["logits"] = outputs["logits"]
        return result

    def _forward_planning_generation(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Planning + Generation stage: train trajectory prediction and
        future frame generation jointly.

        Expected batch keys:
            - ``"pixel_values"``: ``[B, 3, H, W]`` -- current observation.
            - ``"past_waypoints"``: ``[B, T, 2]`` -- past trajectory.
            - ``"past_velocity"``: ``[B, T, 2]`` -- past velocity.
            - ``"navigation_command"``: ``[B]`` -- nav command indices (long).
            - ``"target_trajectory"``: ``[B, horizon, 2]`` -- future waypoints.
            - ``"past_frames"``: ``[B, T_past, 3, H, W]`` -- past video frames.
            - ``"future_frames"``: ``[B, n_future, 3, H, W]`` -- future video frames.

        Returns:
            Dict with ``'loss'``, ``'planning_loss'``, ``'generation_loss'``.
        """
        pixel_values = batch["pixel_values"]  # [B, 3, H, W]

        # Shared vision features
        vision_feats = self.vision_encoder(pixel_values)  # [B, vision_out_dim]

        # --- Planning ---
        planning_out = self.planning_expert(
            vision_features=vision_feats,
            past_waypoints=batch["past_waypoints"],
            past_velocity=batch["past_velocity"],
            navigation_command=batch["navigation_command"],
            target_trajectory=batch.get("target_trajectory"),
        )

        # --- Generation ---
        vision_gen_cond = self.vision_to_generation(vision_feats)  # [B, gen_context_dim]
        generation_out = self.generation_expert(
            past_frames=batch["past_frames"],
            vision_features=vision_gen_cond,
            future_frames=batch.get("future_frames"),
        )

        # --- Aggregate losses ---
        weights = self.loss_weights["planning_generation"]
        result: Dict[str, torch.Tensor] = {}

        planning_loss = planning_out.get("loss", torch.tensor(0.0))
        generation_loss = generation_out.get("loss", torch.tensor(0.0))

        result["planning_loss"] = planning_loss
        result["generation_loss"] = generation_loss
        result["loss"] = (
            weights["planning_loss"] * planning_loss
            + weights["generation_loss"] * generation_loss
        )

        # Pass through predictions if in inference mode
        if "trajectory" in planning_out:
            result["trajectory"] = planning_out["trajectory"]
        if "future_frames" in generation_out:
            result["future_frames"] = generation_out["future_frames"]

        return result

    def _forward_cot(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Chain-of-Thought stage: train understanding conditioned on
        planning outputs.

        The planning expert first predicts a trajectory; this trajectory is
        then projected into a text-compatible embedding and fed to the
        understanding expert alongside the image, so the model learns to
        reason about its own planning decisions.

        Expected batch keys:
            - ``"pixel_values"``: ``[B, 3, H, W]`` -- current observation.
            - ``"input_ids"``: ``[B, S]`` -- text prompt (may include
              planning-aware instructions).
            - ``"attention_mask"``: ``[B, S]``.
            - ``"labels"``: ``[B, S]`` -- target tokens.
            - ``"past_waypoints"``: ``[B, T, 2]``.
            - ``"past_velocity"``: ``[B, T, 2]``.
            - ``"navigation_command"``: ``[B]``.
            - ``"target_trajectory"``: ``[B, horizon, 2]``.

        Returns:
            Dict with ``'loss'``, ``'understanding_loss'``, ``'planning_loss'``.
        """
        pixel_values = batch["pixel_values"]  # [B, 3, H, W]

        # Vision features
        vision_feats = self.vision_encoder(pixel_values)  # [B, vision_out_dim]

        # --- Planning (detached -- we don't backprop through planner here) ---
        with torch.no_grad():
            planning_out = self.planning_expert(
                vision_features=vision_feats,
                past_waypoints=batch["past_waypoints"],
                past_velocity=batch["past_velocity"],
                navigation_command=batch["navigation_command"],
                target_trajectory=batch.get("target_trajectory"),
            )

        trajectory = planning_out.get(
            "trajectory",
            planning_out.get("target_trajectory", torch.zeros(
                vision_feats.shape[0],
                self.config.planning_horizon,
                self.config.planning_waypoint_dim,
                device=vision_feats.device,
            )),
        )  # [B, horizon * waypoint_dim] or [B, horizon, waypoint_dim]

        # Flatten trajectory for projection
        if trajectory.dim() == 3:
            traj_flat = trajectory.reshape(trajectory.shape[0], -1)  # [B, horizon*waypoint_dim]
        else:
            traj_flat = trajectory

        # Project trajectory to text conditioning space
        planning_cond = self.planning_to_text(traj_flat)  # [B, projector_dim]

        # Combine vision + planning conditioning for understanding
        vision_cond = self.vision_to_understanding(vision_feats)  # [B, projector_dim]
        combined_cond = vision_cond + planning_cond  # [B, projector_dim]

        # --- Understanding with planning-conditioned input ---
        understanding_out = self.understanding_expert(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            pixel_values=combined_cond,
            labels=batch.get("labels"),
        )

        # --- Aggregate losses ---
        weights = self.loss_weights["cot"]
        result: Dict[str, torch.Tensor] = {}

        understanding_loss = understanding_out.get("loss", torch.tensor(0.0))
        planning_loss = planning_out.get("loss", torch.tensor(0.0))

        result["understanding_loss"] = understanding_loss
        result["planning_loss"] = planning_loss
        result["loss"] = (
            weights["understanding_loss"] * understanding_loss
            + weights["planning_loss"] * planning_loss
        )

        if "logits" in understanding_out:
            result["logits"] = understanding_out["logits"]
        if "trajectory" in planning_out:
            result["trajectory"] = planning_out["trajectory"]

        return result

    def _forward_joint(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Joint fine-tuning stage: all experts active, end-to-end.

        Expected batch keys: union of ``_forward_understanding``,
        ``_forward_planning_generation``, and ``_forward_cot``.

        Returns:
            Dict with ``'loss'``, ``'understanding_loss'``,
            ``'planning_loss'``, ``'generation_loss'``.
        """
        pixel_values = batch["pixel_values"]  # [B, 3, H, W]

        # Shared vision features
        vision_feats = self.vision_encoder(pixel_values)  # [B, vision_out_dim]

        weights = self.loss_weights["joint"]
        result: Dict[str, torch.Tensor] = {}
        total_loss = torch.tensor(0.0, device=vision_feats.device)

        # --- Planning ---
        planning_out = self.planning_expert(
            vision_features=vision_feats,
            past_waypoints=batch["past_waypoints"],
            past_velocity=batch["past_velocity"],
            navigation_command=batch["navigation_command"],
            target_trajectory=batch.get("target_trajectory"),
        )
        planning_loss = planning_out.get("loss", torch.tensor(0.0))
        result["planning_loss"] = planning_loss
        total_loss = total_loss + weights["planning_loss"] * planning_loss

        # --- Generation ---
        vision_gen_cond = self.vision_to_generation(vision_feats)
        generation_out = self.generation_expert(
            past_frames=batch["past_frames"],
            vision_features=vision_gen_cond,
            future_frames=batch.get("future_frames"),
        )
        generation_loss = generation_out.get("loss", torch.tensor(0.0))
        result["generation_loss"] = generation_loss
        total_loss = total_loss + weights["generation_loss"] * generation_loss

        # --- Chain-of-Thought: planning -> understanding ---
        trajectory = planning_out.get("trajectory")
        if trajectory is None:
            trajectory = batch.get("target_trajectory", torch.zeros(
                vision_feats.shape[0],
                self.config.planning_horizon,
                self.config.planning_waypoint_dim,
                device=vision_feats.device,
            ))

        if trajectory.dim() == 3:
            traj_flat = trajectory.reshape(trajectory.shape[0], -1)
        else:
            traj_flat = trajectory

        planning_cond = self.planning_to_text(traj_flat)
        vision_cond = self.vision_to_understanding(vision_feats)
        combined_cond = vision_cond + planning_cond

        # --- Understanding ---
        understanding_out = self.understanding_expert(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            pixel_values=combined_cond,
            labels=batch.get("labels"),
        )
        understanding_loss = understanding_out.get("loss", torch.tensor(0.0))
        result["understanding_loss"] = understanding_loss
        total_loss = total_loss + weights["understanding_loss"] * understanding_loss

        result["loss"] = total_loss

        # Pass through predictions
        if "logits" in understanding_out:
            result["logits"] = understanding_out["logits"]
        if "trajectory" in planning_out:
            result["trajectory"] = planning_out["trajectory"]
        if "future_frames" in generation_out:
            result["future_frames"] = generation_out["future_frames"]

        return result

    # ------------------------------------------------------------------
    # Parameter management
    # ------------------------------------------------------------------

    def _freeze_experts(self, stage: str) -> None:
        """Freeze / unfreeze expert parameters based on training stage.

        Freeze policy:

        +----------------------+----------+----------+----------+----------+
        | Stage                | Vision   | Underst. | Planning | Gener.   |
        +======================+==========+==========+==========+==========+
        | understanding        | frozen   | train    | frozen   | frozen   |
        +----------------------+----------+----------+----------+----------+
        | planning_generation  | frozen   | frozen   | train    | train    |
        +----------------------+----------+----------+----------+----------+
        | cot                  | frozen   | train    | frozen   | frozen   |
        +----------------------+----------+----------+----------+----------+
        | joint                | train    | train    | train    | train    |
        +----------------------+----------+----------+----------+----------+

        Args:
            stage: Training stage name.
        """
        # Start by freezing everything
        self._set_requires_grad(False)

        if stage == "understanding":
            self._set_requires_grad(self.understanding_expert, True)
            self._set_requires_grad(self.vision_to_understanding, True)

        elif stage == "planning_generation":
            self._set_requires_grad(self.planning_expert, True)
            self._set_requires_grad(self.generation_expert, True)
            self._set_requires_grad(self.vision_to_generation, True)

        elif stage == "cot":
            self._set_requires_grad(self.understanding_expert, True)
            self._set_requires_grad(self.vision_to_understanding, True)
            self._set_requires_grad(self.planning_to_text, True)

        elif stage == "joint":
            # Everything is trainable
            self._set_requires_grad(True)

        else:
            raise ValueError(f"Unknown stage '{stage}'.")

    def _set_requires_grad(
        self,
        module: Union[bool, nn.Module],
        value: bool = True,
    ) -> None:
        """Set ``requires_grad`` on all parameters of a module.

        If *module* is a ``bool``, apply to the entire ``self`` (all
        parameters) using the bool as the value.  Otherwise apply only to
        the given sub-module.

        Args:
            module: Either a boolean flag (apply to all) or an ``nn.Module``.
            value: Whether to enable gradient computation (only used when
                   *module* is an nn.Module).
        """
        if isinstance(module, bool):
            for p in self.parameters():
                p.requires_grad = module
        else:
            for p in module.parameters():
                p.requires_grad = value

    def get_params(self, stage: str) -> List[Dict[str, Any]]:
        """Return parameter groups to optimise for a given stage.

        This convenience method calls :meth:`_freeze_experts` and then
        collects all trainable parameters.  It also separates parameters
        into groups with different learning rates if desired.

        Args:
            stage: Training stage name.

        Returns:
            List of parameter-group dicts suitable for an optimizer.
        """
        self._freeze_experts(stage)

        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            logger.warning(f"No trainable parameters for stage '{stage}'.")

        # Single parameter group with default LR -- the caller can override
        # by passing ``lr`` to the optimizer.
        return [{"params": trainable}]

    # ------------------------------------------------------------------
    # Convenience inference methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        pixel_values: torch.Tensor,
        past_waypoints: torch.Tensor,
        past_velocity: torch.Tensor,
        navigation_command: torch.Tensor,
        past_frames: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run full inference: planning + generation + understanding.

        Args:
            pixel_values: Current observation, ``[B, 3, H, W]``.
            past_waypoints: Past trajectory, ``[B, T, 2]``.
            past_velocity: Past velocity, ``[B, T, 2]``.
            navigation_command: Nav command indices, ``[B]`` (long).
            past_frames: Past video frames, ``[B, T_past, 3, H, W]``.
            input_ids: Text prompt tokens, ``[B, S]``.
            attention_mask: Text attention mask, ``[B, S]``.

        Returns:
            Dict with ``'trajectory'``, ``'future_frames'`` (if past_frames
            given), and ``'text'`` (if input_ids given).
        """
        self.eval()
        results: Dict[str, Any] = {}

        # Vision features
        vision_feats = self.vision_encoder(pixel_values)

        # Planning
        planning_out = self.planning_expert(
            vision_features=vision_feats,
            past_waypoints=past_waypoints,
            past_velocity=past_velocity,
            navigation_command=navigation_command,
        )
        results["trajectory"] = planning_out["trajectory"]

        # Generation
        if past_frames is not None:
            vision_gen_cond = self.vision_to_generation(vision_feats)
            gen_out = self.generation_expert(
                past_frames=past_frames,
                vision_features=vision_gen_cond,
            )
            results["future_frames"] = gen_out["future_frames"]

        # Understanding
        if input_ids is not None:
            # Use planning trajectory as conditioning
            trajectory = planning_out["trajectory"]  # [B, horizon, waypoint_dim]
            traj_flat = trajectory.reshape(trajectory.shape[0], -1)
            planning_cond = self.planning_to_text(traj_flat)
            vision_cond = self.vision_to_understanding(vision_feats)
            combined_cond = vision_cond + planning_cond

            text = self.understanding_expert.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=combined_cond,
            )
            results["text"] = text

        return results
