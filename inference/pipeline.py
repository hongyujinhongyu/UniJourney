"""End-to-end inference pipeline for UniUGP.

Loads a trained UniUGP model, processes images, and runs planning,
generation, and understanding in a single forward pass.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode
    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False
    import torch.nn.functional as F

from models.uniugp import UniUGP, UniUGPConfig
from models.tokenizers import NAV_COMMANDS
from inference.postprocessor import TrajectorySmoother, TextParser

logger = logging.getLogger(__name__)


class UniUGPPipeline:
    """End-to-end inference pipeline for UniUGP.

    Loads a model checkpoint, preprocesses images, runs the full inference
    pipeline (vision encoding, planning, generation, understanding), and
    post-processes outputs.

    Args:
        config: A :class:`UniUGPConfig` instance.  If ``None``, the default
            config is used.
        checkpoint_path: Path to a model checkpoint (``.pt`` or ``.pth``).
            If ``None``, the model is used with random weights.
        device: Device to run inference on (``"auto"``, ``"cuda"``,
            ``"mps"``, or ``"cpu"``).  ``"auto"`` selects the best available.
        image_size: Input image size for preprocessing (default 224).
    """

    def __init__(
        self,
        config: Optional[UniUGPConfig] = None,
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
        image_size: int = 224,
    ) -> None:
        self.image_size = image_size

        # Resolve device
        self.device = self._resolve_device(device)

        # Build config
        if config is None:
            config = UniUGPConfig()
        self.config = config

        # Build model
        self.model = UniUGP(config).to(self.device)
        self.model.eval()

        # Load checkpoint
        if checkpoint_path is not None and os.path.isfile(checkpoint_path):
            self._load_checkpoint(checkpoint_path)
            logger.info("Loaded checkpoint from '%s'.", checkpoint_path)
        elif checkpoint_path is not None:
            logger.warning("Checkpoint '%s' not found; using random weights.", checkpoint_path)

        # Post-processors
        self.trajectory_smoother = TrajectorySmoother(window_size=5)
        self.text_parser = TextParser()

        # Image transform
        if _HAS_TORCHVISION:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])
        else:
            # Fallback: manual resize + to tensor without torchvision
            self.transform = self._manual_transform

    def _manual_transform(self, image: Image.Image) -> torch.Tensor:
        """Resize and convert PIL image to tensor without torchvision."""
        image = image.resize((self.image_size, self.image_size), Image.BICUBIC)
        arr = np.array(image, dtype=np.float32) / 255.0  # [H, W, 3]
        return torch.from_numpy(arr.transpose(2, 0, 1))  # [3, H, W]

    def _resolve_device(self, device: str) -> torch.device:
        """Resolve the device string to a torch.device."""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device)

    def _load_checkpoint(self, path: str) -> None:
        """Load model weights from a checkpoint file."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            self.model.load_state_dict(checkpoint)
        else:
            raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        past_waypoints: Optional[List[List[float]]] = None,
        past_velocity: Optional[List[List[float]]] = None,
        navigation_command: str = "go_straight",
        past_frames: Optional[List[Image.Image]] = None,
        question: Optional[str] = None,
        smooth_trajectory: bool = True,
    ) -> Dict[str, Any]:
        """Run full inference on a single image.

        Args:
            image: Input PIL image.
            past_waypoints: Past trajectory waypoints, list of [x, y] pairs.
                Default: zeros of shape [16, 2].
            past_velocity: Past velocity vectors, list of [vx, vy] pairs.
                Default: zeros of shape [16, 2].
            navigation_command: Navigation command string (key in
                ``NAV_COMMANDS``, e.g. ``"go_straight"``).
            past_frames: Optional list of past PIL images for generation.
            question: Optional text question for understanding.
            smooth_trajectory: Whether to apply moving-average smoothing
                to the predicted trajectory (default ``True``).

        Returns:
            Dictionary with keys:
            - ``"trajectory"``: numpy array of shape ``[horizon, 2]``.
            - ``"future_frames"``: list of PIL images (if past_frames given).
            - ``"text"``: parsed understanding output (if question given).
            - ``"navigation_command"``: the input command string.
        """
        # Default past waypoints and velocity
        if past_waypoints is None:
            past_waypoints = [[0.0, 0.0]] * 16
        if past_velocity is None:
            past_velocity = [[0.0, 0.0]] * 16

        # Preprocess image
        pixel_values = self.transform(image).unsqueeze(0).to(self.device)  # [1, 3, H, W]

        # Prepare past waypoints: [1, T, 2]
        wp_tensor = torch.tensor([past_waypoints], dtype=torch.float32, device=self.device)
        vel_tensor = torch.tensor([past_velocity], dtype=torch.float32, device=self.device)

        # Navigation command: [1]
        nav_idx = NAV_COMMANDS.get(navigation_command, 0)
        nav_tensor = torch.tensor([nav_idx], dtype=torch.long, device=self.device)

        # Optional: past frames for generation
        past_frames_tensor = None
        if past_frames is not None:
            frames_list = [self.transform(f) for f in past_frames]
            past_frames_tensor = torch.stack(frames_list, dim=0).unsqueeze(0).to(self.device)
            # [1, T_past, 3, H, W]

        # Optional: text input for understanding
        input_ids = None
        attention_mask = None
        if question is not None:
            # Simple tokenisation: use token ids as a placeholder
            tokens = list(range(len(question)))  # trivial tokenisation
            input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            attention_mask = torch.ones(1, len(tokens), dtype=torch.long, device=self.device)

        # Run model prediction
        results = self.model.predict(
            pixel_values=pixel_values,
            past_waypoints=wp_tensor,
            past_velocity=vel_tensor,
            navigation_command=nav_tensor,
            past_frames=past_frames_tensor,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Post-process trajectory
        trajectory = results.get("trajectory")  # [1, horizon, 2]
        if trajectory is not None:
            trajectory = trajectory.cpu()
            if smooth_trajectory:
                trajectory = self.trajectory_smoother(trajectory)
            trajectory_np = trajectory.squeeze(0).numpy()
        else:
            trajectory_np = None

        # Post-process text
        text_result = None
        if "text" in results:
            text_result = self.text_parser(results["text"])

        # Build output
        output: Dict[str, Any] = {
            "trajectory": trajectory_np,
            "navigation_command": navigation_command,
        }

        if text_result is not None:
            output["text"] = text_result

        if "future_frames" in results:
            # Convert future frames to PIL images
            future_frames = results["future_frames"].cpu()
            output["future_frames"] = self._tensor_to_images(future_frames)

        return output

    def _tensor_to_images(self, frames: torch.Tensor) -> List[Image.Image]:
        """Convert a tensor of frames to PIL images.

        Args:
            frames: ``[B, n_future, 3, H, W]`` or ``[n_future, 3, H, W]``.

        Returns:
            List of PIL images.
        """
        if frames.dim() == 5:
            frames = frames[0]  # Take first batch item

        images = []
        for i in range(frames.shape[0]):
            # Tanh output -> [0, 1]
            frame = frames[i].clamp(-1, 1)
            frame = (frame + 1) / 2
            frame = frame.clamp(0, 1)
            # To uint8
            frame_np = (frame * 255).to(torch.uint8).permute(1, 2, 0).numpy()
            images.append(Image.fromarray(frame_np))
        return images
