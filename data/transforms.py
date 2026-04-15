"""
Image transforms for UniUGP.

Provides:
- ``ImageTransform``: standard resize + ImageNet-normalised tensor conversion.
- ``get_default_transform``: convenience factory for the above.
- ``SimpleTransform``: lightweight placeholder that converts a PIL image to a
  plain tensor **without** ImageNet normalisation (useful for planning /
  generation experts that operate on raw pixel values).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

try:
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode
    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False

# ImageNet channel-wise statistics
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _pil_to_tensor(image_pil: Image.Image) -> torch.Tensor:
    """Convert PIL image to float tensor [0, 1] without torchvision."""
    arr = np.array(image_pil, dtype=np.float32) / 255.0  # [H, W, 3]
    return torch.from_numpy(arr.transpose(2, 0, 1))  # [3, H, W]


def _normalize(tensor: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet normalization to a [0, 1] tensor."""
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


class ImageTransform:
    """Standard image transform: resize -> to-tensor -> ImageNet normalise.

    Parameters
    ----------
    size : int
        Target square resolution (default ``224``).
    """

    def __init__(self, size: int = 224) -> None:
        self.size = size
        if _HAS_TORCHVISION:
            self.transform = transforms.Compose([
                transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ])
        else:
            self.transform = None  # use _apply_fallback

    def _apply_fallback(self, image_pil: Image.Image) -> torch.Tensor:
        """Fallback when torchvision is not available."""
        image_pil = image_pil.resize((self.size, self.size), Image.BICUBIC)
        tensor = _pil_to_tensor(image_pil)
        return _normalize(tensor)

    def __call__(self, image_pil: Image.Image, size: Optional[int] = None) -> torch.Tensor:
        """Apply the transform pipeline.

        Parameters
        ----------
        image_pil : PIL.Image.Image
            Input image in PIL format.
        size : int, optional
            Override target size for this call.  When ``None`` the size set at
            construction time is used.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(3, size, size)``.
        """
        if not _HAS_TORCHVISION:
            if size is not None and size != self.size:
                old_size = self.size
                self.size = size
                result = self._apply_fallback(image_pil)
                self.size = old_size
                return result
            return self._apply_fallback(image_pil)

        if size is not None and size != self.size:
            t = transforms.Compose([
                transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ])
            return t(image_pil)
        return self.transform(image_pil)


class SimpleTransform:
    """Lightweight transform: resize -> to-tensor (no ImageNet normalisation).

    This is intended for planning / trajectory generation experts where
    pretrained-style normalisation may not be appropriate or where the expert
    expects raw [0, 1] pixel tensors.
    """

    def __init__(self, size: int = 224) -> None:
        self.size = size
        if _HAS_TORCHVISION:
            self.transform = transforms.Compose([
                transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),  # yields float32 in [0, 1]
            ])
        else:
            self.transform = None

    def _apply_fallback(self, image_pil: Image.Image) -> torch.Tensor:
        """Fallback when torchvision is not available."""
        image_pil = image_pil.resize((self.size, self.size), Image.BICUBIC)
        return _pil_to_tensor(image_pil)

    def __call__(self, image_pil: Image.Image, size: Optional[int] = None) -> torch.Tensor:
        """Apply the simple transform pipeline.

        Parameters
        ----------
        image_pil : PIL.Image.Image
            Input image in PIL format.
        size : int, optional
            Override target size for this call.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(3, size, size)`` with values in ``[0, 1]``.
        """
        if not _HAS_TORCHVISION:
            if size is not None and size != self.size:
                old_size = self.size
                self.size = size
                result = self._apply_fallback(image_pil)
                self.size = old_size
                return result
            return self._apply_fallback(image_pil)

        if size is not None and size != self.size:
            t = transforms.Compose([
                transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])
            return t(image_pil)
        return self.transform(image_pil)


def get_default_transform(size: int = 224) -> ImageTransform:
    """Return a default ``ImageTransform`` with ImageNet normalisation.

    Parameters
    ----------
    size : int
        Target square resolution (default ``224``).

    Returns
    -------
    ImageTransform
    """
    return ImageTransform(size=size)
