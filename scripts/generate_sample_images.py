"""Generate placeholder sample images for the UniUGP project.

Creates small random PNG images in data/samples/images/.

Usage::

    cd /path/to/UniUGP
    python scripts/generate_sample_images.py
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(PROJECT_ROOT, "data", "samples", "images")

os.makedirs(IMAGE_DIR, exist_ok=True)

for i in range(1, 3):
    filename = f"sample_{i:04d}.png"
    filepath = os.path.join(IMAGE_DIR, filename)
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    img.save(filepath)
    print(f"Created {filepath}")


print("Done. Sample images created.")
