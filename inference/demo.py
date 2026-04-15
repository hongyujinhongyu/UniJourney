"""Interactive demo for UniUGP inference.

Usage::

    python -m inference.demo --image data/samples/images/sample_0001.png
    python -m inference.demo --image_dir data/samples/images/
    python -m inference.demo --checkpoint outputs/best.pt

Provides an argparse CLI that loads a UniUGP model, runs inference on
sample images, and prints the results (predicted trajectory, generated
text, etc.) to the console.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import torch

from models.uniugp import UniUGP, UniUGPConfig
from inference.pipeline import UniUGPPipeline

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="UniUGP Interactive Demo -- run inference on sample images.",
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single input image.",
    )
    parser.add_argument(
        "--image_dir", type=str, default=None,
        help="Path to a directory of input images (processes all PNG/JPG files).",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to a model checkpoint (.pt or .pth).",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device for inference (default: auto).",
    )
    parser.add_argument(
        "--image_size", type=int, default=224,
        help="Input image size (default: 224).",
    )
    parser.add_argument(
        "--question", type=str, default=None,
        help="Text question for the understanding expert.",
    )
    parser.add_argument(
        "--navigation_command", type=str, default="go_straight",
        choices=["go_straight", "turn_left", "turn_right", "stop"],
        help="Navigation command for planning (default: go_straight).",
    )
    parser.add_argument(
        "--no_smooth", action="store_true",
        help="Disable trajectory smoothing.",
    )
    return parser.parse_args()


def collect_images(args: argparse.Namespace) -> list:
    """Collect image paths from --image or --image_dir."""
    from PIL import Image

    paths = []
    if args.image is not None:
        if not os.path.isfile(args.image):
            logger.error("Image not found: %s", args.image)
            sys.exit(1)
        paths.append(args.image)

    if args.image_dir is not None:
        if not os.path.isdir(args.image_dir):
            logger.error("Directory not found: %s", args.image_dir)
            sys.exit(1)
        for fname in sorted(os.listdir(args.image_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(args.image_dir, fname))

    if not paths:
        logger.error("No images found. Use --image or --image_dir.")
        sys.exit(1)

    return paths


def main() -> None:
    """Run the interactive demo."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    args = parse_args()
    image_paths = collect_images(args)

    logger.info("Found %d image(s).", len(image_paths))

    # Build pipeline
    config = UniUGPConfig()
    pipeline = UniUGPPipeline(
        config=config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        image_size=args.image_size,
    )

    logger.info("Model loaded on device: %s", pipeline.device)

    # Run inference on each image
    for i, img_path in enumerate(image_paths):
        logger.info("=" * 60)
        logger.info("Image %d/%d: %s", i + 1, len(image_paths), img_path)

        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(img_path).convert("RGB")
        except Exception as exc:
            logger.error("Failed to load image '%s': %s", img_path, exc)
            continue

        results = pipeline.predict(
            image=pil_img,
            navigation_command=args.navigation_command,
            question=args.question,
            smooth_trajectory=not args.no_smooth,
        )

        # Print results
        print(f"\n--- Results for {os.path.basename(img_path)} ---")
        print(f"Navigation command: {results['navigation_command']}")

        if results["trajectory"] is not None:
            traj = results["trajectory"]
            print(f"Predicted trajectory shape: {traj.shape}")
            print(f"  Start point: ({traj[0][0]:.3f}, {traj[0][1]:.3f})")
            print(f"  End point:   ({traj[-1][0]:.3f}, {traj[-1][1]:.3f})")
            # Print first 5 waypoints
            for j in range(min(5, len(traj))):
                print(f"  WP {j:2d}: ({traj[j][0]:.3f}, {traj[j][1]:.3f})")
            if len(traj) > 5:
                print(f"  ... ({len(traj) - 5} more waypoints)")

        if "text" in results and results["text"] is not None:
            text_out = results["text"]
            print(f"Understanding output:")
            print(f"  Raw text: {text_out['raw_text'][:200]}...")
            if text_out.get("is_yes") is not None:
                print(f"  Yes/No: {text_out['is_yes']}")
            if text_out.get("choice") is not None:
                print(f"  Choice: {text_out['choice']}")
            if text_out.get("action"):
                print(f"  Action: {text_out['action']}")

        if "future_frames" in results:
            print(f"Generated {len(results['future_frames'])} future frames.")

        print()

    logger.info("Demo complete.")


if __name__ == "__main__":
    main()
