"""FastAPI REST API for UniUGP inference.

Provides a ``/predict`` endpoint that accepts an uploaded image and
optional JSON parameters, runs the UniUGP model, and returns predictions
as JSON.

Usage::

    uvicorn deployment.api:app --host 0.0.0.0 --port 8000

    curl -X POST http://localhost:8000/predict \\
        -F "image=@scene.jpg" \\
        -F 'config={"navigation_command": "go_straight", "question": "Is there a pedestrian?"}'
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

logger = logging.getLogger(__name__)

# Global pipeline instance (lazy-loaded)
_pipeline = None
_app = None


def get_app(
    checkpoint_path: Optional[str] = None,
    device: str = "auto",
    image_size: int = 224,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        checkpoint_path: Optional path to a model checkpoint.
        device: Device for inference.
        image_size: Input image size.

    Returns:
        Configured FastAPI application.
    """
    global _pipeline, _app

    if _app is not None:
        return _app

    _app = FastAPI(
        title="UniUGP API",
        description="Unified Universal Grounding and Planning for autonomous driving.",
        version="0.1.0",
    )

    @_app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "ok"}

    @_app.post("/predict")
    async def predict(
        image: UploadFile = File(..., description="Input driving scene image."),
        navigation_command: str = Form("go_straight", description="Navigation command."),
        question: Optional[str] = Form(None, description="Optional question for understanding."),
        smooth_trajectory: bool = Form(True, description="Whether to smooth the trajectory."),
    ):
        """Run UniUGP inference on an uploaded image.

        Returns predicted trajectory, understanding output, and optionally
        generated future frames.
        """
        global _pipeline

        # Lazy-load pipeline on first request
        if _pipeline is None:
            from models.uniugp import UniUGPConfig
            from inference.pipeline import UniUGPPipeline

            config = UniUGPConfig()
            _pipeline = UniUGPPipeline(
                config=config,
                checkpoint_path=checkpoint_path,
                device=device,
                image_size=image_size,
            )
            logger.info("Pipeline loaded on device: %s", _pipeline.device)

        # Read image
        image_bytes = await image.read()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Run inference
        results = _pipeline.predict(
            image=pil_img,
            navigation_command=navigation_command,
            question=question,
            smooth_trajectory=smooth_trajectory,
        )

        # Build JSON response
        response: Dict[str, Any] = {
            "navigation_command": results["navigation_command"],
        }

        if results["trajectory"] is not None:
            traj = results["trajectory"]
            response["trajectory"] = traj.tolist()

        if "text" in results and results["text"] is not None:
            text_out = results["text"]
            response["understanding"] = {
                "raw_text": text_out["raw_text"],
                "answer": text_out["answer"],
                "is_yes": text_out.get("is_yes"),
                "choice": text_out.get("choice"),
            }

        if "future_frames" in results:
            response["num_future_frames"] = len(results["future_frames"])

        return response

    return _app


# Default app instance for uvicorn
app = get_app()
