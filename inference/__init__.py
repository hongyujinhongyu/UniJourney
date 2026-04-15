"""UniUGP Inference Package.

Provides post-processing, end-to-end inference pipeline, and interactive demo
for the UniUGP autonomous driving model.
"""


def __getattr__(name: str):
    """Lazy import to avoid pulling in heavy dependencies at import time."""
    if name == "TrajectorySmoother":
        from inference.postprocessor import TrajectorySmoother
        return TrajectorySmoother
    elif name == "TextParser":
        from inference.postprocessor import TextParser
        return TextParser
    elif name == "UniUGPPipeline":
        from inference.pipeline import UniUGPPipeline
        return UniUGPPipeline
    raise AttributeError(f"module 'inference' has no attribute '{name}'")


__all__ = [
    "TrajectorySmoother",
    "TextParser",
    "UniUGPPipeline",
]
