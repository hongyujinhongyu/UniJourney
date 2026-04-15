"""
Training module for UniUGP.

Provides loss functions, learning-rate schedulers, callbacks, per-stage
trainers, and a main orchestrator for the four-stage training curriculum:

    1. understanding        -- VLM fine-tuning on captioning / QA
    2. planning_generation  -- trajectory prediction + future-frame generation
    3. cot                  -- chain-of-thought reasoning (planning -> understanding)
    4. joint                -- end-to-end fine-tuning of all experts
"""


def __getattr__(name: str):
    """Lazy import to avoid loading all submodules at once."""
    _imports = {
        "UnderstandingLoss": ("training.losses", "UnderstandingLoss"),
        "PlanningLoss": ("training.losses", "PlanningLoss"),
        "GenerationLoss": ("training.losses", "GenerationLoss"),
        "CombinedLoss": ("training.losses", "CombinedLoss"),
        "get_scheduler": ("training.schedulers", "get_scheduler"),
        "CosineAnnealingWarmRestartsWrapper": ("training.schedulers", "CosineAnnealingWarmRestartsWrapper"),
        "CheckpointSaver": ("training.callbacks", "CheckpointSaver"),
        "MetricLogger": ("training.callbacks", "MetricLogger"),
        "set_seed": ("training.utils", "set_seed"),
        "get_device": ("training.utils", "get_device"),
        "count_parameters": ("training.utils", "count_parameters"),
        "freeze_module": ("training.utils", "freeze_module"),
        "unfreeze_module": ("training.utils", "unfreeze_module"),
        "StageTrainer": ("training.stage_trainer", "StageTrainer"),
        "Trainer": ("training.trainer", "Trainer"),
    }
    if name in _imports:
        import importlib
        mod_path, attr = _imports[name]
        mod = importlib.import_module(mod_path)
        globals()[name] = getattr(mod, attr)
        return globals()[name]
    raise AttributeError(f"module 'training' has no attribute '{name}'")


__all__ = [
    "UnderstandingLoss",
    "PlanningLoss",
    "GenerationLoss",
    "CombinedLoss",
    "get_scheduler",
    "CosineAnnealingWarmRestartsWrapper",
    "CheckpointSaver",
    "MetricLogger",
    "set_seed",
    "get_device",
    "count_parameters",
    "freeze_module",
    "unfreeze_module",
    "StageTrainer",
    "Trainer",
]
