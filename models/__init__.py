"""UniUGP Models Package.

Provides lazy imports for all model components to avoid unnecessary
GPU/CPU memory allocation at import time.
"""


def __getattr__(name: str):
    """Lazy import model classes and utilities on first access."""
    lazy_imports = {
        "FeatureProjector": ("models.projector", "FeatureProjector"),
        "FlowMatchingNetwork": ("models.flow_matching", "FlowMatchingNetwork"),
        "MixtureOfTokens": ("models.mot", "MixtureOfTokens"),
        "NAV_COMMANDS": ("models.tokenizers", "NAV_COMMANDS"),
        "NAV_COMMANDS_INV": ("models.tokenizers", "NAV_COMMANDS_INV"),
        "UNDERSTANDING_START": ("models.tokenizers", "UNDERSTANDING_START"),
        "UNDERSTANDING_END": ("models.tokenizers", "UNDERSTANDING_END"),
        "PLANNING_START": ("models.tokenizers", "PLANNING_START"),
        "PLANNING_END": ("models.tokenizers", "PLANNING_END"),
        "GENERATION_START": ("models.tokenizers", "GENERATION_START"),
        "GENERATION_END": ("models.tokenizers", "GENERATION_END"),
        "TRAJ_START": ("models.tokenizers", "TRAJ_START"),
        "TRAJ_END": ("models.tokenizers", "TRAJ_END"),
        "COT_START": ("models.tokenizers", "COT_START"),
        "COT_END": ("models.tokenizers", "COT_END"),
        "IMAGE_TOKEN": ("models.tokenizers", "IMAGE_TOKEN"),
        "TASK_TYPES": ("models.tokenizers", "TASK_TYPES"),
        "STAGE_TASK_MAP": ("models.tokenizers", "STAGE_TASK_MAP"),
        # Core model classes
        "SharedVisionEncoder": ("models.vision_encoder", "SharedVisionEncoder"),
        "SpatialEncoder": ("models.cascaded_vae", "SpatialEncoder"),
        "SpatialDecoder": ("models.cascaded_vae", "SpatialDecoder"),
        "TemporalPredictor": ("models.cascaded_vae", "TemporalPredictor"),
        "GenerationExpert": ("models.cascaded_vae", "GenerationExpert"),
        "UnderstandingExpert": ("models.understanding_expert", "UnderstandingExpert"),
        "PlanningExpert": ("models.planning_expert", "PlanningExpert"),
        "UniUGP": ("models.uniugp", "UniUGP"),
        "UniUGPConfig": ("models.uniugp", "UniUGPConfig"),
    }

    if name in lazy_imports:
        module_path, attr_name = lazy_imports[name]
        import importlib
        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value

    raise AttributeError(f"module 'models' has no attribute '{name}'")


__all__ = [
    "FeatureProjector",
    "FlowMatchingNetwork",
    "MixtureOfTokens",
    "NAV_COMMANDS",
    "NAV_COMMANDS_INV",
    "UNDERSTANDING_START",
    "UNDERSTANDING_END",
    "PLANNING_START",
    "PLANNING_END",
    "GENERATION_START",
    "GENERATION_END",
    "TRAJ_START",
    "TRAJ_END",
    "COT_START",
    "COT_END",
    "IMAGE_TOKEN",
    "TASK_TYPES",
    "STAGE_TASK_MAP",
    "SharedVisionEncoder",
    "SpatialEncoder",
    "SpatialDecoder",
    "TemporalPredictor",
    "GenerationExpert",
    "UnderstandingExpert",
    "PlanningExpert",
    "UniUGP",
    "UniUGPConfig",
]
