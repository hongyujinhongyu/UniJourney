"""UniUGP Evaluation Package.

Provides evaluation harnesses and metrics for each expert:
- Understanding: exact match, keyword match accuracy
- Planning: ADE, FDE, collision rate
- Generation: MSE, SSIM
- CoT: keyword accuracy
"""

from evaluation.metrics.l2_distance import compute_ade, compute_fde
from evaluation.metrics.collision_rate import compute_collision_rate
from evaluation.metrics.accuracy import exact_match_accuracy, keyword_match_accuracy

__all__ = [
    "compute_ade",
    "compute_fde",
    "compute_collision_rate",
    "exact_match_accuracy",
    "keyword_match_accuracy",
]
