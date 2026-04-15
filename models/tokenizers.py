"""Tokenizers and constants for the UniUGP navigation task vocabulary.

Defines navigation commands, special delimiter tokens for the multi-stage
prompt template, task type labels, and the mapping from training stages
to task groups.
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Navigation command vocabulary  (command string -> integer index)
# ---------------------------------------------------------------------------
NAV_COMMANDS: Dict[str, int] = {
    "go_straight": 0,
    "turn_left": 1,
    "turn_right": 2,
    "stop": 3,
}

NAV_COMMANDS_INV: Dict[int, str] = {v: k for k, v in NAV_COMMANDS.items()}

# Number of navigation commands (used for embedding table sizing)
NUM_NAV_COMMANDS: int = len(NAV_COMMANDS)

# ---------------------------------------------------------------------------
# Special token string constants used in the structured prompt template
# ---------------------------------------------------------------------------
UNDERSTANDING_START: str = "<|understanding_start|>"
UNDERSTANDING_END: str = "<|understanding_end|>"
PLANNING_START: str = "<|planning_start|>"
PLANNING_END: str = "<|planning_end|>"
GENERATION_START: str = "<|generation_start|>"
GENERATION_END: str = "<|generation_end|>"
TRAJ_START: str = "<|traj_start|>"
TRAJ_END: str = "<|traj_end|>"
COT_START: str = "<|cot_start|>"
COT_END: str = "<|cot_end|>"
IMAGE_TOKEN: str = "<image>"

# ---------------------------------------------------------------------------
# All task types recognised by the system
# ---------------------------------------------------------------------------
TASK_TYPES: List[str] = [
    "small_object",
    "accident_prediction",
    "accident_relationship",
    "trajectory_planning",
    "instruction_following",
    "causal_cot",
]

# ---------------------------------------------------------------------------
# Mapping from training stage to the set of tasks trained in that stage
# ---------------------------------------------------------------------------
STAGE_TASK_MAP: Dict[int, List[str]] = {
    1: [
        "small_object",
        "accident_prediction",
        "accident_relationship",
    ],
    2: [
        "trajectory_planning",
    ],
    3: [
        "causal_cot",
    ],
    4: [
        "instruction_following",
    ],
}

# ---------------------------------------------------------------------------
# Convenience: all special tokens in one list (useful when extending a
# tokenizer's vocabulary)
# ---------------------------------------------------------------------------
ALL_SPECIAL_TOKENS: List[str] = [
    UNDERSTANDING_START,
    UNDERSTANDING_END,
    PLANNING_START,
    PLANNING_END,
    GENERATION_START,
    GENERATION_END,
    TRAJ_START,
    TRAJ_END,
    COT_START,
    COT_END,
    IMAGE_TOKEN,
]
