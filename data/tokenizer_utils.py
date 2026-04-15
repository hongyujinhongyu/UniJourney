"""
Tokenizer and processor utilities for UniUGP.

Provides helpers to load the Qwen2-VL tokenizer / processor and build chat
messages suitable for training.  When Qwen2-VL is **not** available (e.g. the
model weights have not been downloaded), every function falls back to a simple
``AutoTokenizer`` (``bert-base-uncased``) so that the rest of the pipeline can
still run without errors.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-import guard
# ---------------------------------------------------------------------------

_QWEN_AVAILABLE = True
try:
    from transformers import AutoProcessor, AutoTokenizer
except ImportError:
    _QWEN_AVAILABLE = False
    logger.warning(
        "transformers is not installed. Tokenizer utilities will use "
        "a no-op fallback tokenizer."
    )

# Processor-level import -- may fail if qwen2_vl is not in the installed
# transformers version.
_QWEN_VL_PROCESSOR_AVAILABLE = True
try:
    from transformers import Qwen2VLProcessor  # noqa: F401  -- availability check
except (ImportError, AttributeError):
    _QWEN_VL_PROCESSOR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_QWEN_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
_FALLBACK_TOKENIZER_NAME = "bert-base-uncased"

_SYSTEM_PROMPT = (
    "You are an expert autonomous driving assistant. "
    "You analyse driving scenes, reason about causal relationships, "
    "plan safe trajectories, and follow navigation instructions."
)

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def get_tokenizer_and_processor(
    model_name: str = _DEFAULT_QWEN_MODEL,
) -> Tuple[Any, Any]:
    """Load the Qwen2-VL tokenizer and image processor.

    If the Qwen2-VL processor cannot be instantiated (e.g. model not
    downloaded), a fallback ``AutoTokenizer`` is returned for *both* return
    values (the second element will be ``None``).

    Parameters
    ----------
    model_name : str
        Hugging Face model identifier.

    Returns
    -------
    tuple[tokenizer, processor]
    """
    if not _QWEN_AVAILABLE:
        logger.warning("transformers unavailable -- returning fallback tokenizer.")
        tok = _fallback_tokenizer()
        return tok, None

    # Try the full Qwen2-VL processor first.
    if _QWEN_VL_PROCESSOR_AVAILABLE:
        try:
            processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True,
            )
            tokenizer = processor.tokenizer
            logger.info("Loaded Qwen2-VL tokenizer + processor from '%s'.", model_name)
            return tokenizer, processor
        except Exception as exc:
            logger.warning(
                "Failed to load Qwen2-VL processor: %s  -- falling back.", exc
            )

    # Fallback: try AutoTokenizer with the requested model name.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        logger.info("Loaded AutoTokenizer from '%s' (no processor).", model_name)
        return tokenizer, None
    except Exception as exc:
        logger.warning(
            "Failed to load tokenizer '%s': %s  -- using bert-base-uncased fallback.",
            model_name, exc,
        )

    tok = _fallback_tokenizer()
    return tok, None


def _fallback_tokenizer():
    """Return a lightweight fallback tokenizer."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(_FALLBACK_TOKENIZER_NAME)
    except Exception as exc:
        logger.error("Could not load fallback tokenizer: %s", exc)
        # Absolute last resort -- a trivial whitespace tokenizer.
        class _TrivialTokenizer:
            bos_token_id = 0
            eos_token_id = 1
            pad_token_id = 0

            def encode(self, text: str, **kwargs) -> List[int]:
                return list(range(len(text)))

            def decode(self, ids, **kwargs) -> str:
                return ""

            def __call__(self, text, **kwargs):
                return {"input_ids": self.encode(text), "attention_mask": [1] * len(text)}

        return _TrivialTokenizer()


def build_chat_messages(
    task: str,
    question: str,
    instruction: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Construct a chat-message list suitable for the Qwen2-VL chat template.

    Parameters
    ----------
    task : str
        One of ``"small_object"``, ``"accident_prediction"``,
        ``"accident_relationship"``, ``"causal_cot"``,
        ``"trajectory_planning"``, ``"instruction_following"``.
    question : str
        The user question (or prompt) for this sample.
    instruction : str, optional
        Natural-language driving instruction (only used for
        ``"instruction_following"`` tasks).

    Returns
    -------
    list[dict]
        A list of message dicts with ``"role"`` and ``"content"`` keys.
    """
    # Task-specific context preamble injected into the user message.
    task_context = {
        "small_object": "You are analysing a driving scene for small, long-tailed objects.",
        "accident_prediction": "You are predicting whether a traffic accident may occur.",
        "accident_relationship": "You are reasoning about causal relationships in a driving scene.",
        "causal_cot": "You are performing chain-of-thought reasoning for a driving decision.",
        "trajectory_planning": "You are predicting the future trajectory of the ego vehicle.",
        "instruction_following": "You are following a driving instruction to predict the future trajectory.",
    }

    preamble = task_context.get(task, "You are an autonomous driving assistant.")

    user_content = f"{preamble}\n\n{question}"
    if instruction is not None:
        user_content = f"{preamble}\n\nInstruction: {instruction}\n\n{question}"

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": ""},  # placeholder -- filled during training
    ]
    return messages


def apply_chat_template(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    **kwargs: Any,
) -> str:
    """Render *messages* into a single string using the tokenizer's chat template.

    Falls back to a simple concatenation if the tokenizer does not expose a
    ``apply_chat_template`` method.

    Parameters
    ----------
    tokenizer : Any
        A Hugging Face tokenizer (or the fallback trivial tokenizer).
    messages : list[dict]
        Chat messages as returned by :func:`build_chat_messages`.
    **kwargs
        Forwarded to ``tokenizer.apply_chat_template``.

    Returns
    -------
    str
        The formatted prompt / chat string.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, **kwargs
            )
        except Exception as exc:
            logger.warning("apply_chat_template failed: %s -- falling back.", exc)

    # Manual fallback: join role-tagged messages.
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "")
        parts.append(f"<|{role}|>\n{content}")
    return "\n".join(parts)


def create_labels(tokenizer: Any, text: str) -> List[int]:
    """Create label ids where non-assistant tokens are masked with ``-100``.

    The function tokenises *text* and returns a copy of ``input_ids`` where
    every token that belongs to the system or user portion is replaced by
    ``-100`` (so that the loss is only computed on the assistant's response).

    .. note::
        This is a best-effort implementation.  With the fallback tokenizer
        (which lacks role-aware tokenisation), **all** tokens are treated as
        assistant tokens (i.e. no masking) so that training can still proceed.

    Parameters
    ----------
    tokenizer : Any
        A Hugging Face tokenizer.
    text : str
        The full chat string (including system / user / assistant segments).

    Returns
    -------
    list[int]
        Label ids with ``-100`` for non-assistant tokens.
    """
    if hasattr(tokenizer, "encode"):
        input_ids = tokenizer.encode(text, add_special_tokens=True)
    elif hasattr(tokenizer, "__call__"):
        out = tokenizer(text, return_tensors=None)
        input_ids = out["input_ids"] if isinstance(out, dict) else out[0]
    else:
        input_ids = list(range(len(text)))

    # Attempt to find the last assistant turn and only keep those as labels.
    # The chat template produced by build_chat_messages ends with an empty
    # assistant content, so the last "<|ASSISTANT|>" marker is what we need.
    assistant_marker = "<|ASSISTANT|>"
    if assistant_marker in text:
        # Tokenise the prefix before the last assistant marker.
        prefix = text.rsplit(assistant_marker, 1)[0] + assistant_marker
        if hasattr(tokenizer, "encode"):
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
        elif hasattr(tokenizer, "__call__"):
            p_out = tokenizer(prefix, return_tensors=None)
            prefix_ids = p_out["input_ids"] if isinstance(p_out, dict) else p_out[0]
        else:
            prefix_ids = []

        # Mask everything before the assistant turn.
        num_prefix = len(prefix_ids)
        labels = [-100] * min(num_prefix, len(input_ids)) + input_ids[min(num_prefix, len(input_ids)):]
    else:
        # Cannot determine boundary -- treat everything as assistant tokens.
        labels = list(input_ids)

    return labels
