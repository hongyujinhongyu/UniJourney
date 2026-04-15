"""Text accuracy metrics for understanding evaluation.

Provides exact match and keyword match accuracy for comparing predicted
text answers against ground-truth references.
"""

from __future__ import annotations

import re
from typing import List, Optional


def exact_match_accuracy(
    predictions: List[str],
    references: List[str],
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
) -> float:
    """Compute exact match accuracy.

    The fraction of predictions that exactly match the corresponding reference.

    Args:
        predictions: List of predicted answer strings.
        references: List of ground-truth answer strings (same length).
        case_sensitive: Whether comparison is case-sensitive (default False).
        strip_whitespace: Whether to strip whitespace before comparison
            (default True).

    Returns:
        Accuracy as a float in ``[0, 1]``.
    """
    assert len(predictions) == len(references), (
        f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
    )

    if not predictions:
        return 0.0

    n_correct = 0
    for pred, ref in zip(predictions, references):
        p = pred
        r = ref
        if strip_whitespace:
            p = p.strip()
            r = r.strip()
        if not case_sensitive:
            p = p.lower()
            r = r.lower()
        if p == r:
            n_correct += 1

    return n_correct / len(predictions)


def keyword_match_accuracy(
    predictions: List[str],
    references: List[str],
    keywords: Optional[List[str]] = None,
) -> float:
    """Compute keyword match accuracy.

    Checks whether any keyword from the reference appears in the prediction.
    If no explicit keywords are provided, the reference string is split into
    words and each word is used as a keyword.

    Args:
        predictions: List of predicted answer strings.
        references: List of ground-truth answer strings (same length).
        keywords: Optional explicit list of keywords to look for.  If
            provided, all keywords must appear in the prediction for it
            to count as a match.  If ``None``, any word from the reference
            appearing in the prediction counts.

    Returns:
        Accuracy as a float in ``[0, 1]``.
    """
    assert len(predictions) == len(references), (
        f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
    )

    if not predictions:
        return 0.0

    n_correct = 0
    for pred, ref in zip(predictions, references):
        pred_lower = pred.lower().strip()

        if keywords is not None:
            # All keywords must appear in the prediction
            if all(kw.lower() in pred_lower for kw in keywords):
                n_correct += 1
        else:
            # Any word from the reference must appear in the prediction
            ref_words = _tokenize(ref.lower())
            if any(word in pred_lower for word in ref_words if len(word) > 2):
                n_correct += 1

    return n_correct / len(predictions)


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenisation."""
    return re.findall(r"\b\w+\b", text)
