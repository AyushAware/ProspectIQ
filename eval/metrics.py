"""Evaluation metrics. Pure functions over (prediction, label) pairs."""

from __future__ import annotations

import math
from collections.abc import Sequence


def page_hit(pages: Sequence[tuple[int, int]], answer_pages: Sequence[int]) -> int | None:
    """1-based rank of the first retrieved chunk (page_start, page_end) covering an answer page."""
    for rank, (start, end) in enumerate(pages, start=1):
        if any(start <= p <= end for p in answer_pages):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int = 5) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def close(a: float, b: float, tol: float = 0.01) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def extraction_scores(
    pairs: Sequence[tuple[float | None, float | None]], tol: float = 0.01
) -> dict[str, float]:
    """pairs = (predicted, true) values in INR crore; None = not disclosed.

    precision = correct / non-null predictions; recall = correct / values that exist;
    hallucination = non-null predictions / values that are truly not disclosed.
    """
    predicted = [(p, t) for p, t in pairs if p is not None]
    existing = [(p, t) for p, t in pairs if t is not None]
    absent = [(p, t) for p, t in pairs if t is None]
    correct = sum(t is not None and close(p, t, tol) for p, t in predicted)
    return {
        "extraction_precision": correct / len(predicted) if predicted else 0.0,
        "extraction_recall": correct / len(existing) if existing else 0.0,
        "hallucination_rate": sum(p is not None for p, _ in absent) / len(absent)
        if absent
        else 0.0,
    }


def agreement(predicted: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    """Overall agreement plus per-label recall."""
    out = {"agreement": sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(gold)}
    for label in sorted(set(gold)):
        idx = [i for i, g in enumerate(gold) if g == label]
        out[f"recall_{label}"] = sum(predicted[i] == label for i in idx) / len(idx)
    return out


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
