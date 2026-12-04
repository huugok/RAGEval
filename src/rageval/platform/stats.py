"""Deterministic bootstrap confidence intervals and paired significance tests."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = 7,
    resamples: int = 1000,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute a deterministic percentile bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0.0}
    mean_val = sum(values) / n
    if n == 1:
        rounded = round(mean_val, 6)
        return {"mean": rounded, "low": rounded, "high": rounded, "n": 1.0}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    low_idx = max(0, min(resamples - 1, math.floor((alpha / 2) * (resamples - 1))))
    high_idx = max(0, min(resamples - 1, math.ceil((1 - alpha / 2) * (resamples - 1))))
    return {
        "mean": round(mean_val, 6),
        "low": round(means[low_idx], 6),
        "high": round(means[high_idx], 6),
        "n": float(n),
    }


def paired_bootstrap_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int = 7,
    resamples: int = 1000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two-sided paired bootstrap test for candidate - baseline."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have the same length")
    n = len(baseline)
    if n == 0:
        return {
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant": False,
            "n": 0,
        }
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    observed = sum(diffs) / n
    if n == 1 or all(d == diffs[0] for d in diffs):
        rounded = round(observed, 6)
        significant = False if observed == 0.0 else (n > 1)
        return {
            "delta": rounded,
            "ci_low": rounded,
            "ci_high": rounded,
            "p_value": 0.0 if significant else 1.0,
            "significant": significant,
            "n": n,
        }
    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_deltas.append(sample_sum / n)
    boot_deltas.sort()
    low_idx = max(0, min(resamples - 1, math.floor((alpha / 2) * (resamples - 1))))
    high_idx = max(0, min(resamples - 1, math.ceil((1 - alpha / 2) * (resamples - 1))))
    ci_low = boot_deltas[low_idx]
    ci_high = boot_deltas[high_idx]
    non_pos = sum(1 for d in boot_deltas if d <= 0.0) / resamples
    non_neg = sum(1 for d in boot_deltas if d >= 0.0) / resamples
    p_value = min(1.0, 2.0 * min(non_pos, non_neg))
    significant = bool((ci_low > 0.0 or ci_high < 0.0) and p_value < alpha)
    return {
        "delta": round(observed, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value": round(p_value, 6),
        "significant": significant,
        "n": n,
    }
