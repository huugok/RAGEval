"""Deterministic bootstrap confidence intervals and paired significance tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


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
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(arr.mean())
    if n == 1:
        rounded = round(mean_val, 6)
        return {"mean": rounded, "low": rounded, "high": rounded, "n": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    means = np.sort(arr[idx].mean(axis=1))
    low_idx = max(0, min(resamples - 1, math.floor((alpha / 2) * (resamples - 1))))
    high_idx = max(0, min(resamples - 1, math.ceil((1 - alpha / 2) * (resamples - 1))))
    return {
        "mean": round(mean_val, 6),
        "low": round(float(means[low_idx]), 6),
        "high": round(float(means[high_idx]), 6),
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
    diffs = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    observed = float(diffs.mean())
    if n == 1 or bool(np.all(diffs == diffs[0])):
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
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    boot_deltas = np.sort(diffs[idx].mean(axis=1))
    low_idx = max(0, min(resamples - 1, math.floor((alpha / 2) * (resamples - 1))))
    high_idx = max(0, min(resamples - 1, math.ceil((1 - alpha / 2) * (resamples - 1))))
    ci_low = float(boot_deltas[low_idx])
    ci_high = float(boot_deltas[high_idx])
    non_pos = float(np.count_nonzero(boot_deltas <= 0.0)) / resamples
    non_neg = float(np.count_nonzero(boot_deltas >= 0.0)) / resamples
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
