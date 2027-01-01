"""Deterministic bootstrap confidence intervals and paired significance tests (stdlib-only)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

MIN_SIGNIFICANCE_N = 6
RECOMMENDED_MIN_N = 20


def _sample_size_warning(n: int) -> str:
    if n <= 0:
        return "no paired observations available"
    if n < MIN_SIGNIFICANCE_N:
        return (
            f"sample size n={n} is too small for reliable statistical significance "
            f"(minimum n={MIN_SIGNIFICANCE_N} required)"
        )
    if n < RECOMMENDED_MIN_N:
        return (
            f"small sample size n={n} has low statistical power "
            f"(recommended n>={RECOMMENDED_MIN_N})"
        )
    return ""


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
    data = [float(v) for v in values]
    mean_val = sum(data) / n
    if n == 1:
        rounded = round(mean_val, 6)
        return {"mean": rounded, "low": rounded, "high": rounded, "n": 1.0}

    rng = random.Random(seed)
    means = sorted(sum(rng.choices(data, k=n)) / n for _ in range(resamples))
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
    """Two-sided paired bootstrap test for ``candidate - baseline``.

    For zero-variance paired differences, falls back to the exact two-sided
    sign-test p-value ``2 * 0.5**n`` and requires ``n >= 6`` before declaring
    significance.
    """
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have the same length")
    n = len(baseline)
    warning = _sample_size_warning(n)
    if n == 0:
        return {
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant": False,
            "n": 0,
            "underpowered": True,
            "warning": warning,
        }

    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate, strict=True)]
    observed = sum(diffs) / n
    underpowered = n < RECOMMENDED_MIN_N
    first = diffs[0]
    if n == 1 or all(abs(d - first) <= 1e-12 for d in diffs):
        rounded = round(observed, 6)
        if abs(observed) <= 1e-12:
            p_value = 1.0
            significant = False
        else:
            exact_p = min(1.0, 2.0 * (0.5**n))
            p_value = round(exact_p, 6)
            significant = bool(n >= MIN_SIGNIFICANCE_N and exact_p < alpha)
        return {
            "delta": rounded,
            "ci_low": rounded,
            "ci_high": rounded,
            "p_value": p_value,
            "significant": significant,
            "n": n,
            "underpowered": underpowered,
            "warning": warning,
        }

    rng = random.Random(seed)
    boot_deltas = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    low_idx = max(0, min(resamples - 1, math.floor((alpha / 2) * (resamples - 1))))
    high_idx = max(0, min(resamples - 1, math.ceil((1 - alpha / 2) * (resamples - 1))))
    ci_low = boot_deltas[low_idx]
    ci_high = boot_deltas[high_idx]
    non_pos = sum(1 for value in boot_deltas if value <= 0.0) / resamples
    non_neg = sum(1 for value in boot_deltas if value >= 0.0) / resamples
    p_value = min(1.0, 2.0 * min(non_pos, non_neg))
    significant = bool(
        n >= MIN_SIGNIFICANCE_N and (ci_low > 0.0 or ci_high < 0.0) and p_value < alpha
    )
    return {
        "delta": round(observed, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value": round(p_value, 6),
        "significant": significant,
        "n": n,
        "underpowered": underpowered,
        "warning": warning,
    }
