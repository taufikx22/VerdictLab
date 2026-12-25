"""Seeded non-parametric bootstrap confidence intervals and paired significance tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from verdictlab.domain.results import IntervalEstimate


def bootstrap_ci(
    metric_name: str,
    values: list[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> IntervalEstimate:
    """Compute bootstrap CI for a univariate statistic."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return IntervalEstimate(
            metric=metric_name, value=0.0, ci_low=0.0, ci_high=0.0, n=0,
            confidence_level=confidence_level, n_bootstrap=n_bootstrap,
        )
    point = float(statistic(arr))
    if n < 2:
        return IntervalEstimate(
            metric=metric_name, value=round(point, 4), ci_low=round(point, 4), ci_high=round(point, 4),
            n=n, confidence_level=confidence_level, n_bootstrap=n_bootstrap,
        )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = np.array([float(statistic(arr[row])) for row in idx], dtype=float)
    alpha = (1.0 - confidence_level) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return IntervalEstimate(
        metric=metric_name,
        value=round(point, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=n,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
    )


def bootstrap_paired_ci(
    metric_name: str,
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> IntervalEstimate:
    """Compute bootstrap CI for a bivariate statistic over paired (y_true, y_pred)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n == 0:
        return IntervalEstimate(
            metric=metric_name, value=0.0, ci_low=0.0, ci_high=0.0, n=0,
            confidence_level=confidence_level, n_bootstrap=n_bootstrap,
        )
    point = float(statistic(yt, yp))
    if n < 3:
        return IntervalEstimate(
            metric=metric_name, value=round(point, 4), ci_low=round(point, 4), ci_high=round(point, 4),
            n=n, confidence_level=confidence_level, n_bootstrap=n_bootstrap,
        )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = np.array([float(statistic(yt[row], yp[row])) for row in idx], dtype=float)
    alpha = (1.0 - confidence_level) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return IntervalEstimate(
        metric=metric_name,
        value=round(point, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=n,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
    )


def paired_bootstrap_test(
    y_true: list[float] | np.ndarray,
    pred_a: list[float] | np.ndarray,
    pred_b: list[float] | np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired bootstrap hypothesis test for ``metric(pred_b) - metric(pred_a)``.

    Returns ``(delta, ci_low, ci_high, two_sided_p_value)``.
    """
    yt = np.asarray(y_true, dtype=float)
    pa = np.asarray(pred_a, dtype=float)
    pb = np.asarray(pred_b, dtype=float)
    n = len(yt)
    delta = float(statistic(yt, pb) - statistic(yt, pa))
    if n < 3:
        return round(delta, 4), round(delta, 4), round(delta, 4), 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    diffs = np.array(
        [float(statistic(yt[row], pb[row]) - statistic(yt[row], pa[row])) for row in idx],
        dtype=float,
    )
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided sign-bootstrap p-value centered at null delta=0
    centered = diffs - delta
    p_val = float(np.mean(np.abs(centered) >= abs(delta)))
    p_val = max(p_val, 1.0 / (n_bootstrap + 1.0))
    return round(delta, 4), round(float(lo), 4), round(float(hi), 4), round(p_val, 4)
