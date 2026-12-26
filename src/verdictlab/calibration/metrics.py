"""Calibration error metrics for continuous scores and binary probabilities."""

from __future__ import annotations

import numpy as np


def normalized_score_ece(
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    *,
    scale_min: float = 1.0,
    scale_max: float = 5.0,
    n_bins: int = 8,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error on ordinal scores normalized to [0, 1]."""
    span = scale_max - scale_min
    yt = np.clip((np.asarray(y_true, dtype=float) - scale_min) / span, 0.0, 1.0)
    yp = np.clip((np.asarray(y_pred, dtype=float) - scale_min) / span, 0.0, 1.0)
    if len(yt) == 0:
        return 0.0, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi) if i == n_bins - 1 else (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(yp[mask].mean())
        mt = float(yt[mask].mean())
        ece += (cnt / n) * abs(mt - mp)
        bins.append(
            {
                "bin_low": round(float(scale_min + lo * span), 2),
                "bin_high": round(float(scale_min + hi * span), 2),
                "count": float(cnt),
                "mean_pred": round(float(scale_min + mp * span), 4),
                "mean_true": round(float(scale_min + mt * span), 4),
            }
        )
    return round(float(ece), 4), bins


def compression_ratio(
    y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray
) -> float:
    """Ratio std(judge) / std(human); values substantially below 1.0 indicate score compression."""
    st = float(np.std(np.asarray(y_true, dtype=float)))
    sp = float(np.std(np.asarray(y_pred, dtype=float)))
    if st < 1e-8:
        return 1.0
    return round(sp / st, 4)
