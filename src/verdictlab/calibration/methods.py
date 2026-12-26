"""Interpretable, auditable calibration methods (linear, isotonic, Platt, temperature scaling)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge


def _clip_prob(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    cp = _clip_prob(p)
    return np.log(cp / (1.0 - cp))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class LinearCalibrator:
    """Regularized affine calibration mapping raw judge scores toward human targets."""

    def __init__(self, alpha: float = 1.0, scale_min: float = 1.0, scale_max: float = 5.0) -> None:
        self.alpha = alpha
        self.scale_min = scale_min
        self.scale_max = scale_max
        self._model = Ridge(alpha=alpha)
        self.slope_: float = 1.0
        self.intercept_: float = 0.0

    def fit(self, raw_scores: list[float] | np.ndarray, human_scores: list[float] | np.ndarray) -> LinearCalibrator:
        x = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y = np.asarray(human_scores, dtype=float)
        self._model.fit(x, y)
        self.slope_ = float(self._model.coef_[0])
        self.intercept_ = float(self._model.intercept_)
        return self

    def transform(self, raw_scores: list[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(raw_scores, dtype=float)
        pred = self.intercept_ + self.slope_ * x
        return np.clip(pred, self.scale_min, self.scale_max)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "linear_ridge",
            "alpha": self.alpha,
            "slope": round(self.slope_, 6),
            "intercept": round(self.intercept_, 6),
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
        }


class MomentMatchingCalibrator:
    """Variance-preserving affine calibration matching the human anchor mean and std.

    Unlike OLS/Ridge regression, which attenuates slope toward the mean under measurement
    noise (worsening score compression and QWK), moment matching restores the human
    rating distribution's dispersion when raw judge rank correlation is already healthy.
    """

    def __init__(self, scale_min: float = 1.0, scale_max: float = 5.0) -> None:
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.slope_: float = 1.0
        self.intercept_: float = 0.0

    def fit(
        self, raw_scores: list[float] | np.ndarray, human_scores: list[float] | np.ndarray
    ) -> MomentMatchingCalibrator:
        x = np.asarray(raw_scores, dtype=float)
        y = np.asarray(human_scores, dtype=float)
        sx = float(np.std(x))
        sy = float(np.std(y))
        if sx < 1e-6:
            self.slope_ = 0.0
            self.intercept_ = float(np.mean(y))
        else:
            # Cap expansion gently to prevent blowing up low-reliability noisy judges
            self.slope_ = min(sy / sx, 2.2)
            self.intercept_ = float(np.mean(y) - self.slope_ * np.mean(x))
        return self

    def transform(self, raw_scores: list[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(raw_scores, dtype=float)
        return np.clip(self.intercept_ + self.slope_ * x, self.scale_min, self.scale_max)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "moment_matching",
            "slope": round(self.slope_, 6),
            "intercept": round(self.intercept_, 6),
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
        }


class IsotonicCalibrator:
    """Monotonic non-parametric calibration clipped to rubric scale bounds."""

    def __init__(self, scale_min: float = 1.0, scale_max: float = 5.0) -> None:
        self.scale_min = scale_min
        self.scale_max = scale_max
        self._model = IsotonicRegression(y_min=scale_min, y_max=scale_max, out_of_bounds="clip")
        self.x_thresholds_: list[float] = []
        self.y_thresholds_: list[float] = []

    def fit(self, raw_scores: list[float] | np.ndarray, human_scores: list[float] | np.ndarray) -> IsotonicCalibrator:
        x = np.asarray(raw_scores, dtype=float)
        y = np.asarray(human_scores, dtype=float)
        self._model.fit(x, y)
        self.x_thresholds_ = [round(float(v), 5) for v in self._model.X_thresholds_]
        self.y_thresholds_ = [round(float(v), 5) for v in self._model.y_thresholds_]
        return self

    def transform(self, raw_scores: list[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(raw_scores, dtype=float)
        return np.clip(self._model.predict(x), self.scale_min, self.scale_max)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "isotonic",
            "n_knots": len(self.x_thresholds_),
            "x_thresholds": self.x_thresholds_,
            "y_thresholds": self.y_thresholds_,
        }


class PlattBinaryCalibrator:
    """Platt-style logistic calibration over raw binary judge probability logits."""

    def __init__(self) -> None:
        self._model = LogisticRegression(C=1.0, solver="lbfgs")
        self._constant_prob: float | None = None
        self.coef_: float = 1.0
        self.intercept_: float = 0.0

    def fit(self, raw_probs: list[float] | np.ndarray, human_flags: list[bool | int] | np.ndarray) -> PlattBinaryCalibrator:
        logits = _logit(np.asarray(raw_probs, dtype=float)).reshape(-1, 1)
        y = np.asarray([1 if v else 0 for v in human_flags], dtype=int)
        if len(set(y.tolist())) < 2:
            self._constant_prob = float(y.mean()) if len(y) else 0.5
            return self
        self._model.fit(logits, y)
        self.coef_ = float(self._model.coef_[0][0])
        self.intercept_ = float(self._model.intercept_[0])
        self._constant_prob = None
        return self

    def transform(self, raw_probs: list[float] | np.ndarray) -> np.ndarray:
        p = np.asarray(raw_probs, dtype=float)
        if self._constant_prob is not None:
            return np.full_like(p, self._constant_prob, dtype=float)
        return _sigmoid(self.intercept_ + self.coef_ * _logit(p))

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "platt_logistic",
            "coef": round(self.coef_, 6),
            "intercept": round(self.intercept_, 6),
            "constant_prob": self._constant_prob,
        }


class TemperatureScaler:
    """Single-parameter temperature scaling minimizing binary cross-entropy (NLL)."""

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, raw_probs: list[float] | np.ndarray, human_flags: list[bool | int] | np.ndarray) -> TemperatureScaler:
        logits = _logit(np.asarray(raw_probs, dtype=float))
        y = np.asarray([1.0 if v else 0.0 for v in human_flags], dtype=float)

        def nll(temp: float) -> float:
            p = _clip_prob(_sigmoid(logits / max(temp, 0.05)))
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
        self.temperature_ = float(res.x) if math.isfinite(res.x) else 1.0
        return self

    def transform(self, raw_probs: list[float] | np.ndarray) -> np.ndarray:
        logits = _logit(np.asarray(raw_probs, dtype=float))
        return _sigmoid(logits / max(self.temperature_, 0.05))

    def to_dict(self) -> dict[str, Any]:
        return {"method": "temperature_scaling", "temperature": round(self.temperature_, 5)}
