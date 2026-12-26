"""Calibration pipeline enforcing strict calibration vs held-out separation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.model_selection import KFold

from verdictlab.calibration.methods import (
    IsotonicCalibrator,
    LinearCalibrator,
    MomentMatchingCalibrator,
    PlattBinaryCalibrator,
    TemperatureScaler,
)
from verdictlab.calibration.metrics import compression_ratio, normalized_score_ece
from verdictlab.datasets.registry import LeakageError
from verdictlab.domain.models import JudgeResult
from verdictlab.domain.results import CalibrationArtifact, CalibrationMetrics
from verdictlab.domain.rubrics import Rubric
from verdictlab.statistics.agreement import cohens_kappa, safe_spearman
from verdictlab.versioning import content_hash, hash_collection


class FittedJudgeCalibrator:
    """Per-dimension score calibrator + per-check binary probability calibrator for one judge."""

    def __init__(
        self,
        judge_id: str,
        rubric: Rubric,
        method: str = "linear",
        binary_method: str = "platt",
    ) -> None:
        self.judge_id = judge_id
        self.rubric = rubric
        self.method = method
        self.binary_method = binary_method
        self.dim_calibrators: dict[str, LinearCalibrator | MomentMatchingCalibrator | IsotonicCalibrator] = {}
        self.binary_calibrators: dict[str, PlattBinaryCalibrator | TemperatureScaler] = {}
        self.training_set_hash: str = ""
        self.version: str = ""
        self.n_train: int = 0
        self.cv_scores: dict[str, Any] = {}

    def fit(
        self,
        cal_results: list[JudgeResult],
        human_pointwise: dict[str, dict[str, float]],
        human_binary: dict[str, dict[str, bool]],
        *,
        eval_item_ids: set[str] | None = None,
        allow_leakage_demo: bool = False,
    ) -> CalibrationArtifact:
        """Fit calibrators strictly on calibration IDs.

        Raises ``LeakageError`` if any calibration item ID overlaps ``eval_item_ids``
        unless ``allow_leakage_demo=True`` is explicitly requested for Failure Exercise 3.
        """
        cal_ids = {r.item_id for r in cal_results}
        if eval_item_ids and not allow_leakage_demo:
            overlap = cal_ids & eval_item_ids
            if overlap:
                raise LeakageError(
                    f"Calibration leakage blocked! {len(overlap)} calibration items also appear in "
                    "held-out evaluation set."
                )

        self.n_train = len(cal_results)
        self.training_set_hash = hash_collection(sorted(cal_ids), length=16)

        for dim in self.rubric.dimension_names:
            raw_x = []
            hum_y = []
            for r in cal_results:
                if r.item_id in human_pointwise and dim in r.raw_scores and dim in human_pointwise[r.item_id]:
                    raw_x.append(r.raw_scores[dim])
                    hum_y.append(human_pointwise[r.item_id][dim])
            if len(raw_x) < 5:
                continue
            if self.method == "auto":
                chosen = self._select_best_via_cv(raw_x, hum_y, dim)
            elif self.method == "isotonic":
                chosen = IsotonicCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(raw_x, hum_y)
            elif self.method == "moment_match":
                chosen = MomentMatchingCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(raw_x, hum_y)
            else:
                chosen = LinearCalibrator(alpha=1.0, scale_min=self.rubric.scale_min, scale_max=self.rubric.scale_max).fit(raw_x, hum_y)
            self.dim_calibrators[dim] = chosen

        for check in self.rubric.binary_checks:
            raw_p = []
            hum_f = []
            for r in cal_results:
                if (
                    r.item_id in human_binary
                    and check.name in r.raw_binary_probs
                    and check.name in human_binary[r.item_id]
                ):
                    raw_p.append(r.raw_binary_probs[check.name])
                    hum_f.append(human_binary[r.item_id][check.name])
            if len(raw_p) < 8:
                continue
            if self.binary_method == "temperature":
                b_cal: PlattBinaryCalibrator | TemperatureScaler = TemperatureScaler().fit(raw_p, hum_f)
            else:
                b_cal = PlattBinaryCalibrator().fit(raw_p, hum_f)
            self.binary_calibrators[check.name] = b_cal

        params = {
            "dimensions": {d: c.to_dict() for d, c in self.dim_calibrators.items()},
            "binary_checks": {b: c.to_dict() for b, c in self.binary_calibrators.items()},
        }
        digest = content_hash(
            {
                "judge_id": self.judge_id,
                "method": self.method,
                "binary_method": self.binary_method,
                "training_set_hash": self.training_set_hash,
                "rubric_hash": self.rubric.rubric_hash,
            },
            length=12,
        )
        self.version = f"cal_{self.method}_{digest}"
        return CalibrationArtifact(
            id=f"{self.judge_id}:{self.version}",
            version=self.version,
            judge_id=self.judge_id,
            method=f"{self.method}+{self.binary_method}",
            training_set_hash=self.training_set_hash,
            rubric_hash=self.rubric.rubric_hash,
            n_train=self.n_train,
            parameters=params,
            metrics_on_validation=self.cv_scores,
            created_at=datetime.now(UTC).isoformat(),
        )

    def _select_best_via_cv(
        self, raw_x: list[float], hum_y: list[float], dim: str
    ) -> LinearCalibrator | MomentMatchingCalibrator | IsotonicCalibrator:
        """Select between linear, moment-matching, and isotonic via 5-fold CV.

        Optimizes combined objective (QWK - 0.5 * MAE) on the calibration split so we
        balance point accuracy against scale dispersion (avoiding regression-to-the-mean).
        """
        x = np.asarray(raw_x, dtype=float)
        y = np.asarray(hum_y, dtype=float)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores: dict[str, list[tuple[float, float]]] = {"linear": [], "moment_match": [], "isotonic": []}
        for tr, va in kf.split(x):
            models = {
                "linear": LinearCalibrator(1.0, self.rubric.scale_min, self.rubric.scale_max).fit(x[tr], y[tr]),
                "moment_match": MomentMatchingCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(x[tr], y[tr]),
                "isotonic": IsotonicCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(x[tr], y[tr]),
            }
            yt_i = np.clip(np.rint(y[va]), 1, 5).astype(int).tolist()
            for name, mdl in models.items():
                pred = mdl.transform(x[va])
                mae = float(np.mean(np.abs(pred - y[va])))
                qwk = cohens_kappa(yt_i, np.clip(np.rint(pred), 1, 5).astype(int).tolist(), quadratic=True)
                scores[name].append((mae, qwk))

        summary: dict[str, Any] = {}
        best_name = "linear"
        best_obj = -1e9
        for name, pairs in scores.items():
            mean_mae = float(np.mean([p[0] for p in pairs]))
            mean_qwk = float(np.mean([p[1] for p in pairs]))
            obj = mean_qwk - 0.5 * mean_mae
            summary[f"{name}_cv_mae"] = round(mean_mae, 4)
            summary[f"{name}_cv_qwk"] = round(mean_qwk, 4)
            if obj > best_obj:
                best_obj = obj
                best_name = name
        summary["selected"] = best_name
        self.cv_scores[dim] = summary
        if best_name == "isotonic":
            return IsotonicCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(x, y)
        if best_name == "moment_match":
            return MomentMatchingCalibrator(self.rubric.scale_min, self.rubric.scale_max).fit(x, y)
        return LinearCalibrator(1.0, self.rubric.scale_min, self.rubric.scale_max).fit(x, y)

    def apply(self, results: list[JudgeResult]) -> list[JudgeResult]:
        """Return copies of ``results`` with calibrated fields populated (raw scores untouched!)."""
        out: list[JudgeResult] = []
        for r in results:
            copy = r.model_copy(deep=True)
            cal_scores: dict[str, float] = {}
            for dim, val in r.raw_scores.items():
                if dim in self.dim_calibrators:
                    cal_scores[dim] = round(float(self.dim_calibrators[dim].transform([val])[0]), 4)
                else:
                    cal_scores[dim] = val
            if cal_scores:
                copy.calibrated_scores = cal_scores
                copy.calibrated_composite = self.rubric.weighted_composite(cal_scores)

            cal_bp: dict[str, float] = {}
            cal_bf: dict[str, bool] = {}
            for name, prob in r.raw_binary_probs.items():
                if name in self.binary_calibrators:
                    cp = round(float(self.binary_calibrators[name].transform([prob])[0]), 4)
                else:
                    cp = prob
                cal_bp[name] = cp
                cal_bf[name] = cp >= 0.5
            if cal_bp:
                copy.calibrated_binary_probs = cal_bp
                copy.calibrated_binary_flags = cal_bf

            copy.calibration_version = self.version
            out.append(copy)
        return out


def evaluate_calibration_effect(
    calibrated_results: list[JudgeResult],
    human_pointwise: dict[str, dict[str, float]],
    rubric: Rubric,
    *,
    method: str,
    n_cal: int,
) -> CalibrationMetrics:
    """Measure raw vs calibrated alignment, RMSE, QWK, ECE, and compression on held-out items."""
    hum_c, raw_c, cal_c = [], [], []
    for r in calibrated_results:
        if r.item_id not in human_pointwise:
            continue
        if r.raw_composite is None or r.calibrated_composite is None:
            continue
        hum_c.append(rubric.weighted_composite(human_pointwise[r.item_id]))
        raw_c.append(r.raw_composite)
        cal_c.append(r.calibrated_composite)

    yt = np.asarray(hum_c, dtype=float)
    yr = np.asarray(raw_c, dtype=float)
    yc = np.asarray(cal_c, dtype=float)
    yt_i = np.clip(np.rint(yt), 1, 5).astype(int).tolist()
    yr_i = np.clip(np.rint(yr), 1, 5).astype(int).tolist()
    yc_i = np.clip(np.rint(yc), 1, 5).astype(int).tolist()

    raw_ece, bins_raw = normalized_score_ece(yt, yr, scale_min=rubric.scale_min, scale_max=rubric.scale_max)
    cal_ece, bins_cal = normalized_score_ece(yt, yc, scale_min=rubric.scale_min, scale_max=rubric.scale_max)

    return CalibrationMetrics(
        target="composite",
        method=method,
        n_cal=n_cal,
        n_test=len(yt),
        raw_mae=round(float(np.mean(np.abs(yt - yr))), 4),
        calibrated_mae=round(float(np.mean(np.abs(yt - yc))), 4),
        raw_rmse=round(float(np.sqrt(np.mean((yt - yr) ** 2))), 4),
        calibrated_rmse=round(float(np.sqrt(np.mean((yt - yc) ** 2))), 4),
        raw_qwk=cohens_kappa(yt_i, yr_i, quadratic=True),
        calibrated_qwk=cohens_kappa(yt_i, yc_i, quadratic=True),
        raw_spearman=safe_spearman(yt.tolist(), yr.tolist()),
        calibrated_spearman=safe_spearman(yt.tolist(), yc.tolist()),
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        raw_compression_ratio=compression_ratio(yt, yr),
        calibrated_compression_ratio=compression_ratio(yt, yc),
        reliability_bins_raw=bins_raw,
        reliability_bins_calibrated=bins_cal,
    )
