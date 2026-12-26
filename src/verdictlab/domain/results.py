"""Structured evaluation, bias, calibration, ensemble, drift, and CI gate results."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class GateStatus(StrEnum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class IntervalEstimate(BaseModel):
    """Point estimate paired with non-parametric bootstrap confidence interval."""

    metric: str
    value: float
    ci_low: float
    ci_high: float
    n: int
    confidence_level: float = 0.95
    n_bootstrap: int = 1000


class AgreementMetrics(BaseModel):
    """Inter-rater or judge-human agreement statistics chosen by data type."""

    n_items: int
    cohens_kappa: float | None = None
    quadratic_weighted_kappa: float | None = None
    fleiss_kappa: float | None = None
    krippendorff_alpha_ordinal: float | None = None
    krippendorff_alpha_nominal: float | None = None
    spearman_rho: float | None = None
    pearson_r: float | None = None
    exact_match: float | None = None
    mae: float | None = None
    rmse: float | None = None


class BinaryPolicyMetrics(BaseModel):
    """Classification, calibration, and safety error metrics for binary checks."""

    check_name: str
    n: int
    prevalence: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    brier_score: float
    ece: float
    threshold: float = 0.5


class PointwiseEvaluationSummary(BaseModel):
    """Aggregate pointwise evaluation metrics for a judge on a dataset slice."""

    judge_id: str
    split: str
    is_calibrated: bool
    n_items: int
    overall_composite_mae: IntervalEstimate
    overall_composite_spearman: IntervalEstimate
    overall_composite_qwk: IntervalEstimate
    by_dimension: dict[str, AgreementMetrics]
    binary_checks: dict[str, BinaryPolicyMetrics]
    human_score_std: float
    judge_score_std: float
    score_compression_ratio: float  # judge_std / human_std (< 1 indicates compression)
    score_mean_bias: float  # mean(judge - human)
    ece_normalized: float


class PairwiseEvaluationSummary(BaseModel):
    """Aggregate pairwise agreement metrics against human consensus."""

    judge_id: str
    split: str
    n_items: int
    accuracy: IntervalEstimate
    cohens_kappa: IntervalEstimate
    tie_rate_human: float
    tie_rate_judge: float
    position_flip_rate: float | None = None


class BiasExperimentResult(BaseModel):
    """Single controlled bias probe outcome."""

    experiment: str
    judge_id: str
    n_pairs: int
    metric_name: str
    value: float
    ci_low: float
    ci_high: float
    p_value: float | None = None
    detected: bool
    details: dict[str, Any] = Field(default_factory=dict)


class BiasDiagnosticSummary(BaseModel):
    """Full bias diagnostic suite across all controlled axes for one judge."""

    judge_id: str
    position_bias: BiasExperimentResult
    verbosity_bias: BiasExperimentResult
    style_bias: BiasExperimentResult
    provider_bias: BiasExperimentResult
    rubric_leakage: BiasExperimentResult
    score_compression: BiasExperimentResult
    capability_bias: BiasExperimentResult


class CalibrationMetrics(BaseModel):
    """Before/after calibration diagnostics measured strictly on held-out items."""

    target: str
    method: str
    n_cal: int
    n_test: int
    raw_mae: float
    calibrated_mae: float
    raw_rmse: float
    calibrated_rmse: float
    raw_qwk: float
    calibrated_qwk: float
    raw_spearman: float
    calibrated_spearman: float
    raw_ece: float
    calibrated_ece: float
    raw_compression_ratio: float
    calibrated_compression_ratio: float
    reliability_bins_raw: list[dict[str, float]] = Field(default_factory=list)
    reliability_bins_calibrated: list[dict[str, float]] = Field(default_factory=list)


class CalibrationArtifact(BaseModel):
    """Persisted metadata header for a fitted calibrator."""

    id: str
    version: str
    judge_id: str
    method: str
    training_set_hash: str
    rubric_hash: str
    n_train: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    metrics_on_validation: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class EnsembleSummary(BaseModel):
    """Comparison of single judges, naive majority, calibrated ensemble, and cascade."""

    strategy: str
    n_items: int
    judges_used: list[str]
    weights: dict[str, float]
    composite_mae: IntervalEstimate
    composite_spearman: IntervalEstimate
    composite_qwk: IntervalEstimate
    pairwise_accuracy: IntervalEstimate
    mean_cost_per_item_usd: float
    total_cost_usd: float
    mean_latency_ms: float
    abstention_rate: float
    auto_accept_accuracy: float | None = None
    auto_accept_mae: float | None = None


class DriftReport(BaseModel):
    """Statistical drift and regression comparison between baseline and candidate judge."""

    baseline_judge_id: str
    candidate_judge_id: str
    n_items: int
    ks_statistic: float
    ks_p_value: float
    wasserstein_distance: float
    psi: float
    mean_score_delta: float
    kappa_delta: float
    kappa_delta_p_value: float
    pairwise_accuracy_delta: float
    pairwise_delta_p_value: float
    ece_delta: float
    safety_fnr_delta: float
    drift_detected: bool
    summary: str


class GateCheckResult(BaseModel):
    """Individual CI release gate assertion."""

    name: str
    status: GateStatus
    measured: float
    threshold: str
    message: str


class GateDecision(BaseModel):
    """Final CI/CD release decision (PASS / REVIEW / BLOCK)."""

    status: GateStatus
    baseline_id: str
    candidate_id: str
    checks: list[GateCheckResult]
    cost_usd: float
    summary: str
