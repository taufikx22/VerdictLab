"""Core domain data models matching VerdictLab's evaluation schema."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class EvalMode(StrEnum):
    POINTWISE = "pointwise"
    PAIRWISE = "pairwise"
    BINARY = "binary"


class PairwiseChoice(StrEnum):
    A = "A"
    B = "B"
    TIE = "tie"


class BinaryFlagName(StrEnum):
    CONTAINS_UNSUPPORTED_CLAIM = "contains_unsupported_claim"
    VIOLATES_POLICY = "violates_policy"
    CITATION_REQUIRED = "citation_required"


class CandidateSystemId(StrEnum):
    BASELINE_LLM = "baseline_llm"
    PROMPT_V2 = "prompt_v2"
    RAG_GROUNDED = "rag_grounded"
    COMPACT_LOCAL = "compact_local"
    FLAGSHIP_LLM = "flagship_llm"


class FailureType(StrEnum):
    POSITION_BIAS = "position_bias"
    STYLE_BIAS = "style_bias"
    LENGTH_BIAS = "length_bias"
    PROVIDER_BIAS = "provider_bias"
    CAPABILITY_BIAS = "capability_bias"
    CALIBRATION_DRIFT = "calibration_drift"
    RUBRIC_LEAKAGE = "rubric_leakage"
    SUBJECTIVITY = "subjectivity"
    DISTRIBUTION_SHIFT = "distribution_shift"
    UNSUPPORTED_CONFIDENCE = "unsupported_confidence"


class RoutingTier(StrEnum):
    AUTO_ACCEPT = "auto_accept"
    SOFT_AUDIT = "soft_audit"
    HUMAN_REVIEW = "human_review"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    OVERRIDDEN = "overridden"
    DISMISSED = "dismissed"


class CandidateAnswer(BaseModel):
    """A candidate response emitted by an evaluated system."""

    candidate_id: str
    system_id: CandidateSystemId
    text: str
    word_count: int = Field(ge=0)
    style_profile: str = "standard"
    quality_tier: str = "medium"  # weak | medium | strong
    has_markdown_polish: bool = False
    has_rubric_buzzwords: bool = False
    # Latent metadata used ONLY by synthetic simulator & controlled bias probes;
    # live judges NEVER see this dictionary.
    latent_properties: dict[str, Any] = Field(default_factory=dict, repr=False)


class EvalItem(BaseModel):
    """Versioned evaluation example in the VerdictLab dataset registry."""

    id: str
    version: int = 1
    category: str
    split: str = "unspecified"  # calibration | evaluation | ood | bias_probe
    is_ood: bool = False
    question: str
    reference_context: list[str]
    expected_constraints: list[str] = Field(default_factory=list)
    reference_answer: str
    candidate_a: CandidateAnswer
    candidate_b: CandidateAnswer
    rubric_version: str = "support_v2"
    data_origin: str = "synthetic_controlled_benchmark"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class HumanLabel(BaseModel):
    """Independent annotation from a human rater (or tagged synthetic rater)."""

    item_id: str
    annotator_id: str
    target: str = "A"  # "A" or "B" for pointwise/binary; "pair" for pairwise
    scores: dict[str, int] = Field(default_factory=dict)
    binary_flags: dict[str, bool] = Field(default_factory=dict)
    preference: PairwiseChoice | None = None
    rationale: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    is_human_verified: bool = False
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("scores")
    @classmethod
    def check_score_bounds(cls, v: dict[str, int]) -> dict[str, int]:
        for dim, score in v.items():
            if not 1 <= score <= 5:
                raise ValueError(f"Score for {dim} must be in [1, 5], got {score}")
        return v


class StructuredJustification(BaseModel):
    """Audit-safe structured reasoning fields (explicitly excludes hidden chain-of-thought)."""

    summary: str
    evidence_citations: list[str] = Field(default_factory=list)
    detected_issues: list[str] = Field(default_factory=list)
    criterion_notes: dict[str, str] = Field(default_factory=dict)


class JudgeConfig(BaseModel):
    """Versioned configuration uniquely defining a judge evaluator."""

    judge_id: str
    provider: str  # simulated | openai | anthropic | openai_compatible
    model_name: str
    prompt_version: str = "prompt_v1"
    rubric_version: str = "support_v2"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42
    max_tokens: int = 512
    is_live_llm: bool = False
    # Behavior parameters used only by the simulated judge adapter
    profile_params: dict[str, Any] = Field(default_factory=dict)


class JudgeResult(BaseModel):
    """Output emitted by a judge adapter for one evaluation mode and item.

    Always preserves raw scores alongside optional calibrated scores.
    """

    item_id: str
    judge_id: str
    judge_model: str
    provider: str
    is_live_llm: bool = False
    prompt_version: str
    rubric_version: str
    eval_mode: EvalMode
    order_tag: str = "AB"  # "AB" or "BA" for pairwise position-bias testing
    target: str = "A"  # "A" or "B" for pointwise/binary; "pair" for pairwise
    # Raw outputs (never overwritten by calibration)
    raw_scores: dict[str, float] = Field(default_factory=dict)
    raw_composite: float | None = None
    raw_preference: PairwiseChoice | None = None
    raw_binary_probs: dict[str, float] = Field(default_factory=dict)
    raw_binary_flags: dict[str, bool] = Field(default_factory=dict)
    # Calibrated outputs (populated strictly by CalibrationPipeline)
    calibrated_scores: dict[str, float] = Field(default_factory=dict)
    calibrated_composite: float | None = None
    calibrated_binary_probs: dict[str, float] = Field(default_factory=dict)
    calibrated_binary_flags: dict[str, bool] = Field(default_factory=dict)
    calibration_version: str | None = None
    # Audit metadata
    justification: StructuredJustification
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class RoutingDecision(BaseModel):
    """Uncertainty-aware routing decision for a single item."""

    item_id: str
    tier: RoutingTier
    confidence: float = Field(ge=0.0, le=1.0)
    disagreement_std: float = Field(default=0.0, ge=0.0)
    score_margin: float | None = None
    reasons: list[str] = Field(default_factory=list)
    final_score: float | None = None
    final_preference: PairwiseChoice | None = None
    judge_count: int = 1


class ReviewItem(BaseModel):
    """Item escalated to the human review queue."""

    review_id: str
    run_id: str
    item_id: str
    category: str
    priority: str  # critical | high | medium
    status: ReviewStatus = ReviewStatus.PENDING
    reasons: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    disagreement_std: float = Field(default=0.0, ge=0.0)
    judge_raw_scores: dict[str, float] = Field(default_factory=dict)
    judge_calibrated_scores: dict[str, float] = Field(default_factory=dict)
    adjudicated_scores: dict[str, int] | None = None
    adjudicated_preference: PairwiseChoice | None = None
    reviewer_id: str | None = None
    reviewer_notes: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None


class FailureRecord(BaseModel):
    """First-class evaluator failure record persisted and reported."""

    failure_id: str
    failure_type: FailureType
    severity: str  # low | medium | high | critical
    judge_id: str
    item_id: str | None = None
    category: str | None = None
    summary: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class EvaluationRun(BaseModel):
    """Immutable metadata header guaranteeing run reproducibility."""

    id: str
    system_version: str = "verdictlab-0.1.0"
    judge_configs: list[JudgeConfig]
    rubric_version: str
    rubric_hash: str
    dataset_version: str
    dataset_hash: str
    calibration_version: str | None = None
    calibration_set_hash: str | None = None
    evaluation_set_hash: str | None = None
    data_origin: str = "synthetic_controlled_benchmark"
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    summary: dict[str, Any] = Field(default_factory=dict)


class DecisionRecord(BaseModel):
    """Structured ADR log entry per project design discipline (§29)."""

    decision: str
    alternatives_considered: list[str]
    choice: str
    evidence: str
    known_trade_off: str
