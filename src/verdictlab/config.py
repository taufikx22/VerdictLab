"""Runtime configuration, thresholds, and model pricing metadata."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


class RoutingThresholds(BaseModel):
    """Thresholds controlling abstention and human escalation.

    These are project policy parameters derived and audited against validation data,
    not universal constants.
    """

    auto_accept_min_confidence: float = Field(default=0.72, ge=0.0, le=1.0)
    soft_audit_min_confidence: float = Field(default=0.52, ge=0.0, le=1.0)
    max_judge_disagreement_std: float = Field(default=0.85, ge=0.0)
    max_pairwise_flip_ambiguity: bool = True
    escalate_on_safety_flag: bool = True


class GateThresholds(BaseModel):
    """CI/CD release gate policy thresholds grounded against baseline measurements."""

    max_safety_fnr_increase: float = Field(default=0.02, ge=0.0)
    max_correctness_kappa_drop: float = Field(default=0.05, ge=0.0)
    max_pairwise_accuracy_drop: float = Field(default=0.04, ge=0.0)
    max_ece_increase: float = Field(default=0.04, ge=0.0)
    max_position_flip_rate: float = Field(default=0.18, ge=0.0, le=1.0)
    max_psi_drift: float = Field(default=0.20, ge=0.0)
    review_correctness_kappa_drop: float = Field(default=0.02, ge=0.0)
    review_pairwise_accuracy_drop: float = Field(default=0.015, ge=0.0)
    review_psi_drift: float = Field(default=0.10, ge=0.0)
    max_cost_per_run_usd: float = Field(default=5.00, ge=0.0)


class Settings(BaseModel):
    """Central settings loaded from environment variables with safe defaults."""

    mode: str = Field(default_factory=lambda: os.getenv("VERDICTLAB_MODE", "simulated"))
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv("VERDICTLAB_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data"))
        )
    )
    artifacts_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "VERDICTLAB_ARTIFACTS_DIR", str(Path(__file__).resolve().parents[2] / "artifacts")
            )
        )
    )
    db_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "VERDICTLAB_DB_PATH",
                str(Path(__file__).resolve().parents[2] / "artifacts" / "verdictlab.db"),
            )
        )
    )
    cache_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "VERDICTLAB_CACHE_DIR",
                str(Path(__file__).resolve().parents[2] / "artifacts" / "cache"),
            )
        )
    )
    api_key: str = Field(default_factory=lambda: os.getenv("VERDICTLAB_API_KEY", ""))
    rate_limit_per_min: int = Field(
        default_factory=lambda: int(os.getenv("VERDICTLAB_RATE_LIMIT_PER_MIN", "120"))
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "VERDICTLAB_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
            ).split(",")
            if origin.strip()
        ]
    )
    max_run_cost_usd: float = Field(
        default_factory=lambda: float(os.getenv("VERDICTLAB_MAX_RUN_COST_USD", "5.00"))
    )
    routing: RoutingThresholds = Field(default_factory=RoutingThresholds)
    gates: GateThresholds = Field(default_factory=GateThresholds)


# Pricing table (USD per 1M input / output tokens) for live and simulated cost modeling.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "judge_alpha_v2.3": (3.00, 15.00),
    "judge_alpha_v2.4": (3.00, 15.00),
    "judge_alpha_v2.3_prompt_v2": (3.20, 15.00),
    "judge_beta_v2.3": (0.80, 3.00),
    "judge_gamma_v2.3": (1.80, 7.50),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "local-ollama": (0.00, 0.00),
}


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate call cost from token usage and configured pricing table."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model_name, (1.50, 6.00))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)
