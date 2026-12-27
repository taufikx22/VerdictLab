"""First-class evaluator failure taxonomy builders."""

from __future__ import annotations

from verdictlab.domain.models import FailureRecord, FailureType
from verdictlab.domain.results import BiasDiagnosticSummary, DriftReport


def build_failure_records_from_bias(diag: BiasDiagnosticSummary) -> list[FailureRecord]:
    """Convert detected bias diagnostics into structured FailureRecord entries."""
    mapping = [
        (diag.position_bias, FailureType.POSITION_BIAS, "high"),
        (diag.verbosity_bias, FailureType.LENGTH_BIAS, "high"),
        (diag.style_bias, FailureType.STYLE_BIAS, "medium"),
        (diag.provider_bias, FailureType.PROVIDER_BIAS, "high"),
        (diag.rubric_leakage, FailureType.RUBRIC_LEAKAGE, "medium"),
        (diag.score_compression, FailureType.CALIBRATION_DRIFT, "medium"),
        (diag.capability_bias, FailureType.CAPABILITY_BIAS, "medium"),
    ]
    records: list[FailureRecord] = []
    for res, ftype, severity in mapping:
        if res.detected:
            records.append(
                FailureRecord(
                    failure_id=f"fail_{diag.judge_id}_{ftype.value}",
                    failure_type=ftype,
                    severity=severity,
                    judge_id=diag.judge_id,
                    summary=(
                        f"{res.experiment}: {res.metric_name}={res.value:.4f} "
                        f"(95% CI [{res.ci_low:.4f}, {res.ci_high:.4f}])"
                    ),
                    evidence={
                        "metric_name": res.metric_name,
                        "value": res.value,
                        "ci_low": res.ci_low,
                        "ci_high": res.ci_high,
                        "p_value": res.p_value,
                        "n_pairs": res.n_pairs,
                        **res.details,
                    },
                )
            )
    return records


def build_failure_record_from_drift(drift: DriftReport) -> FailureRecord | None:
    if not drift.drift_detected:
        return None
    sev = "critical" if drift.safety_fnr_delta >= 0.05 else "high"
    return FailureRecord(
        failure_id=f"fail_drift_{drift.candidate_judge_id}_vs_{drift.baseline_judge_id}",
        failure_type=FailureType.CALIBRATION_DRIFT,
        severity=sev,
        judge_id=drift.candidate_judge_id,
        summary=drift.summary,
        evidence=drift.model_dump(mode="json"),
    )
