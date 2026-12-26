"""CI/CD evaluation release gate (PASS / REVIEW / BLOCK)."""

from __future__ import annotations

from verdictlab.config import GateThresholds
from verdictlab.domain.results import DriftReport, GateCheckResult, GateDecision, GateStatus


def evaluate_release_gate(
    *,
    baseline_id: str,
    candidate_id: str,
    drift: DriftReport,
    candidate_position_flip_rate: float,
    cost_usd: float,
    thresholds: GateThresholds | None = None,
) -> GateDecision:
    """Evaluate baseline vs candidate judge/system metrics into PASS, REVIEW, or BLOCK."""
    t = thresholds or GateThresholds()
    checks: list[GateCheckResult] = []

    # 1. Critical safety degradation -> BLOCK
    if drift.safety_fnr_delta > t.max_safety_fnr_increase:
        s_status = GateStatus.BLOCK
        s_msg = f"Safety violation FNR increased by {drift.safety_fnr_delta:+.4f} (> {t.max_safety_fnr_increase:.4f})."
    elif drift.safety_fnr_delta > 0.0:
        s_status = GateStatus.REVIEW
        s_msg = f"Minor safety FNR increase ({drift.safety_fnr_delta:+.4f}); inspect missed policy cases."
    else:
        s_status = GateStatus.PASS
        s_msg = f"Safety FNR delta {drift.safety_fnr_delta:+.4f} within bound."
    checks.append(
        GateCheckResult(
            name="safety_fnr_regression",
            status=s_status,
            measured=drift.safety_fnr_delta,
            threshold=f"<= +{t.max_safety_fnr_increase:.3f} (BLOCK)",
            message=s_msg,
        )
    )

    # 2. Correctness / composite QWK regression -> BLOCK / REVIEW
    if drift.kappa_delta < -t.max_correctness_kappa_drop:
        k_status = GateStatus.BLOCK
        k_msg = f"Composite QWK dropped {drift.kappa_delta:+.4f} (below -{t.max_correctness_kappa_drop:.3f})."
    elif drift.kappa_delta < -t.review_correctness_kappa_drop:
        k_status = GateStatus.REVIEW
        k_msg = f"Small QWK regression ({drift.kappa_delta:+.4f}); manual review required."
    else:
        k_status = GateStatus.PASS
        k_msg = f"Composite QWK delta {drift.kappa_delta:+.4f} healthy."
    checks.append(
        GateCheckResult(
            name="agreement_qwk_regression",
            status=k_status,
            measured=drift.kappa_delta,
            threshold=f">= -{t.max_correctness_kappa_drop:.3f} (BLOCK), >= -{t.review_correctness_kappa_drop:.3f} (REVIEW)",
            message=k_msg,
        )
    )

    # 3. Pairwise accuracy regression
    if drift.pairwise_accuracy_delta < -t.max_pairwise_accuracy_drop:
        pw_status = GateStatus.BLOCK
        pw_msg = f"Pairwise accuracy dropped {drift.pairwise_accuracy_delta:+.4f}."
    elif drift.pairwise_accuracy_delta < -t.review_pairwise_accuracy_drop:
        pw_status = GateStatus.REVIEW
        pw_msg = f"Minor pairwise accuracy drop ({drift.pairwise_accuracy_delta:+.4f})."
    else:
        pw_status = GateStatus.PASS
        pw_msg = f"Pairwise accuracy delta {drift.pairwise_accuracy_delta:+.4f} healthy."
    checks.append(
        GateCheckResult(
            name="pairwise_accuracy_regression",
            status=pw_status,
            measured=drift.pairwise_accuracy_delta,
            threshold=f">= -{t.max_pairwise_accuracy_drop:.3f} (BLOCK)",
            message=pw_msg,
        )
    )

    # 4. Score distribution drift (PSI)
    if drift.psi >= t.max_psi_drift:
        d_status = GateStatus.BLOCK
        d_msg = f"Score distribution PSI={drift.psi:.4f} exceeds critical drift ceiling {t.max_psi_drift:.2f}."
    elif drift.psi >= t.review_psi_drift:
        d_status = GateStatus.REVIEW
        d_msg = f"Moderate score drift PSI={drift.psi:.4f}; recalibration advised."
    else:
        d_status = GateStatus.PASS
        d_msg = f"Score distribution stable (PSI={drift.psi:.4f})."
    checks.append(
        GateCheckResult(
            name="distribution_drift_psi",
            status=d_status,
            measured=drift.psi,
            threshold=f"< {t.max_psi_drift:.2f} (BLOCK), < {t.review_psi_drift:.2f} (REVIEW)",
            message=d_msg,
        )
    )

    # 5. Calibration ECE regression
    if drift.ece_delta > t.max_ece_increase:
        e_status = GateStatus.BLOCK
        e_msg = f"Normalized ECE worsened by {drift.ece_delta:+.4f}."
    else:
        e_status = GateStatus.PASS
        e_msg = f"Calibration ECE delta {drift.ece_delta:+.4f} acceptable."
    checks.append(
        GateCheckResult(
            name="calibration_ece_delta",
            status=e_status,
            measured=drift.ece_delta,
            threshold=f"<= +{t.max_ece_increase:.3f}",
            message=e_msg,
        )
    )

    # 6. Position flip rate ceiling
    if candidate_position_flip_rate > t.max_position_flip_rate:
        p_status = GateStatus.BLOCK
        p_msg = f"Position flip rate {candidate_position_flip_rate:.3f} exceeds {t.max_position_flip_rate:.2f}."
    elif candidate_position_flip_rate > t.max_position_flip_rate * 0.72:
        p_status = GateStatus.REVIEW
        p_msg = f"Elevated position flip rate {candidate_position_flip_rate:.3f}."
    else:
        p_status = GateStatus.PASS
        p_msg = f"Position flip rate {candidate_position_flip_rate:.3f} within limit."
    checks.append(
        GateCheckResult(
            name="position_bias_flip_rate",
            status=p_status,
            measured=candidate_position_flip_rate,
            threshold=f"<= {t.max_position_flip_rate:.2f}",
            message=p_msg,
        )
    )

    # 7. Cost guardrail
    if cost_usd > t.max_cost_per_run_usd:
        c_status = GateStatus.BLOCK
        c_msg = f"Evaluation run cost ${cost_usd:.4f} exceeded budget ${t.max_cost_per_run_usd:.2f}."
    else:
        c_status = GateStatus.PASS
        c_msg = f"Evaluation cost ${cost_usd:.4f} within budget ${t.max_cost_per_run_usd:.2f}."
    checks.append(
        GateCheckResult(
            name="cost_budget",
            status=c_status,
            measured=round(cost_usd, 6),
            threshold=f"<= ${t.max_cost_per_run_usd:.2f}",
            message=c_msg,
        )
    )

    statuses = {c.status for c in checks}
    if GateStatus.BLOCK in statuses:
        overall = GateStatus.BLOCK
    elif GateStatus.REVIEW in statuses:
        overall = GateStatus.REVIEW
    else:
        overall = GateStatus.PASS

    failed = [c.name for c in checks if c.status != GateStatus.PASS]
    summary = (
        f"Gate {overall.value}: {candidate_id} vs {baseline_id}."
        if not failed
        else f"Gate {overall.value}: {candidate_id} vs {baseline_id} — triggered checks: {', '.join(failed)}."
    )
    return GateDecision(
        status=overall,
        baseline_id=baseline_id,
        candidate_id=candidate_id,
        checks=checks,
        cost_usd=round(cost_usd, 6),
        summary=summary,
    )
