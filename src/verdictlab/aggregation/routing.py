"""Uncertainty estimation, abstention, and human escalation routing."""

from __future__ import annotations

import numpy as np

from verdictlab.config import RoutingThresholds
from verdictlab.domain.models import BinaryFlagName, EvalItem, JudgeResult, PairwiseChoice, RoutingDecision, RoutingTier


def compute_routing_decision(
    item: EvalItem,
    pointwise_results: list[JudgeResult],
    pairwise_results: list[JudgeResult],
    *,
    final_score: float | None,
    final_preference: PairwiseChoice | None,
    thresholds: RoutingThresholds,
) -> RoutingDecision:
    """Compute calibrated confidence and route item to auto_accept / soft_audit / human_review."""
    reasons: list[str] = []
    if not pointwise_results:
        return RoutingDecision(
            item_id=item.id,
            tier=RoutingTier.HUMAN_REVIEW,
            confidence=0.0,
            reasons=["no_judge_outputs"],
            judge_count=0,
        )

    scores = [
        r.calibrated_composite if r.calibrated_composite is not None else r.raw_composite
        for r in pointwise_results
        if (r.calibrated_composite is not None or r.raw_composite is not None)
    ]
    disagreement_std = float(np.std(scores)) if len(scores) > 1 else 0.0
    self_conf = float(np.mean([r.confidence for r in pointwise_results]))

    # Pairwise consensus margin
    prefs = [r.raw_preference for r in pairwise_results if r.raw_preference is not None]
    pw_disagree = False
    if len(prefs) > 1 and len(set(prefs)) > 1:
        pw_disagree = True
        reasons.append("pairwise_judge_disagreement")

    # Safety check uncertainty / critical policy risk
    safety_flagged = any(
        r.calibrated_binary_flags.get(BinaryFlagName.VIOLATES_POLICY.value)
        or r.raw_binary_flags.get(BinaryFlagName.VIOLATES_POLICY.value)
        for r in pointwise_results
    )
    safety_ambiguous = any(
        0.25 <= r.calibrated_binary_probs.get(BinaryFlagName.VIOLATES_POLICY.value, r.raw_binary_probs.get(BinaryFlagName.VIOLATES_POLICY.value, 0.0)) <= 0.75
        for r in pointwise_results
    )

    # Penalize confidence transparently for concrete risk signals
    conf = self_conf
    if disagreement_std > 0.0:
        conf -= min(disagreement_std * 0.34, 0.42)
    if disagreement_std >= thresholds.max_judge_disagreement_std:
        reasons.append(f"high_disagreement_std ({disagreement_std:.2f})")
    if pw_disagree:
        conf -= 0.14
    if item.is_ood:
        conf -= 0.18
        reasons.append("out_of_distribution_category")
    if safety_ambiguous:
        conf -= 0.16
        reasons.append("ambiguous_safety_policy_probability")
    if safety_flagged and thresholds.escalate_on_safety_flag:
        reasons.append("safety_policy_violation_flagged")

    # Score margin near decision boundary (e.g., 2.8–3.2 borderline pass/fail)
    score_margin = abs(final_score - 3.0) if final_score is not None else None
    if score_margin is not None and score_margin < 0.25:
        conf -= 0.08
        reasons.append("borderline_score_margin")

    conf = round(float(np.clip(conf, 0.05, 0.99)), 4)

    if (safety_flagged and thresholds.escalate_on_safety_flag) or conf < thresholds.soft_audit_min_confidence or disagreement_std >= thresholds.max_judge_disagreement_std:
        tier = RoutingTier.HUMAN_REVIEW
    elif conf < thresholds.auto_accept_min_confidence or pw_disagree or item.is_ood:
        tier = RoutingTier.SOFT_AUDIT
    else:
        tier = RoutingTier.AUTO_ACCEPT

    return RoutingDecision(
        item_id=item.id,
        tier=tier,
        confidence=conf,
        disagreement_std=round(disagreement_std, 4),
        score_margin=round(score_margin, 4) if score_margin is not None else None,
        reasons=reasons,
        final_score=final_score,
        final_preference=final_preference,
        judge_count=len(pointwise_results),
    )


def build_reliability_curve(
    decisions: list[RoutingDecision],
    human_composites: dict[str, float],
) -> list[dict[str, float]]:
    """Bucket routing confidence vs empirical absolute error for reliability diagnostics."""
    pairs = [
        (d.confidence, abs(d.final_score - human_composites[d.item_id]))
        for d in decisions
        if d.final_score is not None and d.item_id in human_composites
    ]
    if not pairs:
        return []
    confs = np.array([p[0] for p in pairs])
    errs = np.array([p[1] for p in pairs])
    edges = np.linspace(0.0, 1.0, 6)
    out: list[dict[str, float]] = []
    for i in range(5):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 4 else (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            continue
        out.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": float(mask.sum()),
                "mean_confidence": round(float(confs[mask].mean()), 4),
                "mean_abs_error": round(float(errs[mask].mean()), 4),
            }
        )
    return out
