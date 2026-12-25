"""Human review queue builder and adjudication workflow."""

from __future__ import annotations

from verdictlab.domain.models import (
    EvalItem,
    JudgeResult,
    ReviewItem,
    ReviewStatus,
    RoutingDecision,
    RoutingTier,
)
from verdictlab.storage import AuditStore


def enqueue_escalations(
    store: AuditStore,
    run_id: str,
    items_by_id: dict[str, EvalItem],
    decisions: list[RoutingDecision],
    per_judge_pw: dict[str, dict[str, JudgeResult]],
) -> list[ReviewItem]:
    """Create prioritized ReviewItem records for items routed to human_review."""
    queued: list[ReviewItem] = []
    for dec in decisions:
        if dec.tier != RoutingTier.HUMAN_REVIEW:
            continue
        item = items_by_id.get(dec.item_id)
        if not item:
            continue
        if any("safety" in r for r in dec.reasons):
            priority = "critical"
        elif dec.confidence < 0.48 or dec.disagreement_std >= 0.95:
            priority = "high"
        else:
            priority = "medium"

        raw_map: dict[str, float] = {}
        cal_map: dict[str, float] = {}
        for jid, res_map in per_judge_pw.items():
            res = res_map.get(dec.item_id)
            if res:
                if res.raw_composite is not None:
                    raw_map[jid] = res.raw_composite
                if res.calibrated_composite is not None:
                    cal_map[jid] = res.calibrated_composite

        queued.append(
            ReviewItem(
                review_id=f"rev_{run_id}_{dec.item_id}",
                run_id=run_id,
                item_id=dec.item_id,
                category=item.category,
                priority=priority,
                status=ReviewStatus.PENDING,
                reasons=dec.reasons,
                confidence=dec.confidence,
                disagreement_std=dec.disagreement_std,
                judge_raw_scores=raw_map,
                judge_calibrated_scores=cal_map,
            )
        )
    if queued:
        store.save_review_items(queued)
    return queued
