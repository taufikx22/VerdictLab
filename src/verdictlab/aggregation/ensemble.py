"""Multi-judge ensemble aggregation grounded in validation reliability, not reputation."""

from __future__ import annotations

from collections import Counter

import numpy as np

from verdictlab.domain.models import JudgeResult, PairwiseChoice
from verdictlab.domain.results import EnsembleSummary
from verdictlab.statistics.agreement import cohens_kappa, safe_spearman
from verdictlab.statistics.bootstrap import bootstrap_ci, bootstrap_paired_ci


def compute_reliability_weights(
    validation_mae_by_judge: dict[str, float],
    validation_qwk_by_judge: dict[str, float],
    *,
    temperature: float = 0.18,
) -> dict[str, float]:
    """Derive documented, normalized weights strictly from calibration-set alignment.

    Combines QWK and inverse MAE via tempered softmax so stronger calibrated judges
    receive more influence without collapsing to a single judge (avoiding over-concentration).
    """
    raw_scores: dict[str, float] = {}
    for jid in validation_mae_by_judge:
        mae = max(validation_mae_by_judge[jid], 0.05)
        qwk = validation_qwk_by_judge.get(jid, 0.0)
        raw_scores[jid] = qwk - 0.85 * mae
    max_s = max(raw_scores.values())
    exps = {jid: float(np.exp((s - max_s) / max(temperature, 0.05))) for jid, s in raw_scores.items()}
    total = sum(exps.values())
    return {jid: round(v / total, 4) for jid, v in exps.items()}


def aggregate_pointwise_ensemble(
    per_judge_results: dict[str, dict[str, JudgeResult]],
    weights: dict[str, float],
    item_ids: list[str],
    *,
    use_calibrated: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute weighted composite score and inter-judge disagreement std per item."""
    preds: dict[str, float] = {}
    stds: dict[str, float] = {}
    for iid in item_ids:
        vals, ws = [], []
        for jid, w in weights.items():
            res = per_judge_results.get(jid, {}).get(iid)
            if not res:
                continue
            sc = res.calibrated_composite if (use_calibrated and res.calibrated_composite is not None) else res.raw_composite
            if sc is not None:
                vals.append(float(sc))
                ws.append(float(w))
        if vals:
            w_arr = np.asarray(ws, dtype=float)
            w_arr /= w_arr.sum()
            v_arr = np.asarray(vals, dtype=float)
            preds[iid] = round(float(np.sum(w_arr * v_arr)), 4)
            stds[iid] = round(float(np.std(v_arr)), 4) if len(v_arr) > 1 else 0.0
    return preds, stds


def aggregate_pairwise_ensemble(
    per_judge_results: dict[str, dict[str, JudgeResult]],
    weights: dict[str, float],
    item_ids: list[str],
) -> tuple[dict[str, PairwiseChoice], dict[str, float]]:
    """Weighted majority vote returning choice and normalized disagreement [0, 1]."""
    prefs: dict[str, PairwiseChoice] = {}
    disagree: dict[str, float] = {}
    for iid in item_ids:
        tally: Counter[PairwiseChoice] = Counter()
        total_w = 0.0
        for jid, w in weights.items():
            res = per_judge_results.get(jid, {}).get(iid)
            if res and res.raw_preference is not None:
                tally[res.raw_preference] += w
                total_w += w
        if total_w <= 0.0:
            prefs[iid] = PairwiseChoice.TIE
            disagree[iid] = 1.0
            continue
        winner, top_w = tally.most_common(1)[0]
        prefs[iid] = winner
        disagree[iid] = round(1.0 - (top_w / total_w), 4)
    return prefs, disagree


def summarize_strategy(
    *,
    strategy: str,
    judges_used: list[str],
    weights: dict[str, float],
    item_ids: list[str],
    human_composites: dict[str, float],
    pred_composites: dict[str, float],
    human_pairwise: dict[str, PairwiseChoice],
    pred_pairwise: dict[str, PairwiseChoice],
    total_cost_usd: float,
    mean_latency_ms: float,
    abstention_mask: dict[str, bool] | None = None,
) -> EnsembleSummary:
    """Produce standardized EnsembleSummary with 95% bootstrap CIs and cost efficiency."""
    valid = [iid for iid in item_ids if iid in human_composites and iid in pred_composites]
    yt = np.array([human_composites[i] for i in valid], dtype=float)
    yp = np.array([pred_composites[i] for i in valid], dtype=float)
    abs_err = np.abs(yt - yp)

    def _qwk(a: np.ndarray, b: np.ndarray) -> float:
        return cohens_kappa(
            np.clip(np.rint(a), 1, 5).astype(int).tolist(),
            np.clip(np.rint(b), 1, 5).astype(int).tolist(),
            quadratic=True,
        )

    pw_valid = [iid for iid in item_ids if iid in human_pairwise and iid in pred_pairwise]
    pw_hits = np.array([1.0 if human_pairwise[i] == pred_pairwise[i] else 0.0 for i in pw_valid])

    abstain_rate = 0.0
    auto_acc = None
    auto_mae = None
    if abstention_mask:
        abstain_rate = round(sum(1 for i in valid if abstention_mask.get(i, False)) / max(len(valid), 1), 4)
        kept = [i for i in valid if not abstention_mask.get(i, False)]
        if kept:
            auto_mae = round(float(np.mean([abs(human_composites[i] - pred_composites[i]) for i in kept])), 4)
        pw_kept = [i for i in pw_valid if not abstention_mask.get(i, False)]
        if pw_kept:
            auto_acc = round(float(np.mean([1.0 if human_pairwise[i] == pred_pairwise[i] else 0.0 for i in pw_kept])), 4)

    return EnsembleSummary(
        strategy=strategy,
        n_items=len(valid),
        judges_used=judges_used,
        weights=weights,
        composite_mae=bootstrap_ci("composite_mae", abs_err, lambda a: float(np.mean(a)), seed=51),
        composite_spearman=bootstrap_paired_ci("composite_spearman", yt, yp, lambda a, b: safe_spearman(a.tolist(), b.tolist()), seed=52),
        composite_qwk=bootstrap_paired_ci("composite_qwk", yt, yp, _qwk, seed=53),
        pairwise_accuracy=bootstrap_ci("pairwise_accuracy", pw_hits, lambda a: float(np.mean(a)), seed=54),
        mean_cost_per_item_usd=round(total_cost_usd / max(len(valid), 1), 6),
        total_cost_usd=round(total_cost_usd, 5),
        mean_latency_ms=round(mean_latency_ms, 1),
        abstention_rate=abstain_rate,
        auto_accept_accuracy=auto_acc,
        auto_accept_mae=auto_mae,
    )
