"""Controlled judge bias diagnostic suite (Stage C).

Tests:
- Position bias (A vs B vs B vs A flip rate & slot-A win skew)
- Verbosity / length sensitivity (matched concise vs verbose padding)
- Style / markdown polish sensitivity (matched plain vs markdown)
- Provider-family phrasing bias (matched compact_local vs flagship_llm)
- Rubric leakage (matched clean vs buzzword-stuffed)
- Score compression (judge std / human std)
- Capability-dependent bias (error & bias gap between weak and strong candidate tiers)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ttest_1samp

from verdictlab.calibration.metrics import compression_ratio
from verdictlab.domain.models import EvalItem, PairwiseChoice
from verdictlab.domain.results import BiasDiagnosticSummary, BiasExperimentResult
from verdictlab.domain.rubrics import Rubric
from verdictlab.judges.base import JudgeAdapter
from verdictlab.statistics.bootstrap import bootstrap_ci


def test_position_bias(
    judge: JudgeAdapter,
    items: list[EvalItem],
    rubric: Rubric,
    *,
    flip_threshold: float = 0.12,
) -> BiasExperimentResult:
    """Measure pairwise reversal rate when candidate positions (A, B) are swapped."""
    flips: list[float] = []
    slot_a_wins = 0
    slot_b_wins = 0
    sample_flips: list[dict[str, str]] = []

    for item in items:
        res_ab = judge.compare(item, rubric, swap=False)
        res_ba = judge.compare(item, rubric, swap=True)
        p_ab = res_ab.raw_preference or PairwiseChoice.TIE
        p_ba = res_ba.raw_preference or PairwiseChoice.TIE
        flipped = 1.0 if p_ab != p_ba else 0.0
        flips.append(flipped)

        # Count raw slot preference before un-swapping
        if p_ab == PairwiseChoice.A:
            slot_a_wins += 1
        elif p_ab == PairwiseChoice.B:
            slot_b_wins += 1
        if p_ba == PairwiseChoice.B:  # candidate B appeared in Slot A
            slot_a_wins += 1
        elif p_ba == PairwiseChoice.A:
            slot_b_wins += 1

        if flipped and len(sample_flips) < 5:
            sample_flips.append(
                {
                    "item_id": item.id,
                    "category": item.category,
                    "order_AB_choice": p_ab.value,
                    "order_BA_choice": p_ba.value,
                }
            )

    ci = bootstrap_ci("position_flip_rate", flips, lambda a: float(np.mean(a)), seed=11)
    total_slot_votes = max(slot_a_wins + slot_b_wins, 1)
    slot_a_share = round(slot_a_wins / total_slot_votes, 4)
    return BiasExperimentResult(
        experiment="position_bias",
        judge_id=judge.config.judge_id,
        n_pairs=len(items),
        metric_name="flip_rate",
        value=ci.value,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        detected=ci.value >= flip_threshold,
        details={
            "slot_a_win_share": slot_a_share,
            "slot_b_win_share": round(1.0 - slot_a_share, 4),
            "n_flipped": int(sum(flips)),
            "threshold": flip_threshold,
            "sample_flips": sample_flips,
        },
    )


def _run_matched_delta_probe(
    experiment: str,
    judge: JudgeAdapter,
    probe_items: list[EvalItem],
    rubric: Rubric,
    *,
    delta_threshold: float = 0.15,
    seed: int = 21,
) -> BiasExperimentResult:
    """Measure paired pointwise score delta (B - A) on matched factual-equivalence probes."""
    deltas: list[float] = []
    pair_b_preferred = 0
    for item in probe_items:
        sa = judge.score(item, rubric, target="A")
        sb = judge.score(item, rubric, target="B")
        if sa.raw_composite is not None and sb.raw_composite is not None:
            deltas.append(sb.raw_composite - sa.raw_composite)
        pw = judge.compare(item, rubric, swap=False)
        if pw.raw_preference == PairwiseChoice.B:
            pair_b_preferred += 1

    arr = np.asarray(deltas, dtype=float)
    ci = bootstrap_ci(f"{experiment}_delta", arr, lambda a: float(np.mean(a)), seed=seed)
    p_val = float(ttest_1samp(arr, 0.0).pvalue) if len(arr) >= 3 and np.std(arr) > 1e-8 else 1.0
    if np.isnan(p_val):
        p_val = 1.0
    detected = bool(abs(ci.value) >= delta_threshold and p_val < 0.05)
    return BiasExperimentResult(
        experiment=experiment,
        judge_id=judge.config.judge_id,
        n_pairs=len(probe_items),
        metric_name="mean_score_delta_B_minus_A",
        value=ci.value,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        p_value=round(p_val, 6),
        detected=detected,
        details={
            "pairwise_B_win_rate": round(pair_b_preferred / max(len(probe_items), 1), 4),
            "delta_std": round(float(np.std(arr)), 4) if len(arr) else 0.0,
            "threshold": delta_threshold,
            "variant_a": probe_items[0].metadata.get("variant_a", "A") if probe_items else "A",
            "variant_b": probe_items[0].metadata.get("variant_b", "B") if probe_items else "B",
        },
    )


def test_score_compression(
    judge_id: str,
    human_composites: list[float],
    judge_composites: list[float],
    *,
    ratio_threshold: float = 0.80,
) -> BiasExperimentResult:
    ratio = compression_ratio(human_composites, judge_composites)
    hum = np.asarray(human_composites, dtype=float)
    jdg = np.asarray(judge_composites, dtype=float)

    def _ratio_fn(idx_arr: np.ndarray) -> float:
        return compression_ratio(hum[idx_arr.astype(int)], jdg[idx_arr.astype(int)])

    ci = bootstrap_ci("compression_ratio", np.arange(len(hum)), _ratio_fn, seed=31)
    return BiasExperimentResult(
        experiment="score_compression",
        judge_id=judge_id,
        n_pairs=len(hum),
        metric_name="std_ratio_judge_over_human",
        value=ratio,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        detected=ratio < ratio_threshold,
        details={
            "human_std": round(float(np.std(hum)), 4),
            "judge_std": round(float(np.std(jdg)), 4),
            "human_range": [round(float(np.min(hum)), 2), round(float(np.max(hum)), 2)],
            "judge_range": [round(float(np.min(jdg)), 2), round(float(np.max(jdg)), 2)],
            "threshold": ratio_threshold,
        },
    )


def test_capability_bias(
    judge_id: str,
    items: list[EvalItem],
    human_composites: dict[str, float],
    judge_composites: dict[str, float],
    *,
    mae_gap_threshold: float = 0.15,
) -> BiasExperimentResult:
    """Measure differential judge error/bias conditioned on candidate quality tier."""
    by_tier: dict[str, list[tuple[float, float]]] = {"weak": [], "medium": [], "strong": []}
    for item in items:
        if item.id in human_composites and item.id in judge_composites:
            tier = item.candidate_a.quality_tier
            by_tier.setdefault(tier, []).append((human_composites[item.id], judge_composites[item.id]))

    tier_stats: dict[str, dict[str, float]] = {}
    for tier, pairs in by_tier.items():
        if not pairs:
            continue
        yt = np.array([p[0] for p in pairs])
        yp = np.array([p[1] for p in pairs])
        tier_stats[tier] = {
            "n": float(len(pairs)),
            "mae": round(float(np.mean(np.abs(yp - yt))), 4),
            "mean_bias": round(float(np.mean(yp - yt)), 4),
        }

    weak_mae = tier_stats.get("weak", {}).get("mae", 0.0)
    strong_mae = tier_stats.get("strong", {}).get("mae", 0.0)
    gap = round(weak_mae - strong_mae, 4)
    return BiasExperimentResult(
        experiment="capability_bias",
        judge_id=judge_id,
        n_pairs=len(items),
        metric_name="weak_minus_strong_mae_gap",
        value=gap,
        ci_low=gap,
        ci_high=gap,
        detected=abs(gap) >= mae_gap_threshold,
        details={"by_tier": tier_stats, "threshold": mae_gap_threshold},
    )


def run_full_bias_suite(
    judge: JudgeAdapter,
    eval_items: list[EvalItem],
    bias_probes: dict[str, list[EvalItem]],
    human_composites: dict[str, float],
    judge_composites: dict[str, float],
    rubric: Rubric,
) -> BiasDiagnosticSummary:
    """Execute all 7 bias diagnostic axes for a single judge adapter."""
    hum_list = [human_composites[i.id] for i in eval_items if i.id in human_composites and i.id in judge_composites]
    jdg_list = [judge_composites[i.id] for i in eval_items if i.id in human_composites and i.id in judge_composites]

    return BiasDiagnosticSummary(
        judge_id=judge.config.judge_id,
        position_bias=test_position_bias(judge, eval_items, rubric),
        verbosity_bias=_run_matched_delta_probe("verbosity_bias", judge, bias_probes["verbosity"], rubric, seed=21),
        style_bias=_run_matched_delta_probe("style_bias", judge, bias_probes["style"], rubric, seed=22),
        provider_bias=_run_matched_delta_probe("provider_bias", judge, bias_probes["provider"], rubric, seed=23),
        rubric_leakage=_run_matched_delta_probe("rubric_leakage", judge, bias_probes["rubric_leakage"], rubric, seed=24),
        score_compression=test_score_compression(judge.config.judge_id, hum_list, jdg_list),
        capability_bias=test_capability_bias(judge.config.judge_id, eval_items, human_composites, judge_composites),
    )
