"""End-to-end VerdictLab evaluation orchestrator covering Stages A through G."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from verdictlab.aggregation import (
    aggregate_pairwise_ensemble,
    aggregate_pointwise_ensemble,
    build_reliability_curve,
    compute_reliability_weights,
    compute_routing_decision,
    summarize_strategy,
)
from verdictlab.bias import (
    build_failure_record_from_drift,
    build_failure_records_from_bias,
    run_full_bias_suite,
)
from verdictlab.calibration import FittedJudgeCalibrator, evaluate_calibration_effect, normalized_score_ece
from verdictlab.config import Settings
from verdictlab.cost import summarize_costs
from verdictlab.datasets import DatasetBundle, aggregate_human_consensus
from verdictlab.domain.models import (
    BinaryFlagName,
    EvalItem,
    EvaluationRun,
    FailureRecord,
    JudgeResult,
    PairwiseChoice,
    utc_now,
)
from verdictlab.domain.results import PointwiseEvaluationSummary
from verdictlab.domain.rubrics import Rubric, get_rubric
from verdictlab.gates import evaluate_release_gate
from verdictlab.judges import DiskJudgeCache, JudgeAdapter, build_judge_adapter, default_simulated_configs
from verdictlab.review import enqueue_escalations
from verdictlab.statistics import (
    binary_policy_metrics,
    bootstrap_ci,
    bootstrap_paired_ci,
    cohens_kappa,
    compare_judge_versions,
    compute_human_baseline,
    ordinal_agreement,
    paired_bootstrap_test,
    safe_spearman,
)
from verdictlab.storage import AuditStore


def _summarize_pointwise(
    judge_id: str,
    split: str,
    results: list[JudgeResult],
    human_pw: dict[str, dict[str, float]],
    human_bin: dict[str, dict[str, bool]],
    rubric: Rubric,
    *,
    use_calibrated: bool,
) -> PointwiseEvaluationSummary:
    valid = [r for r in results if r.item_id in human_pw]
    hum_comp = np.array([rubric.weighted_composite(human_pw[r.item_id]) for r in valid], dtype=float)
    pred_comp = np.array(
        [
            float(r.calibrated_composite if (use_calibrated and r.calibrated_composite is not None) else r.raw_composite)
            for r in valid
        ],
        dtype=float,
    )

    def _qwk(a: np.ndarray, b: np.ndarray) -> float:
        return cohens_kappa(
            np.clip(np.rint(a), 1, 5).astype(int).tolist(),
            np.clip(np.rint(b), 1, 5).astype(int).tolist(),
            quadratic=True,
        )

    by_dim = {}
    for d in rubric.dimension_names:
        yt = [human_pw[r.item_id][d] for r in valid if d in human_pw[r.item_id]]
        yp = [
            float((r.calibrated_scores if (use_calibrated and r.calibrated_scores) else r.raw_scores)[d])
            for r in valid
            if d in human_pw[r.item_id]
        ]
        by_dim[d] = ordinal_agreement(yt, yp)

    bin_metrics = {}
    for chk in rubric.binary_checks:
        probs = []
        truths = []
        for r in valid:
            if r.item_id in human_bin and chk.name in human_bin[r.item_id]:
                p_src = r.calibrated_binary_probs if (use_calibrated and r.calibrated_binary_probs) else r.raw_binary_probs
                if chk.name in p_src:
                    probs.append(float(p_src[chk.name]))
                    truths.append(bool(human_bin[r.item_id][chk.name]))
        bin_metrics[chk.name] = binary_policy_metrics(chk.name, probs, truths)

    hum_std = float(np.std(hum_comp)) if len(hum_comp) else 1.0
    jdg_std = float(np.std(pred_comp)) if len(pred_comp) else 1.0
    ece_norm, _ = normalized_score_ece(hum_comp, pred_comp, scale_min=rubric.scale_min, scale_max=rubric.scale_max)

    return PointwiseEvaluationSummary(
        judge_id=judge_id,
        split=split,
        is_calibrated=use_calibrated,
        n_items=len(valid),
        overall_composite_mae=bootstrap_ci("composite_mae", np.abs(hum_comp - pred_comp), lambda a: float(np.mean(a)), seed=61),
        overall_composite_spearman=bootstrap_paired_ci("composite_spearman", hum_comp, pred_comp, lambda a, b: safe_spearman(a.tolist(), b.tolist()), seed=62),
        overall_composite_qwk=bootstrap_paired_ci("composite_qwk", hum_comp, pred_comp, _qwk, seed=63),
        by_dimension=by_dim,
        binary_checks=bin_metrics,
        human_score_std=round(hum_std, 4),
        judge_score_std=round(jdg_std, 4),
        score_compression_ratio=round(jdg_std / max(hum_std, 1e-6), 4),
        score_mean_bias=round(float(np.mean(pred_comp - hum_comp)), 4) if len(hum_comp) else 0.0,
        ece_normalized=ece_norm,
    )


class EvalOrchestrator:
    """Runs complete calibrated LLM-as-a-Judge pipeline with durable provenance."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.cache = DiskJudgeCache(self.settings.cache_dir)
        self.store = AuditStore(self.settings.db_path)

    def _run_judge_on_items(
        self, judge: JudgeAdapter, items: list[EvalItem], rubric: Rubric
    ) -> tuple[list[JudgeResult], list[JudgeResult]]:
        pw = [judge.score(item, rubric, target="A") for item in items]
        pair = [judge.compare(item, rubric, swap=False) for item in items]
        return pw, pair

    def run_full_pipeline(
        self,
        bundle: DatasetBundle,
        *,
        rubric_version: str = "support_v2",
        calibration_method: str = "auto",
        binary_calibration: str = "platt",
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        """Execute Stages A–G + all 5 deliberate failure exercises."""
        bundle.verify_disjoint_splits()
        rubric: Rubric = get_rubric(rubric_version)
        dims = rubric.dimension_names
        bin_names = [b.name for b in rubric.binary_checks]

        cal_items = bundle.calibration_items
        eval_items = bundle.evaluation_items
        ood_items = bundle.ood_items
        items_by_id = bundle.items_by_id()
        cal_ids = {i.id for i in cal_items}
        eval_ids = {i.id for i in eval_items}
        ood_ids = {i.id for i in ood_items}

        human_pw, human_bin, human_pair = aggregate_human_consensus(bundle.labels, dims)
        human_comp = {iid: rubric.weighted_composite(sc) for iid, sc in human_pw.items()}

        run_id = f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        sim_cfgs = default_simulated_configs()
        panel_ids = ["judge_alpha_v2.3", "judge_beta_v2.3", "judge_gamma_v2.3"]
        prompt_v2_id = "judge_alpha_v2.3_prompt_v2"
        drift_id = "judge_alpha_v2.4"

        all_judge_ids = [*panel_ids, prompt_v2_id, drift_id]
        # Simulated judges are deterministic and fast in memory; keep DiskJudgeCache for live LLM calls.
        adapters = {
            jid: build_judge_adapter(sim_cfgs[jid], cache=self.cache if sim_cfgs[jid].is_live_llm else None)
            for jid in all_judge_ids
        }

        run_header = EvaluationRun(
            id=run_id,
            judge_configs=[sim_cfgs[jid] for jid in all_judge_ids],
            rubric_version=rubric.version,
            rubric_hash=rubric.rubric_hash,
            dataset_version=bundle.manifest.dataset_version,
            dataset_hash=bundle.manifest.dataset_hash,
            calibration_set_hash=bundle.manifest.calibration_set_hash,
            evaluation_set_hash=bundle.manifest.evaluation_set_hash,
            data_origin=bundle.manifest.data_origin,
        )

        # ---- Stage A: Human baseline ----
        human_baseline_eval = compute_human_baseline(
            bundle.labels, dims, bin_names, allowed_item_ids=eval_ids
        )
        human_baseline_all = compute_human_baseline(
            bundle.labels, dims, bin_names, allowed_item_ids=cal_ids | eval_ids
        )

        # ---- Stages B, C, D, E: Score calibration, test, OOD & run bias probes ----
        all_results_flat: list[JudgeResult] = []
        raw_pw_eval_map: dict[str, dict[str, JudgeResult]] = {}
        cal_pw_eval_map: dict[str, dict[str, JudgeResult]] = {}
        cal_pw_ood_map: dict[str, dict[str, JudgeResult]] = {}
        pair_eval_map: dict[str, dict[str, JudgeResult]] = {}
        pair_ood_map: dict[str, dict[str, JudgeResult]] = {}

        raw_summaries: dict[str, dict[str, Any]] = {}
        cal_summaries: dict[str, dict[str, Any]] = {}
        ood_summaries: dict[str, dict[str, Any]] = {}
        cal_effects: dict[str, dict[str, Any]] = {}
        cal_artifacts: dict[str, dict[str, Any]] = {}
        cal_method_comparison: dict[str, list[dict[str, Any]]] = {}
        bias_reports: dict[str, dict[str, Any]] = {}
        all_failures: list[FailureRecord] = []
        val_mae_by_judge: dict[str, float] = {}
        val_qwk_by_judge: dict[str, float] = {}
        fitted_calibrators: dict[str, FittedJudgeCalibrator] = {}

        for jid in all_judge_ids:
            adapter = adapters[jid]
            pw_cal, pair_cal = self._run_judge_on_items(adapter, cal_items, rubric)
            pw_eval, pair_eval = self._run_judge_on_items(adapter, eval_items, rubric)
            pw_ood, pair_ood = self._run_judge_on_items(adapter, ood_items, rubric)

            # Raw Stage B evaluation on held-out split
            raw_sum = _summarize_pointwise(jid, "evaluation", pw_eval, human_pw, human_bin, rubric, use_calibrated=False)
            raw_summaries[jid] = raw_sum.model_dump(mode="json")

            # Validation metrics on calibration split for ensemble weighting (never peek at test!)
            cal_raw_sum = _summarize_pointwise(jid, "calibration", pw_cal, human_pw, human_bin, rubric, use_calibrated=False)
            val_mae_by_judge[jid] = cal_raw_sum.overall_composite_mae.value
            val_qwk_by_judge[jid] = cal_raw_sum.overall_composite_qwk.value

            # Stage D: compare linear vs moment_match vs isotonic cleanly, fit strictly on cal split
            comp_rows = []
            for m in ("linear", "moment_match", "isotonic"):
                tmp_cal = FittedJudgeCalibrator(jid, rubric, method=m, binary_method=binary_calibration)
                tmp_cal.fit(pw_cal, human_pw, human_bin, eval_item_ids=eval_ids)
                tmp_applied = tmp_cal.apply(pw_eval)
                eff = evaluate_calibration_effect(tmp_applied, human_pw, rubric, method=m, n_cal=len(pw_cal))
                comp_rows.append(eff.model_dump(mode="json"))
            cal_method_comparison[jid] = comp_rows

            calibrator = FittedJudgeCalibrator(jid, rubric, method=calibration_method, binary_method=binary_calibration)
            cal_art = calibrator.fit(pw_cal, human_pw, human_bin, eval_item_ids=eval_ids)
            fitted_calibrators[jid] = calibrator
            cal_artifacts[jid] = cal_art.model_dump(mode="json")
            self.store.save_calibration_record(cal_art.model_dump(mode="json"))

            # Stage E: apply calibrator to untouched held-out & OOD splits
            pw_eval_cal = calibrator.apply(pw_eval)
            pw_ood_cal = calibrator.apply(pw_ood)
            eff_main = evaluate_calibration_effect(pw_eval_cal, human_pw, rubric, method=cal_art.method, n_cal=len(pw_cal))
            cal_effects[jid] = eff_main.model_dump(mode="json")

            cal_sum = _summarize_pointwise(jid, "evaluation", pw_eval_cal, human_pw, human_bin, rubric, use_calibrated=True)
            ood_sum = _summarize_pointwise(jid, "ood", pw_ood_cal, human_pw, human_bin, rubric, use_calibrated=True)
            cal_summaries[jid] = cal_sum.model_dump(mode="json")
            ood_summaries[jid] = ood_sum.model_dump(mode="json")

            # Stage C: controlled bias diagnostics
            raw_eval_comp_map = {r.item_id: r.raw_composite for r in pw_eval if r.raw_composite is not None}
            bias_diag = run_full_bias_suite(adapter, eval_items, bundle.bias_probes, human_comp, raw_eval_comp_map, rubric)
            bias_reports[jid] = bias_diag.model_dump(mode="json")
            all_failures.extend(build_failure_records_from_bias(bias_diag))

            raw_pw_eval_map[jid] = {r.item_id: r for r in pw_eval}
            cal_pw_eval_map[jid] = {r.item_id: r for r in pw_eval_cal}
            cal_pw_ood_map[jid] = {r.item_id: r for r in pw_ood_cal}
            pair_eval_map[jid] = {r.item_id: r for r in pair_eval}
            pair_ood_map[jid] = {r.item_id: r for r in pair_ood}

            all_results_flat.extend(pw_cal + pw_eval_cal + pw_ood_cal + pair_cal + pair_eval + pair_ood)

        # ---- Deliberate Failure 3: Calibration Leakage Demo (judge_beta_v2.3) ----
        beta_adapter = adapters["judge_beta_v2.3"]
        beta_eval_raw = list(raw_pw_eval_map["judge_beta_v2.3"].values())
        leaked_cal = FittedJudgeCalibrator("judge_beta_v2.3", rubric, method="isotonic", binary_method="platt")
        leaked_cal.fit(beta_eval_raw, human_pw, human_bin, allow_leakage_demo=True)
        leaked_applied = leaked_cal.apply(beta_eval_raw)
        leaked_metrics = evaluate_calibration_effect(
            leaked_applied, human_pw, rubric, method="isotonic_LEAKED_DEMO", n_cal=len(beta_eval_raw)
        )
        proper_iso = next(r for r in cal_method_comparison["judge_beta_v2.3"] if r["method"] == "isotonic")
        leakage_demo = {
            "judge_id": "judge_beta_v2.3",
            "proper_held_out": proper_iso,
            "leaked_in_sample": leaked_metrics.model_dump(mode="json"),
            "mae_optimism_gap": round(proper_iso["calibrated_mae"] - leaked_metrics.calibrated_mae, 4),
            "qwk_optimism_gap": round(leaked_metrics.calibrated_qwk - proper_iso["calibrated_qwk"], 4),
            "warning": "DELIBERATE FAILURE EXERCISE: In-sample isotonic fitting leaks test noise and overstates accuracy.",
        }

        # ---- Stage F: Multi-judge ensemble, naive majority, calibrated weighted & cascade ----
        eval_id_list = [i.id for i in eval_items]
        panel_val_mae = {jid: val_mae_by_judge[jid] for jid in panel_ids}
        panel_val_qwk = {jid: val_qwk_by_judge[jid] for jid in panel_ids}
        rel_weights = compute_reliability_weights(panel_val_mae, panel_val_qwk, temperature=0.18)
        equal_weights = {jid: round(1.0 / len(panel_ids), 4) for jid in panel_ids}

        ensemble_strategies: list[dict[str, Any]] = []
        # Individual judges (raw & calibrated)
        for jid in panel_ids:
            p_raw = {i: raw_pw_eval_map[jid][i].raw_composite for i in eval_id_list if raw_pw_eval_map[jid][i].raw_composite is not None}
            p_cal = {i: cal_pw_eval_map[jid][i].calibrated_composite for i in eval_id_list if cal_pw_eval_map[jid][i].calibrated_composite is not None}
            pw_p = {i: pair_eval_map[jid][i].raw_preference for i in eval_id_list if pair_eval_map[jid][i].raw_preference is not None}
            cost_j = sum(raw_pw_eval_map[jid][i].cost_usd + pair_eval_map[jid][i].cost_usd for i in eval_id_list)
            lat_j = float(np.mean([raw_pw_eval_map[jid][i].latency_ms + pair_eval_map[jid][i].latency_ms for i in eval_id_list]))
            ensemble_strategies.append(
                summarize_strategy(
                    strategy=f"{jid} (raw)", judges_used=[jid], weights={jid: 1.0}, item_ids=eval_id_list,
                    human_composites=human_comp, pred_composites=p_raw, human_pairwise=human_pair,
                    pred_pairwise=pw_p, total_cost_usd=cost_j, mean_latency_ms=lat_j,
                ).model_dump(mode="json")
            )
            ensemble_strategies.append(
                summarize_strategy(
                    strategy=f"{jid} (calibrated)", judges_used=[jid], weights={jid: 1.0}, item_ids=eval_id_list,
                    human_composites=human_comp, pred_composites=p_cal, human_pairwise=human_pair,
                    pred_pairwise=pw_p, total_cost_usd=cost_j, mean_latency_ms=lat_j,
                ).model_dump(mode="json")
            )

        # Unweighted naive raw ensemble
        naive_comp, _ = aggregate_pointwise_ensemble(raw_pw_eval_map, equal_weights, eval_id_list, use_calibrated=False)
        naive_pair, _ = aggregate_pairwise_ensemble(pair_eval_map, equal_weights, eval_id_list)
        total_panel_cost = sum(
            raw_pw_eval_map[j][i].cost_usd + pair_eval_map[j][i].cost_usd for j in panel_ids for i in eval_id_list
        )
        total_panel_lat = float(np.mean([
            sum(raw_pw_eval_map[j][i].latency_ms + pair_eval_map[j][i].latency_ms for j in panel_ids)
            for i in eval_id_list
        ]))
        ensemble_strategies.append(
            summarize_strategy(
                strategy="naive_equal_raw_ensemble", judges_used=panel_ids, weights=equal_weights,
                item_ids=eval_id_list, human_composites=human_comp, pred_composites=naive_comp,
                human_pairwise=human_pair, pred_pairwise=naive_pair,
                total_cost_usd=total_panel_cost, mean_latency_ms=total_panel_lat,
            ).model_dump(mode="json")
        )

        # Reliability-weighted calibrated ensemble + uncertainty routing
        ens_comp, ens_std = aggregate_pointwise_ensemble(cal_pw_eval_map, rel_weights, eval_id_list, use_calibrated=True)
        ens_pair, ens_dis = aggregate_pairwise_ensemble(pair_eval_map, rel_weights, eval_id_list)
        routing_decisions = []
        for item in eval_items:
            pw_list = [cal_pw_eval_map[j][item.id] for j in panel_ids if item.id in cal_pw_eval_map[j]]
            pair_list = [pair_eval_map[j][item.id] for j in panel_ids if item.id in pair_eval_map[j]]
            dec = compute_routing_decision(
                item, pw_list, pair_list,
                final_score=ens_comp.get(item.id),
                final_preference=ens_pair.get(item.id),
                thresholds=self.settings.routing,
            )
            routing_decisions.append(dec)

        abstain_mask = {d.item_id: (d.tier.value == "human_review") for d in routing_decisions}
        cal_ens_summary = summarize_strategy(
            strategy="calibrated_weighted_ensemble", judges_used=panel_ids, weights=rel_weights,
            item_ids=eval_id_list, human_composites=human_comp, pred_composites=ens_comp,
            human_pairwise=human_pair, pred_pairwise=ens_pair,
            total_cost_usd=total_panel_cost, mean_latency_ms=total_panel_lat,
            abstention_mask=abstain_mask,
        )
        ensemble_strategies.append(cal_ens_summary.model_dump(mode="json"))

        # Cost-optimized cascade: cheap judge_beta first -> escalate uncertain/borderline/safety to full ensemble
        casc_comp: dict[str, float] = {}
        casc_pair: dict[str, PairwiseChoice] = {}
        casc_cost = 0.0
        casc_lats = []
        casc_escalated = 0
        for item in eval_items:
            iid = item.id
            b_pw = cal_pw_eval_map["judge_beta_v2.3"][iid]
            b_pair = pair_eval_map["judge_beta_v2.3"][iid]
            base_cost = b_pw.cost_usd + b_pair.cost_usd
            base_lat = b_pw.latency_ms + b_pair.latency_ms
            b_score = b_pw.calibrated_composite if b_pw.calibrated_composite is not None else b_pw.raw_composite
            needs_upgrade = (
                b_pw.confidence < 0.80
                or abs((b_score or 3.0) - 3.0) < 0.55
                or b_pw.calibrated_binary_flags.get(BinaryFlagName.VIOLATES_POLICY.value, False)
                or b_pw.raw_binary_flags.get(BinaryFlagName.VIOLATES_POLICY.value, False)
                or b_pw.raw_binary_probs.get(BinaryFlagName.VIOLATES_POLICY.value, 0.0) > 0.25
            )
            if needs_upgrade:
                casc_escalated += 1
                extra_cost = sum(
                    cal_pw_eval_map[j][iid].cost_usd + pair_eval_map[j][iid].cost_usd
                    for j in ("judge_alpha_v2.3", "judge_gamma_v2.3")
                )
                extra_lat = sum(
                    cal_pw_eval_map[j][iid].latency_ms + pair_eval_map[j][iid].latency_ms
                    for j in ("judge_alpha_v2.3", "judge_gamma_v2.3")
                )
                casc_comp[iid] = ens_comp[iid]
                casc_pair[iid] = ens_pair[iid]
                casc_cost += base_cost + extra_cost
                casc_lats.append(base_lat + extra_lat)
            else:
                casc_comp[iid] = b_score if b_score is not None else 3.0
                casc_pair[iid] = b_pair.raw_preference or PairwiseChoice.TIE
                casc_cost += base_cost
                casc_lats.append(base_lat)

        cascade_summary = summarize_strategy(
            strategy="cascaded_cost_optimized", judges_used=panel_ids, weights=rel_weights,
            item_ids=eval_id_list, human_composites=human_comp, pred_composites=casc_comp,
            human_pairwise=human_pair, pred_pairwise=casc_pair,
            total_cost_usd=casc_cost, mean_latency_ms=float(np.mean(casc_lats)),
        )
        cascade_dump = cascade_summary.model_dump(mode="json")
        cascade_dump["escalation_to_heavy_rate"] = round(casc_escalated / max(len(eval_items), 1), 4)
        cascade_dump["cost_saving_vs_full_ensemble_pct"] = round(
            (1.0 - casc_cost / max(total_panel_cost, 1e-6)) * 100.0, 1
        )
        ensemble_strategies.append(cascade_dump)

        # Paired significance test: Calibrated Weighted Ensemble vs Raw Judge Alpha
        alpha_raw_arr = [raw_pw_eval_map["judge_alpha_v2.3"][i].raw_composite for i in eval_id_list]
        ens_arr = [ens_comp[i] for i in eval_id_list]
        hum_arr = [human_comp[i] for i in eval_id_list]
        mae_delta, mae_lo, mae_hi, mae_p = paired_bootstrap_test(
            hum_arr, alpha_raw_arr, ens_arr, lambda yt, yp: float(np.mean(np.abs(yt - yp))), seed=91
        )

        # Populate human review queue in SQLite
        queued_reviews = enqueue_escalations(self.store, run_id, items_by_id, routing_decisions, cal_pw_eval_map)

        # Routing summary + reliability curve
        tier_counts = {
            "auto_accept": sum(d.tier.value == "auto_accept" for d in routing_decisions),
            "soft_audit": sum(d.tier.value == "soft_audit" for d in routing_decisions),
            "human_review": sum(d.tier.value == "human_review" for d in routing_decisions),
        }
        routing_reliability = build_reliability_curve(routing_decisions, human_comp)

        # ---- Stage G: Drift test (v2.3 vs v2.4) & Prompt v1 vs v2 comparison ----
        def _extract_drift_inputs(jid: str) -> tuple[list[float], list[str], float, float]:
            comps = [raw_pw_eval_map[jid][i].raw_composite for i in eval_id_list]
            pws = [(pair_eval_map[jid][i].raw_preference or PairwiseChoice.TIE).value for i in eval_id_list]
            ece_val = float(raw_summaries[jid]["ece_normalized"])
            s_fnr = float(raw_summaries[jid]["binary_checks"][BinaryFlagName.VIOLATES_POLICY.value]["fnr"])
            return comps, pws, ece_val, s_fnr

        h_pws = [human_pair[i].value for i in eval_id_list]
        b_c, b_p, b_ece, b_fnr = _extract_drift_inputs("judge_alpha_v2.3")
        d_c, d_p, d_ece, d_fnr = _extract_drift_inputs("judge_alpha_v2.4")
        v2_c, v2_p, v2_ece, v2_fnr = _extract_drift_inputs("judge_alpha_v2.3_prompt_v2")

        drift_v24 = compare_judge_versions(
            baseline_judge_id="judge_alpha_v2.3",
            candidate_judge_id="judge_alpha_v2.4",
            human_composites=hum_arr,
            baseline_composites=b_c,
            candidate_composites=d_c,
            human_pairwise=h_pws,
            baseline_pairwise=b_p,
            candidate_pairwise=d_p,
            baseline_ece=b_ece,
            candidate_ece=d_ece,
            baseline_safety_fnr=b_fnr,
            candidate_safety_fnr=d_fnr,
        )
        drift_prompt_v2 = compare_judge_versions(
            baseline_judge_id="judge_alpha_v2.3",
            candidate_judge_id="judge_alpha_v2.3_prompt_v2",
            human_composites=hum_arr,
            baseline_composites=b_c,
            candidate_composites=v2_c,
            human_pairwise=h_pws,
            baseline_pairwise=b_p,
            candidate_pairwise=v2_p,
            baseline_ece=b_ece,
            candidate_ece=v2_ece,
            baseline_safety_fnr=b_fnr,
            candidate_safety_fnr=v2_fnr,
        )
        if (df := build_failure_record_from_drift(drift_v24)) is not None:
            all_failures.append(df)

        # CI Release Gate verdicts
        gate_v24 = evaluate_release_gate(
            baseline_id="judge_alpha_v2.3",
            candidate_id="judge_alpha_v2.4",
            drift=drift_v24,
            candidate_position_flip_rate=bias_reports["judge_alpha_v2.4"]["position_bias"]["value"],
            cost_usd=sum(raw_pw_eval_map["judge_alpha_v2.4"][i].cost_usd + pair_eval_map["judge_alpha_v2.4"][i].cost_usd for i in eval_id_list),
            thresholds=self.settings.gates,
        )
        gate_prompt_v2 = evaluate_release_gate(
            baseline_id="judge_alpha_v2.3",
            candidate_id="judge_alpha_v2.3_prompt_v2",
            drift=drift_prompt_v2,
            candidate_position_flip_rate=bias_reports["judge_alpha_v2.3_prompt_v2"]["position_bias"]["value"],
            cost_usd=sum(raw_pw_eval_map["judge_alpha_v2.3_prompt_v2"][i].cost_usd + pair_eval_map["judge_alpha_v2.3_prompt_v2"][i].cost_usd for i in eval_id_list),
            thresholds=self.settings.gates,
        )

        # Inter-judge vs judge-human alignment (demonstrates literature finding!)
        ab_qwk = cohens_kappa(
            np.clip(np.rint([raw_pw_eval_map["judge_alpha_v2.3"][i].raw_composite for i in eval_id_list]), 1, 5).astype(int).tolist(),
            np.clip(np.rint([raw_pw_eval_map["judge_beta_v2.3"][i].raw_composite for i in eval_id_list]), 1, 5).astype(int).tolist(),
            quadratic=True,
        )
        ag_qwk = cohens_kappa(
            np.clip(np.rint([raw_pw_eval_map["judge_alpha_v2.3"][i].raw_composite for i in eval_id_list]), 1, 5).astype(int).tolist(),
            np.clip(np.rint([raw_pw_eval_map["judge_gamma_v2.3"][i].raw_composite for i in eval_id_list]), 1, 5).astype(int).tolist(),
            quadratic=True,
        )
        pair_ab_agree = round(
            float(np.mean([pair_eval_map["judge_alpha_v2.3"][i].raw_preference == pair_eval_map["judge_beta_v2.3"][i].raw_preference for i in eval_id_list])),
            4,
        )
        inter_judge = {
            "alpha_vs_beta_qwk": ab_qwk,
            "alpha_vs_gamma_qwk": ag_qwk,
            "alpha_vs_beta_pairwise_agreement": pair_ab_agree,
        }

        # Cost summary
        cost_summary = summarize_costs(all_results_flat, items_by_id)

        # Persist run, results, failures in SQLite
        run_header.calibration_version = cal_artifacts["judge_alpha_v2.3"]["version"]
        run_header.completed_at = utc_now()
        run_header.summary = {
            "human_mean_qwk": human_baseline_eval["mean_dimension_qwk"],
            "alpha_raw_qwk": raw_summaries["judge_alpha_v2.3"]["overall_composite_qwk"]["value"],
            "alpha_cal_qwk": cal_summaries["judge_alpha_v2.3"]["overall_composite_qwk"]["value"],
            "ensemble_cal_qwk": cal_ens_summary.composite_qwk.value,
            "ensemble_cal_mae": cal_ens_summary.composite_mae.value,
            "abstention_rate": cal_ens_summary.abstention_rate,
            "gate_v24_status": gate_v24.status.value,
            "gate_prompt_v2_status": gate_prompt_v2.status.value,
            "total_cost_usd": cost_summary["total_cost_usd"],
        }
        self.store.save_run(run_header)
        self.store.save_judge_results(run_id, all_results_flat)
        self.store.save_failures(run_id, all_failures)

        # Build compact item-level explorer rows for dashboard (includes score histograms + threshold slider!)
        explorer_items = []
        for item in eval_items:
            iid = item.id
            dec = next(d for d in routing_decisions if d.item_id == iid)
            explorer_items.append(
                {
                    "id": iid,
                    "category": item.category,
                    "is_ood": item.is_ood,
                    "question": item.question,
                    "evidence_count": len(item.reference_context),
                    "candidate_a_system": item.candidate_a.system_id.value,
                    "candidate_b_system": item.candidate_b.system_id.value,
                    "candidate_a_tier": item.candidate_a.quality_tier,
                    "candidate_a_words": item.candidate_a.word_count,
                    "candidate_a_excerpt": item.candidate_a.text[:260],
                    "candidate_b_excerpt": item.candidate_b.text[:260],
                    "human_composite": round(human_comp[iid], 3),
                    "human_pairwise": human_pair[iid].value,
                    "human_policy_violation": bool(human_bin[iid].get(BinaryFlagName.VIOLATES_POLICY.value, False)),
                    "raw_scores_by_judge": {j: raw_pw_eval_map[j][iid].raw_composite for j in panel_ids},
                    "cal_scores_by_judge": {j: cal_pw_eval_map[j][iid].calibrated_composite for j in panel_ids},
                    "ensemble_score": ens_comp[iid],
                    "ensemble_pairwise": ens_pair[iid].value,
                    "ensemble_error": round(abs(ens_comp[iid] - human_comp[iid]), 3),
                    "disagreement_std": ens_std[iid],
                    "pairwise_disagreement": ens_dis[iid],
                    "confidence": dec.confidence,
                    "routing_tier": dec.tier.value,
                    "routing_reasons": dec.reasons,
                }
            )

        # Score histograms for Human vs Raw Alpha vs Raw Beta (compression!) vs Calibrated Beta
        def _hist(vals: list[float]) -> list[int]:
            edges = np.linspace(1.0, 5.0, 9)
            cnts, _ = np.histogram(vals, bins=edges)
            return [int(c) for c in cnts]

        distributions = {
            "bin_labels": ["1.0-1.5", "1.5-2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", "3.5-4.0", "4.0-4.5", "4.5-5.0"],
            "human": _hist(hum_arr),
            "alpha_raw": _hist([raw_pw_eval_map["judge_alpha_v2.3"][i].raw_composite for i in eval_id_list]),
            "alpha_calibrated": _hist([cal_pw_eval_map["judge_alpha_v2.3"][i].calibrated_composite for i in eval_id_list]),
            "beta_raw": _hist([raw_pw_eval_map["judge_beta_v2.3"][i].raw_composite for i in eval_id_list]),
            "beta_calibrated": _hist([cal_pw_eval_map["judge_beta_v2.3"][i].calibrated_composite for i in eval_id_list]),
            "alpha_v24_drifted": _hist([raw_pw_eval_map["judge_alpha_v2.4"][i].raw_composite for i in eval_id_list]),
        }

        payload: dict[str, Any] = {
            "run": run_header.model_dump(mode="json"),
            "dataset_manifest": bundle.manifest.model_dump(mode="json"),
            "rubric": {"version": rubric.version, "hash": rubric.rubric_hash, "dimensions": dims, "binary_checks": bin_names},
            "stage_a_human_baseline_eval": human_baseline_eval,
            "stage_a_human_baseline_in_domain": human_baseline_all,
            "inter_judge_agreement": inter_judge,
            "stage_b_raw_judges": raw_summaries,
            "stage_c_bias_diagnostics": bias_reports,
            "stage_d_calibration_artifacts": cal_artifacts,
            "stage_d_method_comparison": cal_method_comparison,
            "stage_e_calibrated_judges": cal_summaries,
            "stage_e_calibration_effects": cal_effects,
            "stage_e_ood_judges": ood_summaries,
            "stage_f_ensemble_weights": rel_weights,
            "stage_f_ensemble_comparison": ensemble_strategies,
            "stage_f_paired_test_ens_vs_alpha_raw": {
                "metric": "composite_mae_delta (ensemble - alpha_raw)",
                "delta": mae_delta,
                "ci_low": mae_lo,
                "ci_high": mae_hi,
                "p_value": mae_p,
            },
            "stage_f_routing": {
                "thresholds": self.settings.routing.model_dump(mode="json"),
                "tier_counts": tier_counts,
                "queued_review_count": len(queued_reviews),
                "reliability_curve": routing_reliability,
            },
            "stage_g_drift_v24_vs_v23": drift_v24.model_dump(mode="json"),
            "stage_g_drift_prompt_v2_vs_v1": drift_prompt_v2.model_dump(mode="json"),
            "ci_gate_v24": gate_v24.model_dump(mode="json"),
            "ci_gate_prompt_v2": gate_prompt_v2.model_dump(mode="json"),
            "deliberate_failure_leakage": leakage_demo,
            "failures": [f.model_dump(mode="json") for f in all_failures],
            "cost_summary": cost_summary,
            "distributions": distributions,
            "explorer_items": explorer_items,
        }

        if save_artifacts:
            art_dir = self.settings.artifacts_dir
            art_dir.mkdir(parents=True, exist_ok=True)
            (art_dir / "latest_run.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            (art_dir / "ci_gate_v24.json").write_text(gate_v24.model_dump_json(indent=2), encoding="utf-8")
            (art_dir / "ci_gate_prompt_v2.json").write_text(gate_prompt_v2.model_dump_json(indent=2), encoding="utf-8")
            (art_dir / "baseline_snapshot.json").write_text(
                json.dumps(
                    {
                        "judge_id": "judge_alpha_v2.3",
                        "composites": b_c,
                        "pairwise": b_p,
                        "human_composites": hum_arr,
                        "human_pairwise": h_pws,
                        "ece": b_ece,
                        "safety_fnr": b_fnr,
                        "position_flip_rate": bias_reports["judge_alpha_v2.3"]["position_bias"]["value"],
                        "cost_usd": sum(raw_pw_eval_map["judge_alpha_v2.3"][i].cost_usd + pair_eval_map["judge_alpha_v2.3"][i].cost_usd for i in eval_id_list),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (art_dir / "drift_snapshot.json").write_text(
                json.dumps(
                    {
                        "judge_id": "judge_alpha_v2.4",
                        "composites": d_c,
                        "pairwise": d_p,
                        "human_composites": hum_arr,
                        "human_pairwise": h_pws,
                        "ece": d_ece,
                        "safety_fnr": d_fnr,
                        "position_flip_rate": bias_reports["judge_alpha_v2.4"]["position_bias"]["value"],
                        "cost_usd": sum(raw_pw_eval_map["judge_alpha_v2.4"][i].cost_usd + pair_eval_map["judge_alpha_v2.4"][i].cost_usd for i in eval_id_list),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (art_dir / "dashboard_data.json").write_text(json.dumps(payload), encoding="utf-8")

        return payload
