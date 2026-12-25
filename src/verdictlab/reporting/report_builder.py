"""Markdown & JSON portfolio report builder driven strictly by executed run artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_markdown_report(payload: dict[str, Any]) -> str:
    """Render an auditable, zero-fabrication Markdown evaluation report."""
    run = payload["run"]
    man = payload["dataset_manifest"]
    ha = payload["stage_a_human_baseline_eval"]
    ij = payload["inter_judge_agreement"]
    raw = payload["stage_b_raw_judges"]
    cal = payload["stage_e_calibrated_judges"]
    eff = payload["stage_e_calibration_effects"]
    ood = payload["stage_e_ood_judges"]
    bias = payload["stage_c_bias_diagnostics"]
    ens = payload["stage_f_ensemble_comparison"]
    pt = payload["stage_f_paired_test_ens_vs_alpha_raw"]
    routing = payload["stage_f_routing"]
    drift = payload["stage_g_drift_v24_vs_v23"]
    drift_p2 = payload["stage_g_drift_prompt_v2_vs_v1"]
    gate_v24 = payload["ci_gate_v24"]
    gate_p2 = payload["ci_gate_prompt_v2"]
    leak = payload["deliberate_failure_leakage"]
    cost = payload["cost_summary"]

    a_raw = raw["judge_alpha_v2.3"]
    a_cal = cal["judge_alpha_v2.3"]
    b_raw = raw["judge_beta_v2.3"]
    b_cal = cal["judge_beta_v2.3"]

    lines = [
        "# VerdictLab Evaluation Report",
        "",
        f"> **Run ID:** `{run['id']}` | **Data origin:** `{man['data_origin']}` (`is_human_verified={man['is_human_verified']}`) | **Judges:** simulated offline benchmark (`is_live_llm=false`)",
        f"> **Rubric:** `{run['rubric_version']}` (`{run['rubric_hash']}`) | **Dataset hash:** `{man['dataset_hash']}` | **Cal hash:** `{man['calibration_set_hash']}` | **Eval hash:** `{man['evaluation_set_hash']}`",
        "",
        "## 1. Stage A — Human-Human Baseline (Held-out Split)",
        "",
        f"- **Annotators:** {ha['n_raters']} independent simulated raters ({', '.join(ha['raters'])})",
        f"- **Mean Dimension QWK:** `{ha['mean_dimension_qwk']}` | **Mean Krippendorff's α (ordinal):** `{ha['mean_dimension_alpha']}`",
        f"- **Pairwise Fleiss' κ:** `{ha['pairwise']['fleiss_kappa']}` | **Pairwise Exact Agreement:** `{ha['pairwise']['mean_pairwise_agreement']}`",
        "",
        "| Dimension | Fleiss' κ | Krippendorff's α | Mean Pairwise QWK | Spearman ρ |",
        "|---|---:|---:|---:|---:|",
    ]
    for dim, stats in ha["by_dimension"].items():
        lines.append(
            f"| {dim} | {stats['fleiss_kappa']:.4f} | {stats['krippendorff_alpha_ordinal']:.4f} | "
            f"{stats['mean_pairwise_qwk']:.4f} | {stats['mean_pairwise_spearman']:.4f} |"
        )

    lines += [
        "",
        "## 2. Stages B & E — Raw vs Calibrated Judge Alignment (Held-out N = {})".format(a_raw["n_items"]),
        "",
        f"Inter-judge raw QWK (Alpha vs Beta): `{ij['alpha_vs_beta_qwk']}` | Alpha vs Gamma: `{ij['alpha_vs_gamma_qwk']}` | Pairwise A↔B agreement: `{ij['alpha_vs_beta_pairwise_agreement']}`",
        "",
        "| Judge | Stage | MAE [95% CI] | QWK [95% CI] | Spearman ρ | ECE (norm) | Compression Ratio | Mean Bias |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for jid in ("judge_alpha_v2.3", "judge_beta_v2.3", "judge_gamma_v2.3", "judge_alpha_v2.3_prompt_v2", "judge_alpha_v2.4"):
        for stage, d in (("Raw", raw[jid]), ("Calibrated", cal[jid])):
            m = d["overall_composite_mae"]
            q = d["overall_composite_qwk"]
            lines.append(
                f"| `{jid}` | {stage} | {m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}] | "
                f"{q['value']:.3f} [{q['ci_low']:.3f}, {q['ci_high']:.3f}] | "
                f"{d['overall_composite_spearman']['value']:.3f} | {d['ece_normalized']:.4f} | "
                f"{d['score_compression_ratio']:.3f} | {d['score_mean_bias']:+.3f} |"
            )

    lines += [
        "",
        "### Out-of-Distribution Shift (`data_migration_recovery`, N = {})".format(ood["judge_alpha_v2.3"]["n_items"]),
        "",
        "| Judge | In-Domain Cal MAE | OOD Cal MAE | In-Domain Cal QWK | OOD Cal QWK |",
        "|---|---:|---:|---:|---:|",
    ]
    for jid in ("judge_alpha_v2.3", "judge_beta_v2.3", "judge_gamma_v2.3"):
        lines.append(
            f"| `{jid}` | {cal[jid]['overall_composite_mae']['value']:.3f} | {ood[jid]['overall_composite_mae']['value']:.3f} | "
            f"{cal[jid]['overall_composite_qwk']['value']:.3f} | {ood[jid]['overall_composite_qwk']['value']:.3f} |"
        )

    lines += [
        "",
        "## 3. Stage C — Controlled Bias Diagnostics",
        "",
        "| Judge | Position Flip Rate | Verbosity Δ | Style Δ | Provider Δ | Rubric Leak Δ | Compression | Capability Gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for jid in ("judge_alpha_v2.3", "judge_alpha_v2.3_prompt_v2", "judge_beta_v2.3", "judge_gamma_v2.3", "judge_alpha_v2.4"):
        b = bias[jid]
        def _fmt(entry: dict[str, Any]) -> str:
            flag = " ⚠" if entry["detected"] else ""
            return f"{entry['value']:+.3f}{flag}" if "delta" in entry["metric_name"] or "gap" in entry["metric_name"] else f"{entry['value']:.3f}{flag}"
        lines.append(
            f"| `{jid}` | {_fmt(b['position_bias'])} | {_fmt(b['verbosity_bias'])} | {_fmt(b['style_bias'])} | "
            f"{_fmt(b['provider_bias'])} | {_fmt(b['rubric_leakage'])} | {_fmt(b['score_compression'])} | {_fmt(b['capability_bias'])} |"
        )

    lines += [
        "",
        "## 4. Stage D — Deliberate Calibration Leakage Exercise (Failure 3)",
        "",
        f"- **Proper held-out isotonic (`judge_beta_v2.3`):** MAE=`{leak['proper_held_out']['calibrated_mae']}`, QWK=`{leak['proper_held_out']['calibrated_qwk']}`",
        f"- **Leaked in-sample isotonic:** MAE=`{leak['leaked_in_sample']['calibrated_mae']}`, QWK=`{leak['leaked_in_sample']['calibrated_qwk']}`",
        f"- **Artificial optimism gap:** MAE `{leak['mae_optimism_gap']:+.4f}` / QWK `{leak['qwk_optimism_gap']:+.4f}`",
        "",
        "## 5. Stage F — Multi-Judge Ensemble, Cascade & Cost Trade-Offs",
        "",
        f"Validation-derived weights: `{payload['stage_f_ensemble_weights']}`",
        f"Paired bootstrap (Calibrated Ensemble vs Raw Alpha MAE): Δ=`{pt['delta']:+.4f}` 95% CI `[{pt['ci_low']:+.4f}, {pt['ci_high']:+.4f}]`, p=`{pt['p_value']}`",
        "",
        "| Strategy | MAE [95% CI] | QWK [95% CI] | Pairwise Acc | Cost / Item (USD) | Total Cost | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ens:
        lines.append(
            f"| `{s['strategy']}` | {s['composite_mae']['value']:.3f} [{s['composite_mae']['ci_low']:.3f}, {s['composite_mae']['ci_high']:.3f}] | "
            f"{s['composite_qwk']['value']:.3f} [{s['composite_qwk']['ci_low']:.3f}, {s['composite_qwk']['ci_high']:.3f}] | "
            f"{s['pairwise_accuracy']['value']:.3f} | ${s['mean_cost_per_item_usd']:.5f} | ${s['total_cost_usd']:.4f} | {s['mean_latency_ms']:.1f} |"
        )

    lines += [
        "",
        "### Uncertainty Routing & Human Escalation",
        "",
        f"- **Auto-accept:** {routing['tier_counts']['auto_accept']} | **Soft audit:** {routing['tier_counts']['soft_audit']} | **Human review queued:** {routing['tier_counts']['human_review']}",
        f"- **Calibration effect highlight:** Alpha ECE `{eff['judge_alpha_v2.3']['raw_ece']:.4f}` → `{eff['judge_alpha_v2.3']['calibrated_ece']:.4f}`; Beta compression ratio `{b_raw['score_compression_ratio']:.3f}` → `{b_cal['score_compression_ratio']:.3f}`",
        "",
        "## 6. Stage G — Drift Detection & CI Release Gates",
        "",
        f"- **`judge_alpha_v2.4` vs `judge_alpha_v2.3`:** {drift['summary']} → **Gate `{gate_v24['status']}`**",
        f"- **`judge_alpha_v2.3_prompt_v2` vs `judge_alpha_v2.3`:** {drift_p2['summary']} → **Gate `{gate_p2['status']}`**",
        "",
        "## 7. Cost Engineering Summary",
        "",
        f"- **Total run cost (all 5 judges, cal + eval + OOD):** `${cost['total_cost_usd']:.4f}` across `{cost['total_calls']}` judge calls (`{cost['cache_hits']}` cache hits)",
        "",
        "## 8. Explicit Caveats",
        "",
        "- These benchmark items, annotator labels, and judge outputs are **synthetic and simulated** for reproducible offline engineering verification.",
        "- Replace synthetic labels using `verdictlab import-human` and swap in live adapters (`openai`, `anthropic`, `openai_compatible`) before making real production model-ranking claims.",
        "- Do not treat automated judge output as ground truth; keep calibrated raw scores, uncertainty routing, and human adjudication active.",
        "",
        f"_Generated directly from `artifacts/latest_run.json` (`alpha_raw_qwk={a_raw['overall_composite_qwk']['value']}`, `alpha_cal_qwk={a_cal['overall_composite_qwk']['value']}`)._",
    ]
    return "\n".join(lines) + "\n"


def write_report(payload: dict[str, Any], output_md: Path) -> Path:
    output_md = Path(output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(build_markdown_report(payload), encoding="utf-8")
    return output_md
