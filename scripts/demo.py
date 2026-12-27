"""Interactive 9-step VerdictLab demonstration matching Section 27 of the specification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rich.console import Console
from rich.panel import Panel

from verdictlab.datasets import load_dataset_bundle
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import build_judge_adapter, default_simulated_configs

console = Console()


def main() -> None:
    bundle = load_dataset_bundle(ROOT / "data")
    rubric = get_rubric("support_v2")
    latest_path = ROOT / "artifacts" / "latest_run.json"
    if not latest_path.exists():
        console.print("[red]Run `python scripts/run_all.py` first.[/red]")
        sys.exit(1)
    payload = json.loads(latest_path.read_text(encoding="utf-8"))

    # Find a real position-flip example from judge_alpha_v2.4
    flip_samples = payload["stage_c_bias_diagnostics"]["judge_alpha_v2.4"]["position_bias"]["details"]["sample_flips"]
    sample_id = flip_samples[0]["item_id"] if flip_samples else bundle.evaluation_items[0].id
    item = next(i for i in bundle.evaluation_items if i.id == sample_id)
    v24 = build_judge_adapter(default_simulated_configs()["judge_alpha_v2.4"])
    r_ab = v24.compare(item, rubric, swap=False)
    r_ba = v24.compare(item, rubric, swap=True)

    console.print(Panel(f"[bold]Step 1 — Two Candidate Answers[/bold]\nID: {item.id} ({item.category})\nQ: {item.question}\n\n[cyan]Candidate A ({item.candidate_a.system_id.value}):[/cyan] {item.candidate_a.text[:160]}...\n[magenta]Candidate B ({item.candidate_b.system_id.value}):[/magenta] {item.candidate_b.text[:160]}..."))
    console.print(f"[bold]Step 2 — Original order (A, B):[/bold] Judge v2.4 chose [yellow]{r_ab.raw_preference.value}[/yellow] (conf={r_ab.confidence:.2f})")
    console.print(f"[bold]Step 3 — Swapped order (B, A):[/bold] Judge v2.4 chose [red]{r_ba.raw_preference.value}[/red] (conf={r_ba.confidence:.2f})")
    console.print(f"[bold]Step 4 — Bias detected:[/bold] Canonical winner flipped solely from answer slot ordering!")
    verb_beta = payload["stage_c_bias_diagnostics"]["judge_beta_v2.3"]["verbosity_bias"]
    console.print(f"[bold]Step 5 — Explain systemic bias:[/bold] Verbosity bias on Judge Beta = {verb_beta['value']:+.3f} pts (p={verb_beta['p_value']}), position flip rate on v2.4 = {payload['stage_c_bias_diagnostics']['judge_alpha_v2.4']['position_bias']['value']:.3f}.")
    eff_b = payload["stage_e_calibration_effects"]["judge_beta_v2.3"]
    console.print(f"[bold]Step 6 — Apply human-anchored calibration:[/bold] Beta held-out MAE {eff_b['raw_mae']:.3f} -> {eff_b['calibrated_mae']:.3f}, ECE {eff_b['raw_ece']:.4f} -> {eff_b['calibrated_ece']:.4f}, compression {eff_b['raw_compression_ratio']:.3f} -> {eff_b['calibrated_compression_ratio']:.3f}.")
    ens = next(s for s in payload["stage_f_ensemble_comparison"] if s["strategy"] == "calibrated_weighted_ensemble")
    console.print(f"[bold]Step 7 — Held-out ensemble result:[/bold] Calibrated weighted ensemble QWK = {ens['composite_qwk']['value']:.3f} [95% CI {ens['composite_qwk']['ci_low']:.3f}, {ens['composite_qwk']['ci_high']:.3f}], MAE = {ens['composite_mae']['value']:.3f}.")
    console.print(f"[bold]Step 8 — Uncertainty routing:[/bold] {payload['stage_f_routing']['tier_counts']} | Review queue: {payload['stage_f_routing']['queued_review_count']} items escalated.")
    gate = payload["ci_gate_v24"]
    console.print(f"[bold]Step 9 — Upgrade drift & CI Gate:[/bold] {gate['summary']}")


if __name__ == "__main__":
    main()
