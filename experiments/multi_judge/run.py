"""Experiment 4: Single judge vs naive majority vs reliability-weighted calibrated ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.config import Settings
from verdictlab.datasets import load_dataset_bundle
from verdictlab.orchestrator import EvalOrchestrator


def main() -> None:
    bundle = load_dataset_bundle(ROOT / "data")
    payload = EvalOrchestrator(Settings(data_dir=ROOT / "data")).run_full_pipeline(
        bundle, save_artifacts=False
    )
    out = ROOT / "artifacts" / "exp_multi_judge.json"
    data = {
        "weights": payload["stage_f_ensemble_weights"],
        "strategies": payload["stage_f_ensemble_comparison"],
        "paired_test": payload["stage_f_paired_test_ens_vs_alpha_raw"],
    }
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for s in data["strategies"]:
        print(
            f"{s['strategy']:<32} QWK={s['composite_qwk']['value']:.3f} "
            f"MAE={s['composite_mae']['value']:.3f} "
            f"cost=${s['mean_cost_per_item_usd']:.5f}/item"
        )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
