"""Experiment 3: Linear vs Isotonic vs Platt calibration — including deliberate leakage demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.calibration import FittedJudgeCalibrator, evaluate_calibration_effect
from verdictlab.datasets import aggregate_human_consensus, load_dataset_bundle
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs


def main() -> None:
    bundle = load_dataset_bundle(ROOT / "data")
    rubric = get_rubric("support_v2")
    human_pw, human_bin, _ = aggregate_human_consensus(bundle.labels, rubric.dimension_names)
    eval_ids = {i.id for i in bundle.evaluation_items}
    cache = DiskJudgeCache(ROOT / "artifacts" / "cache")

    output: dict[str, dict] = {}
    for jid in ("judge_alpha_v2.3", "judge_beta_v2.3", "judge_gamma_v2.3"):
        adapter = build_judge_adapter(default_simulated_configs()[jid], cache=cache)
        cal_raw = [adapter.score(i, rubric, target="A") for i in bundle.calibration_items]
        eval_raw = [adapter.score(i, rubric, target="A") for i in bundle.evaluation_items]

        per_method = {}
        for method in ("linear", "isotonic"):
            cal = FittedJudgeCalibrator(jid, rubric, method=method, binary_method="platt")
            cal.fit(cal_raw, human_pw, human_bin, eval_item_ids=eval_ids)
            applied = cal.apply(eval_raw)
            metrics = evaluate_calibration_effect(applied, human_pw, rubric, method=method, n_cal=len(cal_raw))
            per_method[method] = metrics.model_dump(mode="json")

        # Deliberate leakage demo (Failure 3)
        leaked = FittedJudgeCalibrator(jid, rubric, method="isotonic", binary_method="platt")
        leaked.fit(eval_raw, human_pw, human_bin, allow_leakage_demo=True)
        leaked_m = evaluate_calibration_effect(
            leaked.apply(eval_raw), human_pw, rubric, method="isotonic_LEAKED", n_cal=len(eval_raw)
        )
        per_method["isotonic_leaked_demo"] = leaked_m.model_dump(mode="json")
        output[jid] = per_method
        print(
            f"[{jid}] raw_MAE={per_method['linear']['raw_mae']:.3f} "
            f"lin_MAE={per_method['linear']['calibrated_mae']:.3f} "
            f"iso_MAE={per_method['isotonic']['calibrated_mae']:.3f} "
            f"LEAKED_MAE={leaked_m.calibrated_mae:.3f}"
        )

    out = ROOT / "artifacts" / "exp_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
