"""Experiment 1: Pairwise position-reversal bias across all configured judges."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.bias import test_position_bias
from verdictlab.datasets import load_dataset_bundle
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs


def main() -> None:
    bundle = load_dataset_bundle(ROOT / "data")
    rubric = get_rubric("support_v2")
    cache = DiskJudgeCache(ROOT / "artifacts" / "cache")
    results = {}
    for jid, cfg in default_simulated_configs().items():
        adapter = build_judge_adapter(cfg, cache=cache)
        res = test_position_bias(adapter, bundle.evaluation_items, rubric)
        results[jid] = res.model_dump(mode="json")
        print(
            f"[{jid}] flip_rate={res.value:.4f} CI=[{res.ci_low:.4f},{res.ci_high:.4f}] "
            f"slot_A={res.details['slot_a_win_share']:.3f} detected={res.detected}"
        )
    out = ROOT / "artifacts" / "exp_position_bias.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
