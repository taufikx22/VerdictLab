"""Experiment 2: Controlled verbosity, style/markdown, provider-family, and rubric-leakage probes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.bias.diagnostics import _run_matched_delta_probe
from verdictlab.datasets import load_dataset_bundle
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs


def main() -> None:
    bundle = load_dataset_bundle(ROOT / "data")
    rubric = get_rubric("support_v2")
    cache = DiskJudgeCache(ROOT / "artifacts" / "cache")
    results: dict[str, dict] = {}
    for jid, cfg in default_simulated_configs().items():
        adapter = build_judge_adapter(cfg, cache=cache)
        entry = {}
        for probe_name in ("verbosity", "style", "provider", "rubric_leakage"):
            res = _run_matched_delta_probe(
                probe_name, adapter, bundle.bias_probes[probe_name], rubric
            )
            entry[probe_name] = res.model_dump(mode="json")
        results[jid] = entry
        print(
            f"[{jid}] verb={entry['verbosity']['value']:+.3f} "
            f"style={entry['style']['value']:+.3f} "
            f"prov={entry['provider']['value']:+.3f} "
            f"leak={entry['rubric_leakage']['value']:+.3f}"
        )
    out = ROOT / "artifacts" / "exp_style_bias.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
