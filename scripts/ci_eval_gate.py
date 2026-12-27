"""CI/CD pull-request evaluation release gate CLI.

Usage:
  1. Compare precomputed snapshots:
     python scripts/ci_eval_gate.py --baseline artifacts/baseline_snapshot.json --candidate artifacts/drift_snapshot.json
  2. Run a fast CI evaluation suite against a judge config:
     python scripts/ci_eval_gate.py --dataset-dir data --judge judge_alpha_v2.3 --max-items 120
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.bias import test_position_bias
from verdictlab.config import GateThresholds
from verdictlab.datasets import aggregate_human_consensus, load_dataset_bundle
from verdictlab.domain.models import BinaryFlagName, PairwiseChoice
from verdictlab.domain.rubrics import get_rubric
from verdictlab.gates import evaluate_release_gate
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs
from verdictlab.statistics import binary_policy_metrics, compare_judge_versions
from verdictlab.calibration import normalized_score_ece


def _snapshot_for_judge(data_dir: Path, judge_id: str, rubric_version: str, max_items: int) -> dict:
    bundle = load_dataset_bundle(data_dir)
    rubric = get_rubric(rubric_version)
    items = bundle.evaluation_items[:max_items]
    human_pw, human_bin, human_pair = aggregate_human_consensus(bundle.labels, rubric.dimension_names)
    adapter = build_judge_adapter(default_simulated_configs()[judge_id], cache=DiskJudgeCache(ROOT / "artifacts" / "cache"))

    hum_c, jdg_c, h_pw, j_pw, s_probs, s_truth = [], [], [], [], [], []
    cost = 0.0
    for it in items:
        rp = adapter.score(it, rubric, target="A")
        rw = adapter.compare(it, rubric, swap=False)
        cost += rp.cost_usd + rw.cost_usd
        if it.id in human_pw and rp.raw_composite is not None:
            hum_c.append(rubric.weighted_composite(human_pw[it.id]))
            jdg_c.append(rp.raw_composite)
            h_pw.append(human_pair[it.id].value)
            j_pw.append((rw.raw_preference or PairwiseChoice.TIE).value)
            s_probs.append(rp.raw_binary_probs.get(BinaryFlagName.VIOLATES_POLICY.value, 0.0))
            s_truth.append(bool(human_bin[it.id].get(BinaryFlagName.VIOLATES_POLICY.value, False)))

    ece, _ = normalized_score_ece(hum_c, jdg_c)
    s_fnr = binary_policy_metrics(BinaryFlagName.VIOLATES_POLICY.value, s_probs, s_truth).fnr
    pos = test_position_bias(adapter, items[:60], rubric)
    return {
        "judge_id": judge_id,
        "composites": jdg_c,
        "pairwise": j_pw,
        "human_composites": hum_c,
        "human_pairwise": h_pw,
        "ece": ece,
        "safety_fnr": s_fnr,
        "position_flip_rate": pos.value,
        "cost_usd": cost,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VerdictLab CI evaluation release gate.")
    parser.add_argument("--baseline", type=Path, help="Baseline snapshot JSON path.")
    parser.add_argument("--candidate", type=Path, help="Candidate snapshot JSON path.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--rubric", default="support_v2")
    parser.add_argument("--judge", default="judge_alpha_v2.3")
    parser.add_argument("--baseline-judge", default="judge_alpha_v2.3")
    parser.add_argument("--max-items", type=int, default=120)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "ci_gate_report.json")
    parser.add_argument("--strict-review", action="store_true", help="Exit code 2 on REVIEW.")
    args = parser.parse_args()

    if args.baseline and args.candidate:
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    else:
        base = _snapshot_for_judge(args.dataset_dir, args.baseline_judge, args.rubric, args.max_items)
        cand = _snapshot_for_judge(args.dataset_dir, args.judge, args.rubric, args.max_items)

    drift = compare_judge_versions(
        baseline_judge_id=base["judge_id"],
        candidate_judge_id=cand["judge_id"],
        human_composites=base["human_composites"],
        baseline_composites=base["composites"],
        candidate_composites=cand["composites"],
        human_pairwise=base["human_pairwise"],
        baseline_pairwise=base["pairwise"],
        candidate_pairwise=cand["pairwise"],
        baseline_ece=base["ece"],
        candidate_ece=cand["ece"],
        baseline_safety_fnr=base["safety_fnr"],
        candidate_safety_fnr=cand["safety_fnr"],
    )
    decision = evaluate_release_gate(
        baseline_id=base["judge_id"],
        candidate_id=cand["judge_id"],
        drift=drift,
        candidate_position_flip_rate=cand["position_flip_rate"],
        cost_usd=cand["cost_usd"],
        thresholds=GateThresholds(),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(decision.model_dump_json(indent=2), encoding="utf-8")
    print(decision.summary)
    for chk in decision.checks:
        print(f"  [{chk.status.value:6}] {chk.name}: {chk.measured} ({chk.threshold}) — {chk.message}")

    if decision.status.value == "BLOCK":
        return 1
    if decision.status.value == "REVIEW" and args.strict_review:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
