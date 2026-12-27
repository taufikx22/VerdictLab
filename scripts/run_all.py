"""Run the complete VerdictLab workflow end-to-end: generate, execute Stages A-G, report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verdictlab.config import Settings
from verdictlab.datasets import export_blind_worksheet, generate_benchmark_dataset, save_dataset_bundle
from verdictlab.orchestrator import EvalOrchestrator
from verdictlab.reporting import write_report


def main() -> None:
    data_dir = ROOT / "data"
    settings = Settings(data_dir=data_dir, artifacts_dir=ROOT / "artifacts", db_path=ROOT / "artifacts" / "verdictlab.db", cache_dir=ROOT / "artifacts" / "cache")

    print("1/4 Generating versioned enterprise support benchmark (360 in-domain + 60 OOD + bias probes)...")
    bundle = generate_benchmark_dataset(seed=20260914, items_per_category=72, ood_count=60)
    save_dataset_bundle(data_dir, bundle)
    export_blind_worksheet(
        bundle.calibration_items[:30] + bundle.evaluation_items[:30],
        data_dir / "annotations" / "blind_worksheet_template.csv",
    )
    print(f"    dataset_hash={bundle.manifest.dataset_hash}, cal={bundle.manifest.n_calibration}, eval={bundle.manifest.n_evaluation}, ood={bundle.manifest.n_ood}, labels={bundle.manifest.n_labels}")

    print("2/4 Running Stages A-G + all 5 deliberate failure exercises...")
    payload = EvalOrchestrator(settings).run_full_pipeline(
        bundle, rubric_version="support_v2", calibration_method="auto", binary_calibration="platt"
    )

    print("3/4 Writing Markdown report...")
    report_path = write_report(payload, settings.artifacts_dir / "EVAL_REPORT.md")

    print("4/4 Done!")
    for k, v in payload["run"]["summary"].items():
        print(f"    {k}: {v}")
    print(f"    report: {report_path}")
    print(f"    dashboard_data: {settings.artifacts_dir / 'dashboard_data.json'}")
    print(f"    sqlite_db: {settings.db_path}")


if __name__ == "__main__":
    main()
