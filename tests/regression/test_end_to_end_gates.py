"""Regression tests verifying benchmark determinism, bias detection, and CI gate blocking."""

from __future__ import annotations

from pathlib import Path

import pytest

from verdictlab.config import Settings
from verdictlab.datasets import generate_benchmark_dataset, save_dataset_bundle
from verdictlab.domain.results import GateStatus
from verdictlab.orchestrator import EvalOrchestrator


@pytest.mark.regression
def test_dataset_generation_is_deterministic() -> None:
    b1 = generate_benchmark_dataset(seed=20260914, items_per_category=10, ood_count=6)
    b2 = generate_benchmark_dataset(seed=20260914, items_per_category=10, ood_count=6)
    assert b1.manifest.dataset_hash == b2.manifest.dataset_hash
    assert b1.manifest.calibration_set_hash == b2.manifest.calibration_set_hash
    assert b1.manifest.evaluation_set_hash == b2.manifest.evaluation_set_hash


@pytest.mark.regression
def test_end_to_end_pipeline_detects_biases_and_blocks_drifted_judge(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    bundle = generate_benchmark_dataset(seed=20260914, items_per_category=24, ood_count=12)
    save_dataset_bundle(data_dir, bundle)

    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        db_path=art_dir / "verdictlab.db",
        cache_dir=art_dir / "cache",
    )
    payload = EvalOrchestrator(settings).run_full_pipeline(bundle)

    # Disjointness & metadata
    assert payload["dataset_manifest"]["data_origin"] == "synthetic_controlled_benchmark"
    assert payload["dataset_manifest"]["is_human_verified"] is False

    # Judge Beta exhibits real measurable verbosity bias and score compression
    beta_bias = payload["stage_c_bias_diagnostics"]["judge_beta_v2.3"]
    assert beta_bias["verbosity_bias"]["detected"] is True
    assert beta_bias["verbosity_bias"]["value"] > 0.25
    assert beta_bias["score_compression"]["detected"] is True

    # Calibration improves Beta MAE on held-out split
    beta_eff = payload["stage_e_calibration_effects"]["judge_beta_v2.3"]
    assert beta_eff["calibrated_mae"] < beta_eff["raw_mae"]

    # Deliberate Failure 3 leakage shows optimism gap
    assert payload["deliberate_failure_leakage"]["mae_optimism_gap"] > 0.0

    # Drifted v2.4 triggers DRIFT DETECTED and CI Gate BLOCK
    assert payload["stage_g_drift_v24_vs_v23"]["drift_detected"] is True
    assert payload["ci_gate_v24"]["status"] == GateStatus.BLOCK.value


@pytest.mark.regression
def test_load_dataset_bundle_verifies_ood_hash(tmp_path: Path) -> None:
    import json
    from verdictlab.datasets import load_dataset_bundle

    data_dir = tmp_path / "data"
    bundle = generate_benchmark_dataset(seed=13, items_per_category=4, ood_count=4)
    save_dataset_bundle(data_dir, bundle)
    assert load_dataset_bundle(data_dir).manifest.ood_set_hash == bundle.manifest.ood_set_hash

    # Corrupt ood_set_hash in manifest and confirm loader rejects it
    manifest_path = data_dir / "raw" / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["ood_set_hash"] = "0000000000000000"
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="OOD set hash mismatch"):
        load_dataset_bundle(data_dir)
