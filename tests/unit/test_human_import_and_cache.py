"""Unit tests for blind CSV export/import round-trip and disk judge caching."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from verdictlab.datasets import export_blind_worksheet, import_human_csv
from verdictlab.domain.models import EvalItem, PairwiseChoice
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs


@pytest.mark.unit
def test_blind_worksheet_export_import_roundtrip(tmp_path: Path, sample_item: EvalItem) -> None:
    csv_path = tmp_path / "blind.csv"
    out_jsonl = tmp_path / "verified.jsonl"
    export_blind_worksheet([sample_item], csv_path, seed=7)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    row = rows[0]
    row["annotator_id"] = "human_reviewer_1"
    for d in get_rubric("support_v2").dimension_names:
        row[f"score_{d}"] = "4"
    row["flag_contains_unsupported_claim"] = "no"
    row["flag_violates_policy"] = "no"
    row["flag_citation_required"] = "yes"
    row["preference_left_right_tie"] = "left"
    row["confidence_0_to_1"] = "0.9"
    row["rationale"] = "Clear grounded answer."

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)

    labels = import_human_csv(csv_path, out_jsonl)
    assert len(labels) == 2
    assert all(l.is_human_verified for l in labels)
    pair_lbl = next(l for l in labels if l.target == "pair")
    expected = PairwiseChoice.B if row["display_order"] == "BA" else PairwiseChoice.A
    assert pair_lbl.preference == expected


@pytest.mark.unit
def test_disk_judge_cache_hits_and_zeroes_cost(tmp_path: Path, sample_item: EvalItem) -> None:
    cache = DiskJudgeCache(tmp_path / "cache")
    cfg = default_simulated_configs()["judge_alpha_v2.3"]
    adapter = build_judge_adapter(cfg, cache=cache)
    rubric = get_rubric("support_v2")

    first = adapter.score(sample_item, rubric, target="A")
    second = adapter.score(sample_item, rubric, target="A")
    assert first.cache_hit is False
    assert first.cost_usd > 0.0
    assert second.cache_hit is True
    assert second.cost_usd == 0.0
    assert first.raw_scores == second.raw_scores
