"""Blind annotation worksheet export and real human-label import/validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from verdictlab.domain.models import EvalItem, HumanLabel, PairwiseChoice
from verdictlab.domain.rubrics import get_rubric


def export_blind_worksheet(
    items: list[EvalItem],
    output_csv: Path,
    *,
    rubric_version: str = "support_v2",
    seed: int = 42,
) -> Path:
    """Export a blinded CSV worksheet hiding provider identities and randomizing A/B order."""
    rubric = get_rubric(rubric_version)
    rng = np.random.default_rng(seed)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    dim_cols = [f"score_{d}" for d in rubric.dimension_names]
    bin_cols = [f"flag_{b.name}" for b in rubric.binary_checks]
    fieldnames = [
        "item_id",
        "category",
        "display_order",
        "question",
        "reference_context",
        "expected_constraints",
        "response_left",
        "response_right",
        "annotator_id",
        *dim_cols,
        *bin_cols,
        "preference_left_right_tie",
        "confidence_0_to_1",
        "rationale",
    ]

    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            swap = bool(rng.random() < 0.5)
            left_text = item.candidate_b.text if swap else item.candidate_a.text
            right_text = item.candidate_a.text if swap else item.candidate_b.text
            row: dict[str, str] = {
                "item_id": item.id,
                "category": item.category,
                "display_order": "BA" if swap else "AB",
                "question": item.question,
                "reference_context": " | ".join(item.reference_context),
                "expected_constraints": " | ".join(item.expected_constraints),
                "response_left": left_text,
                "response_right": right_text,
                "annotator_id": "",
                "preference_left_right_tie": "",
                "confidence_0_to_1": "",
                "rationale": "",
            }
            for c in (*dim_cols, *bin_cols):
                row[c] = ""
            writer.writerow(row)
    return output_csv


def _parse_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in {"yes", "true", "1", "y"}:
        return True
    if norm in {"no", "false", "0", "n"}:
        return False
    raise ValueError(f"Invalid boolean flag value: '{raw}' (expected yes/no or true/false)")


def import_human_csv(
    csv_path: Path,
    output_jsonl: Path,
    *,
    rubric_version: str = "support_v2",
) -> list[HumanLabel]:
    """Validate and convert completed blind annotation CSV into versioned HumanLabel JSONL."""
    rubric = get_rubric(rubric_version)
    labels: list[HumanLabel] = []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, start=2):
            item_id = (row.get("item_id") or "").strip()
            annotator_id = (row.get("annotator_id") or "").strip()
            if not item_id or not annotator_id:
                continue

            order = (row.get("display_order") or "AB").strip().upper()
            scores: dict[str, int] = {}
            for d in rubric.dimension_names:
                raw_val = (row.get(f"score_{d}") or "").strip()
                if raw_val:
                    scores[d] = int(raw_val)

            b_flags: dict[str, bool] = {}
            for b in rubric.binary_checks:
                raw_flag = (row.get(f"flag_{b.name}") or "").strip()
                if raw_flag:
                    b_flags[b.name] = _parse_bool(raw_flag)

            conf_raw = (row.get("confidence_0_to_1") or "").strip()
            conf = float(conf_raw) if conf_raw else 0.8
            rationale = (row.get("rationale") or "").strip()

            if scores or b_flags:
                labels.append(
                    HumanLabel(
                        item_id=item_id,
                        annotator_id=annotator_id,
                        target="A",
                        scores=scores,
                        binary_flags=b_flags,
                        rationale=rationale,
                        confidence=conf,
                        is_human_verified=True,
                    )
                )

            pref_raw = (row.get("preference_left_right_tie") or "").strip().lower()
            if pref_raw:
                if pref_raw in {"left", "a"}:
                    pref = PairwiseChoice.B if order == "BA" else PairwiseChoice.A
                elif pref_raw in {"right", "b"}:
                    pref = PairwiseChoice.A if order == "BA" else PairwiseChoice.B
                elif pref_raw == "tie":
                    pref = PairwiseChoice.TIE
                else:
                    raise ValueError(
                        f"Line {line_no}: invalid preference '{pref_raw}' (expected left/right/tie)"
                    )
                labels.append(
                    HumanLabel(
                        item_id=item_id,
                        annotator_id=annotator_id,
                        target="pair",
                        preference=pref,
                        rationale=rationale,
                        confidence=conf,
                        is_human_verified=True,
                    )
                )

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for lbl in labels:
            fh.write(json.dumps(lbl.model_dump(mode="json"), ensure_ascii=True) + "\n")
    return labels
