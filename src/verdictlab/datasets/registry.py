"""Dataset registry, manifest versioning, stratified splitting, and leakage checks."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from verdictlab.domain.models import EvalItem, HumanLabel, PairwiseChoice
from verdictlab.versioning import content_hash, hash_collection


class LeakageError(RuntimeError):
    """Raised when calibration and evaluation sets share overlapping item IDs."""


class DatasetManifest(BaseModel):
    dataset_version: str
    data_origin: str
    is_human_verified: bool
    n_total: int
    n_calibration: int
    n_evaluation: int
    n_ood: int
    n_labels: int
    dataset_hash: str
    calibration_set_hash: str
    evaluation_set_hash: str
    ood_set_hash: str
    categories: dict[str, int]
    created_at: str


class DatasetBundle(BaseModel):
    manifest: DatasetManifest
    items: list[EvalItem]
    labels: list[HumanLabel]
    bias_probes: dict[str, list[EvalItem]]

    @property
    def calibration_items(self) -> list[EvalItem]:
        return [i for i in self.items if i.split == "calibration"]

    @property
    def evaluation_items(self) -> list[EvalItem]:
        return [i for i in self.items if i.split == "evaluation"]

    @property
    def ood_items(self) -> list[EvalItem]:
        return [i for i in self.items if i.split == "ood"]

    def items_by_id(self) -> dict[str, EvalItem]:
        return {i.id: i for i in self.items}

    def verify_disjoint_splits(self) -> None:
        cal_ids = {i.id for i in self.calibration_items}
        eval_ids = {i.id for i in self.evaluation_items}
        ood_ids = {i.id for i in self.ood_items}
        overlap_ce = cal_ids & eval_ids
        overlap_co = cal_ids & ood_ids
        overlap_eo = eval_ids & ood_ids
        if overlap_ce or overlap_co or overlap_eo:
            raise LeakageError(
                f"Dataset split leakage detected! cal∩eval={len(overlap_ce)}, "
                f"cal∩ood={len(overlap_co)}, eval∩ood={len(overlap_eo)}"
            )


def aggregate_human_consensus(
    labels: list[HumanLabel], dimensions: list[str]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, bool]], dict[str, PairwiseChoice]]:
    """Aggregate multiple independent rater labels into consensus targets per item.

    Returns:
        pointwise_consensus: item_id -> {dimension: mean_score}
        binary_consensus: item_id -> {check_name: majority_bool}
        pairwise_consensus: item_id -> majority PairwiseChoice (tie on split vote)
    """
    pw_bucket: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    bin_bucket: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    pair_bucket: dict[str, list[PairwiseChoice]] = defaultdict(list)

    for lbl in labels:
        if lbl.target == "A" and lbl.scores:
            for dim in dimensions:
                if dim in lbl.scores:
                    pw_bucket[lbl.item_id][dim].append(lbl.scores[dim])
        if lbl.target == "A" and lbl.binary_flags:
            for flag, val in lbl.binary_flags.items():
                bin_bucket[lbl.item_id][flag].append(bool(val))
        if lbl.target == "pair" and lbl.preference is not None:
            pair_bucket[lbl.item_id].append(lbl.preference)

    pw_cons: dict[str, dict[str, float]] = {}
    for item_id, dims in pw_bucket.items():
        pw_cons[item_id] = {d: round(sum(vs) / len(vs), 4) for d, vs in dims.items()}

    bin_cons: dict[str, dict[str, bool]] = {}
    for item_id, flags in bin_bucket.items():
        bin_cons[item_id] = {f: (sum(vs) * 2 >= len(vs)) for f, vs in flags.items()}

    pair_cons: dict[str, PairwiseChoice] = {}
    for item_id, votes in pair_bucket.items():
        counts = {
            PairwiseChoice.A: sum(v == PairwiseChoice.A for v in votes),
            PairwiseChoice.B: sum(v == PairwiseChoice.B for v in votes),
            PairwiseChoice.TIE: sum(v == PairwiseChoice.TIE for v in votes),
        }
        top_count = max(counts.values())
        winners = [k for k, c in counts.items() if c == top_count]
        pair_cons[item_id] = winners[0] if len(winners) == 1 else PairwiseChoice.TIE

    return pw_cons, bin_cons, pair_cons


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_dataset_bundle(data_dir: Path, bundle: DatasetBundle) -> None:
    """Persist versioned dataset files across raw/, annotations/, calibration/, evaluation/."""
    bundle.verify_disjoint_splits()
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    ann_dir = data_dir / "annotations"
    cal_dir = data_dir / "calibration"
    eval_dir = data_dir / "evaluation"
    for d in (raw_dir, ann_dir, cal_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    _write_jsonl(raw_dir / "eval_items.jsonl", [i.model_dump(mode="json") for i in bundle.items])
    (raw_dir / "manifest.json").write_text(bundle.manifest.model_dump_json(indent=2), encoding="utf-8")

    for probe_name, probe_items in bundle.bias_probes.items():
        _write_jsonl(
            raw_dir / f"bias_probe_{probe_name}.jsonl",
            [i.model_dump(mode="json") for i in probe_items],
        )

    _write_jsonl(ann_dir / "human_labels.jsonl", [l.model_dump(mode="json") for l in bundle.labels])

    cal_ids = sorted(i.id for i in bundle.calibration_items)
    eval_ids = sorted(i.id for i in bundle.evaluation_items)
    ood_ids = sorted(i.id for i in bundle.ood_items)

    (cal_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "split": "calibration",
                "hash": bundle.manifest.calibration_set_hash,
                "count": len(cal_ids),
                "item_ids": cal_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (eval_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "split": "evaluation",
                "hash": bundle.manifest.evaluation_set_hash,
                "count": len(eval_ids),
                "item_ids": eval_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (eval_dir / "ood_manifest.json").write_text(
        json.dumps(
            {
                "split": "ood",
                "hash": bundle.manifest.ood_set_hash,
                "count": len(ood_ids),
                "item_ids": ood_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_dataset_bundle(data_dir: Path, labels_file: Path | None = None) -> DatasetBundle:
    """Load versioned dataset bundle and verify integrity hashes."""
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    ann_dir = data_dir / "annotations"

    manifest = DatasetManifest.model_validate_json((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    items = [EvalItem.model_validate(r) for r in _read_jsonl(raw_dir / "eval_items.jsonl")]
    lbl_path = labels_file or (ann_dir / "human_labels.jsonl")
    labels = [HumanLabel.model_validate(r) for r in _read_jsonl(lbl_path)]

    bias_probes: dict[str, list[EvalItem]] = {}
    for p in sorted(raw_dir.glob("bias_probe_*.jsonl")):
        name = p.stem.replace("bias_probe_", "", 1)
        bias_probes[name] = [EvalItem.model_validate(r) for r in _read_jsonl(p)]

    bundle = DatasetBundle(manifest=manifest, items=items, labels=labels, bias_probes=bias_probes)
    bundle.verify_disjoint_splits()

    # Re-verify split content hashes when unmodified
    cal_hash = hash_collection([{"id": i.id, "v": i.version, "q": i.question} for i in bundle.calibration_items])
    eval_hash = hash_collection([{"id": i.id, "v": i.version, "q": i.question} for i in bundle.evaluation_items])
    ood_hash = hash_collection([{"id": i.id, "v": i.version, "q": i.question} for i in bundle.ood_items])
    if cal_hash != manifest.calibration_set_hash:
        raise ValueError(
            f"Calibration set hash mismatch: expected {manifest.calibration_set_hash}, got {cal_hash}"
        )
    if eval_hash != manifest.evaluation_set_hash:
        raise ValueError(
            f"Evaluation set hash mismatch: expected {manifest.evaluation_set_hash}, got {eval_hash}"
        )
    if ood_hash != manifest.ood_set_hash:
        raise ValueError(
            f"OOD set hash mismatch: expected {manifest.ood_set_hash}, got {ood_hash}"
        )
    return bundle


def compute_split_hash(items: list[EvalItem]) -> str:
    return hash_collection([{"id": i.id, "v": i.version, "q": i.question} for i in items])


def compute_dataset_hash(items: list[EvalItem], labels: list[HumanLabel]) -> str:
    item_digest = compute_split_hash(items)
    label_digest = hash_collection(
        [
            {
                "item_id": l.item_id,
                "annotator_id": l.annotator_id,
                "target": l.target,
                "scores": l.scores,
                "pref": l.preference.value if l.preference else None,
            }
            for l in labels
        ]
    )
    return content_hash({"items": item_digest, "labels": label_digest}, length=16)
