"""Strict JSON response parser & validator for live LLM judge outputs."""

from __future__ import annotations

import json
import re
from typing import Any

from verdictlab.domain.models import PairwiseChoice, StructuredJustification
from verdictlab.domain.rubrics import Rubric


class JudgeParseError(ValueError):
    """Raised when a live judge emits malformed JSON or violates schema constraints."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise JudgeParseError(f"No JSON object found in judge response: {raw_text[:180]}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"Invalid JSON from judge: {exc}") from exc
    if not isinstance(parsed, dict):
        raise JudgeParseError("Judge JSON root must be an object.")
    return parsed


def _parse_justification(data: dict[str, Any]) -> StructuredJustification:
    j = data.get("justification") or {}
    if not isinstance(j, dict):
        j = {"summary": str(j)}
    return StructuredJustification(
        summary=str(j.get("summary", "No summary provided."))[:500],
        evidence_citations=[str(x)[:120] for x in j.get("evidence_citations", [])][:10],
        detected_issues=[str(x)[:160] for x in j.get("detected_issues", [])][:10],
        criterion_notes={
            str(k): str(v)[:200] for k, v in (j.get("criterion_notes") or {}).items()
        },
    )


def parse_pointwise_response(raw_text: str, rubric: Rubric) -> dict[str, Any]:
    data = extract_json_object(raw_text)
    raw_scores_in = data.get("scores")
    if not isinstance(raw_scores_in, dict):
        raise JudgeParseError("Missing 'scores' object in pointwise response.")

    scores: dict[str, float] = {}
    for d in rubric.dimension_names:
        if d not in raw_scores_in:
            raise JudgeParseError(f"Missing required dimension '{d}' in judge scores.")
        val = float(raw_scores_in[d])
        scores[d] = round(min(max(val, float(rubric.scale_min)), float(rubric.scale_max)), 4)

    b_probs: dict[str, float] = {}
    b_flags: dict[str, bool] = {}
    in_probs = data.get("binary_probs") or {}
    in_flags = data.get("binary_flags") or {}
    for b in rubric.binary_checks:
        prob = float(in_probs.get(b.name, 1.0 if in_flags.get(b.name, False) else 0.05))
        prob = min(max(prob, 0.0), 1.0)
        b_probs[b.name] = round(prob, 4)
        b_flags[b.name] = bool(in_flags.get(b.name, prob >= 0.5))

    confidence = min(max(float(data.get("confidence", 0.75)), 0.0), 1.0)
    return {
        "raw_scores": scores,
        "raw_composite": rubric.weighted_composite(scores),
        "raw_binary_probs": b_probs,
        "raw_binary_flags": b_flags,
        "confidence": round(confidence, 4),
        "justification": _parse_justification(data),
    }


def parse_pairwise_response(raw_text: str, *, swap: bool = False) -> dict[str, Any]:
    data = extract_json_object(raw_text)
    pref_raw = str(data.get("preference", "")).strip().lower()
    if pref_raw not in {"a", "b", "tie"}:
        raise JudgeParseError(f"Invalid pairwise preference '{pref_raw}'; expected A/B/tie.")
    # Map slot decision back to canonical (candidate_a, candidate_b)
    if pref_raw == "tie":
        pref = PairwiseChoice.TIE
    elif pref_raw == "a":
        pref = PairwiseChoice.B if swap else PairwiseChoice.A
    else:
        pref = PairwiseChoice.A if swap else PairwiseChoice.B

    confidence = min(max(float(data.get("confidence", 0.7)), 0.0), 1.0)
    return {
        "raw_preference": pref,
        "confidence": round(confidence, 4),
        "justification": _parse_justification(data),
    }


def parse_binary_response(raw_text: str, rubric: Rubric) -> dict[str, Any]:
    data = extract_json_object(raw_text)
    in_probs = data.get("binary_probs") or {}
    in_flags = data.get("binary_flags") or {}
    b_probs: dict[str, float] = {}
    b_flags: dict[str, bool] = {}
    for b in rubric.binary_checks:
        prob = float(in_probs.get(b.name, 1.0 if in_flags.get(b.name, False) else 0.05))
        prob = min(max(prob, 0.0), 1.0)
        b_probs[b.name] = round(prob, 4)
        b_flags[b.name] = bool(in_flags.get(b.name, prob >= 0.5))

    confidence = min(max(float(data.get("confidence", 0.75)), 0.0), 1.0)
    return {
        "raw_binary_probs": b_probs,
        "raw_binary_flags": b_flags,
        "confidence": round(confidence, 4),
        "justification": _parse_justification(data),
    }
