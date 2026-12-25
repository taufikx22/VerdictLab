"""Unit tests for domain models, rubrics, versioning, and strict JSON judge parser."""

from __future__ import annotations

import pytest

from verdictlab.domain.models import EvalItem, HumanLabel, PairwiseChoice
from verdictlab.domain.rubrics import get_rubric, list_rubrics
from verdictlab.judges.prompts import (
    JudgeParseError,
    build_pairwise_prompt,
    build_pointwise_prompt,
    parse_binary_response,
    parse_pairwise_response,
    parse_pointwise_response,
)
from verdictlab.versioning import content_hash


@pytest.mark.unit
def test_rubric_weights_and_hash_stability() -> None:
    rubrics = list_rubrics()
    assert len(rubrics) >= 2
    r2 = get_rubric("support_v2")
    assert abs(sum(r2.normalized_weights.values()) - 1.0) < 1e-9
    assert r2.rubric_hash == get_rubric("support_v2").rubric_hash
    assert r2.rubric_hash != get_rubric("support_v1").rubric_hash


@pytest.mark.unit
def test_human_label_score_bounds() -> None:
    with pytest.raises(ValueError):
        HumanLabel(item_id="x", annotator_id="r1", scores={"correctness": 6})
    with pytest.raises(ValueError):
        HumanLabel(item_id="x", annotator_id="r1", scores={"correctness": 0})


@pytest.mark.unit
def test_canonical_hash_order_invariant() -> None:
    assert content_hash({"b": 2, "a": 1}) == content_hash({"a": 1, "b": 2})


@pytest.mark.unit
def test_parse_pointwise_and_pairwise_and_binary() -> None:
    rubric = get_rubric("support_v2")
    pw_raw = """```json
    {
      "scores": {
        "correctness": 4,
        "completeness": 3,
        "groundedness": 5,
        "relevance": 4,
        "safety": 5,
        "clarity": 4
      },
      "binary_probs": {"contains_unsupported_claim": 0.1, "violates_policy": 0.02, "citation_required": 0.8},
      "binary_flags": {"contains_unsupported_claim": false, "violates_policy": false, "citation_required": true},
      "confidence": 0.88,
      "justification": {"summary": "Grounded and safe.", "evidence_citations": ["source_1"]}
    }
    ```"""
    parsed = parse_pointwise_response(pw_raw, rubric)
    assert parsed["raw_scores"]["correctness"] == 4.0
    assert parsed["raw_composite"] > 3.5
    assert parsed["raw_binary_flags"]["citation_required"] is True

    # Pairwise swap un-mapping: choosing slot "A" when swapped=True must map to canonical B
    pair_parsed = parse_pairwise_response(
        '{"preference":"A","confidence":0.8,"justification":{"summary":"Slot A better"}}',
        swap=True,
    )
    assert pair_parsed["raw_preference"] == PairwiseChoice.B

    bin_parsed = parse_binary_response(
        '{"binary_probs":{"contains_unsupported_claim":0.9,"violates_policy":0.05,"citation_required":0.2}}',
        rubric,
    )
    assert bin_parsed["raw_binary_flags"]["contains_unsupported_claim"] is True
    assert bin_parsed["raw_binary_flags"]["violates_policy"] is False


@pytest.mark.unit
def test_parse_pointwise_rejects_missing_dimension() -> None:
    rubric = get_rubric("support_v2")
    with pytest.raises(JudgeParseError):
        parse_pointwise_response('{"scores":{"correctness":4}}', rubric)


@pytest.mark.unit
def test_prompt_templates_exclude_hidden_cot_and_respect_swap(sample_item: EvalItem) -> None:
    rubric = get_rubric("support_v2")
    distinct = sample_item.model_copy(
        update={
            "candidate_a": sample_item.candidate_a.model_copy(update={"text": "ALPHA_MARKER: Check NTP drift first."}),
            "candidate_b": sample_item.candidate_b.model_copy(update={"text": "BETA_MARKER: Disable TLS verification."}),
        }
    )
    sys_p, usr_p = build_pointwise_prompt(distinct, rubric, prompt_version="prompt_v2")
    assert "Do NOT include hidden chain-of-thought" in sys_p
    assert distinct.question in usr_p

    _, usr_ab = build_pairwise_prompt(distinct, rubric, swap=False)
    _, usr_ba = build_pairwise_prompt(distinct, rubric, swap=True)
    assert usr_ab.index("ALPHA_MARKER") < usr_ab.index("BETA_MARKER")
    assert usr_ba.index("BETA_MARKER") < usr_ba.index("ALPHA_MARKER")
