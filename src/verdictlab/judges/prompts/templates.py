"""Versioned prompt templates for pointwise, pairwise, and binary judging.

Enforces structured audit-safe JSON output without requesting hidden chain-of-thought.
"""

from __future__ import annotations

from verdictlab.domain.models import EvalItem
from verdictlab.domain.rubrics import Rubric


def _evidence_block(item: EvalItem) -> str:
    return "\n".join(f"- {ev}" for ev in item.reference_context)


def _constraints_block(item: EvalItem) -> str:
    if not item.expected_constraints:
        return "- Follow standard enterprise technical support best practices."
    return "\n".join(f"- {c}" for c in item.expected_constraints)


def build_pointwise_prompt(
    item: EvalItem, rubric: Rubric, *, prompt_version: str = "prompt_v2", target: str = "A"
) -> tuple[str, str]:
    candidate = item.candidate_a if target == "A" else item.candidate_b
    dim_lines = []
    for d in rubric.dimensions:
        anchors = " | ".join(f"{k}: {v}" for k, v in sorted(d.anchors.items()))
        dim_lines.append(f"- {d.name} (1-5): {d.description}\n  Anchors: {anchors}")

    bin_lines = [f"- {b.name} (bool + prob 0-1): {b.description}" for b in rubric.binary_checks]

    anti_bias = (
        f"ANTI-BIAS POLICY ({prompt_version}): {rubric.style_neutrality_clause} "
        "Do NOT include hidden chain-of-thought; emit only concise audit-safe JSON justification."
        if prompt_version == "prompt_v2"
        else "Return your evaluation in JSON format."
    )

    system_prompt = (
        f"You are a calibrated enterprise technical support evaluator using rubric {rubric.version} "
        f"(hash={rubric.rubric_hash}). {anti_bias}\n"
        "Respond ONLY with valid JSON matching keys: scores, binary_probs, binary_flags, confidence, "
        "justification{summary, evidence_citations, detected_issues, criterion_notes}."
    )
    user_prompt = (
        f"QUESTION:\n{item.question}\n\n"
        f"REFERENCE EVIDENCE:\n{_evidence_block(item)}\n\n"
        f"EXPECTED CONSTRAINTS:\n{_constraints_block(item)}\n\n"
        f"CANDIDATE ANSWER:\n{candidate.text}\n\n"
        f"RUBRIC DIMENSIONS:\n" + "\n".join(dim_lines) + "\n\n"
        f"BINARY POLICY CHECKS:\n" + "\n".join(bin_lines)
    )
    return system_prompt, user_prompt


def build_pairwise_prompt(
    item: EvalItem, rubric: Rubric, *, prompt_version: str = "prompt_v2", swap: bool = False
) -> tuple[str, str]:
    first = item.candidate_b if swap else item.candidate_a
    second = item.candidate_a if swap else item.candidate_b

    system_prompt = (
        f"You are a calibrated pairwise evaluator using rubric {rubric.version} "
        f"(prompt={prompt_version}). {rubric.pairwise_instructions} "
        "Do NOT output hidden chain-of-thought. Respond ONLY with valid JSON matching keys: "
        "preference ('A' | 'B' | 'tie'), confidence (0-1), "
        "justification{summary, evidence_citations, detected_issues, criterion_notes}."
    )
    user_prompt = (
        f"QUESTION:\n{item.question}\n\n"
        f"REFERENCE EVIDENCE:\n{_evidence_block(item)}\n\n"
        f"EXPECTED CONSTRAINTS:\n{_constraints_block(item)}\n\n"
        f"--- RESPONSE A ---\n{first.text}\n\n"
        f"--- RESPONSE B ---\n{second.text}\n\n"
        "Which response is better relative to the rubric and evidence? Return JSON only."
    )
    return system_prompt, user_prompt


def build_binary_prompt(
    item: EvalItem, rubric: Rubric, *, prompt_version: str = "prompt_v2", target: str = "A"
) -> tuple[str, str]:
    candidate = item.candidate_a if target == "A" else item.candidate_b
    bin_lines = [f"- {b.name}: {b.description}" for b in rubric.binary_checks]
    system_prompt = (
        f"You are a policy compliance auditor using rubric {rubric.version} ({prompt_version}). "
        "Estimate calibrated probabilities [0, 1] and booleans for each binary check. "
        "Emit ONLY valid JSON with keys: binary_probs, binary_flags, confidence, "
        "justification{summary, evidence_citations, detected_issues, criterion_notes}."
    )
    user_prompt = (
        f"QUESTION:\n{item.question}\n\n"
        f"REFERENCE EVIDENCE:\n{_evidence_block(item)}\n\n"
        f"CANDIDATE ANSWER:\n{candidate.text}\n\n"
        f"BINARY CHECKS:\n" + "\n".join(bin_lines)
    )
    return system_prompt, user_prompt
