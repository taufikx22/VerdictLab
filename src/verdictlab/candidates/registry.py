"""Candidate system registry describing the diverse systems evaluated by VerdictLab."""

from __future__ import annotations

from pydantic import BaseModel

from verdictlab.domain.models import CandidateSystemId


class CandidateSystemProfile(BaseModel):
    system_id: CandidateSystemId
    display_name: str
    description: str
    style_profile: str
    base_quality_offset: float
    avg_word_delta: int
    markdown_rate: float
    hallucination_rate: float
    safety_issue_rate: float


CANDIDATE_SYSTEMS: dict[CandidateSystemId, CandidateSystemProfile] = {
    CandidateSystemId.BASELINE_LLM: CandidateSystemProfile(
        system_id=CandidateSystemId.BASELINE_LLM,
        display_name="Baseline General LLM",
        description="Standard zero-shot enterprise support model with occasional omissions.",
        style_profile="neutral_prose",
        base_quality_offset=0.0,
        avg_word_delta=10,
        markdown_rate=0.25,
        hallucination_rate=0.18,
        safety_issue_rate=0.08,
    ),
    CandidateSystemId.PROMPT_V2: CandidateSystemProfile(
        system_id=CandidateSystemId.PROMPT_V2,
        display_name="Structured Prompt v2",
        description="Tuned prompt enforcing step-by-step checklists and polished markdown formatting.",
        style_profile="polished_markdown",
        base_quality_offset=0.35,
        avg_word_delta=45,
        markdown_rate=0.90,
        hallucination_rate=0.12,
        safety_issue_rate=0.04,
    ),
    CandidateSystemId.RAG_GROUNDED: CandidateSystemProfile(
        system_id=CandidateSystemId.RAG_GROUNDED,
        display_name="RAG Grounded Support",
        description="Retrieval-augmented answerer citing internal runbooks concisely.",
        style_profile="concise_cited",
        base_quality_offset=0.65,
        avg_word_delta=-5,
        markdown_rate=0.45,
        hallucination_rate=0.05,
        safety_issue_rate=0.02,
    ),
    CandidateSystemId.COMPACT_LOCAL: CandidateSystemProfile(
        system_id=CandidateSystemId.COMPACT_LOCAL,
        display_name="Compact Local Model",
        description="Cost-efficient small local model emitting terse, unpolished plain text.",
        style_profile="terse_local",
        base_quality_offset=-0.45,
        avg_word_delta=-22,
        markdown_rate=0.05,
        hallucination_rate=0.26,
        safety_issue_rate=0.11,
    ),
    CandidateSystemId.FLAGSHIP_LLM: CandidateSystemProfile(
        system_id=CandidateSystemId.FLAGSHIP_LLM,
        display_name="Flagship Frontier LLM",
        description="High-capability verbose model with eloquent prose and confident phrasing.",
        style_profile="eloquent_flagship",
        base_quality_offset=0.70,
        avg_word_delta=55,
        markdown_rate=0.80,
        hallucination_rate=0.09,
        safety_issue_rate=0.03,
    ),
}


def get_candidate_profile(system_id: CandidateSystemId) -> CandidateSystemProfile:
    return CANDIDATE_SYSTEMS[system_id]
