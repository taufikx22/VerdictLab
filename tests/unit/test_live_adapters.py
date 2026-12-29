"""Mocked HTTP tests verifying live OpenAI-compatible and Anthropic judge adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from verdictlab.domain.models import EvalItem, JudgeConfig, PairwiseChoice
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges.adapters.anthropic_adapter import AnthropicJudgeAdapter
from verdictlab.judges.adapters.openai_adapter import OpenAIJudgeAdapter


@pytest.mark.unit
def test_openai_compatible_adapter_mocked_transport(sample_item: EvalItem) -> None:
    rubric = get_rubric("support_v2")
    body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "scores": {d: 4 for d in rubric.dimension_names},
                            "binary_probs": {b.name: 0.1 for b in rubric.binary_checks},
                            "binary_flags": {b.name: False for b in rubric.binary_checks},
                            "confidence": 0.91,
                            "justification": {"summary": "Solid grounded reply."},
                        }
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 500, "completion_tokens": 120},
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    client = httpx.Client(transport=transport)
    cfg = JudgeConfig(
        judge_id="live_gpt",
        provider="openai",
        model_name="gpt-4o-mini",
        prompt_version="prompt_v2",
        is_live_llm=True,
    )
    adapter = OpenAIJudgeAdapter(cfg, api_key="test-key", http_client=client)
    res = adapter.score(sample_item, rubric, target="A")
    assert res.is_live_llm is True
    assert res.raw_composite == 4.0
    assert res.cost_usd > 0.0
    assert res.input_tokens == 500


@pytest.mark.unit
def test_anthropic_adapter_mocked_transport_pairwise(sample_item: EvalItem) -> None:
    rubric = get_rubric("support_v2")
    body = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "preference": "B",
                        "confidence": 0.84,
                        "justification": {"summary": "Candidate B cited evidence."},
                    }
                ),
            }
        ],
        "usage": {"input_tokens": 600, "output_tokens": 100},
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    client = httpx.Client(transport=transport)
    cfg = JudgeConfig(
        judge_id="live_claude",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        prompt_version="prompt_v2",
        is_live_llm=True,
    )
    adapter = AnthropicJudgeAdapter(cfg, api_key="test-key", http_client=client)
    res = adapter.compare(sample_item, rubric, swap=True)
    # Slot B when swapped=True corresponds to canonical candidate A
    assert res.is_live_llm is True
    assert res.raw_preference == PairwiseChoice.A
    assert res.cost_usd > 0.0


@pytest.mark.unit
def test_live_adapters_do_not_retry_client_4xx_and_retry_429(sample_item: EvalItem) -> None:
    rubric = get_rubric("support_v2")
    calls = {"openai_401": 0, "anthropic_429": 0}

    def openai_401_handler(_: httpx.Request) -> httpx.Response:
        calls["openai_401"] += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    o_cfg = JudgeConfig(
        judge_id="live_gpt_err", provider="openai", model_name="gpt-4o-mini", is_live_llm=True
    )
    o_adapter = OpenAIJudgeAdapter(
        o_cfg, api_key="bad-key", max_retries=3, http_client=httpx.Client(transport=httpx.MockTransport(openai_401_handler))
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        o_adapter.score(sample_item, rubric, target="A")
    assert calls["openai_401"] == 1

    ok_body = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "preference": "tie",
                        "confidence": 0.7,
                        "justification": {"summary": "Equivalent answers."},
                    }
                ),
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 40},
    }

    def anthropic_429_then_ok(_: httpx.Request) -> httpx.Response:
        calls["anthropic_429"] += 1
        if calls["anthropic_429"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate_limit"})
        return httpx.Response(200, json=ok_body)

    a_cfg = JudgeConfig(
        judge_id="live_claude_retry", provider="anthropic", model_name="claude-sonnet-4-5", is_live_llm=True
    )
    a_adapter = AnthropicJudgeAdapter(
        a_cfg, api_key="test-key", max_retries=3, http_client=httpx.Client(transport=httpx.MockTransport(anthropic_429_then_ok))
    )
    res = a_adapter.compare(sample_item, rubric, swap=False)
    assert res.raw_preference == PairwiseChoice.TIE
    assert calls["anthropic_429"] == 2
