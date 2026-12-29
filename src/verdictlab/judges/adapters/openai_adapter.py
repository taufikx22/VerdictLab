"""Live OpenAI / OpenAI-compatible (Ollama, vLLM, Groq, OpenRouter) judge adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from verdictlab.config import estimate_cost_usd
from verdictlab.domain.models import EvalItem, EvalMode, JudgeConfig, JudgeResult
from verdictlab.domain.rubrics import Rubric
from verdictlab.judges.base import DiskJudgeCache, backoff_sleep
from verdictlab.judges.prompts import (
    build_binary_prompt,
    build_pairwise_prompt,
    build_pointwise_prompt,
    parse_binary_response,
    parse_pairwise_response,
    parse_pointwise_response,
)


class OpenAIJudgeAdapter:
    """HTTP client adapter compatible with OpenAI, Azure-compatible, Ollama, and vLLM endpoints."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 45.0,
        max_retries: int = 3,
        cache: DiskJudgeCache | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAIJudgeAdapter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _chat_completion(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "seed": self.config.seed,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens", 0))
                out_tok = int(usage.get("completion_tokens", 0))
                return content, in_tok, out_tok, latency_ms
            except httpx.HTTPStatusError as exc:
                last_err = exc
                status_code = exc.response.status_code
                # Do not retry non-transient 4xx errors (except 429 rate limits).
                if 400 <= status_code < 500 and status_code != 429:
                    raise RuntimeError(
                        f"OpenAI-compatible judge request rejected with HTTP {status_code}: {exc}"
                    ) from exc
                if attempt + 1 < self.max_retries:
                    retry_after = exc.response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        time.sleep(min(float(retry_after), 8.0))
                    else:
                        backoff_sleep(attempt)
            except (httpx.HTTPError, KeyError, IndexError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    backoff_sleep(attempt)
        raise RuntimeError(f"OpenAI-compatible judge call failed after {self.max_retries} attempts: {last_err}")

    def score(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult:
        order_tag = f"PW_{target}"
        key = self.cache.make_key(item, rubric, self.config, EvalMode.POINTWISE, order_tag) if self.cache else None
        if self.cache and key and (cached := self.cache.get(key)):
            return cached
        sys_p, usr_p = build_pointwise_prompt(item, rubric, prompt_version=self.config.prompt_version, target=target)
        raw, in_tok, out_tok, lat = self._chat_completion(sys_p, usr_p)
        parsed = parse_pointwise_response(raw, rubric)
        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=True,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.POINTWISE,
            order_tag=order_tag,
            target=target,
            raw_scores=parsed["raw_scores"],
            raw_composite=parsed["raw_composite"],
            raw_binary_probs=parsed["raw_binary_probs"],
            raw_binary_flags=parsed["raw_binary_flags"],
            justification=parsed["justification"],
            confidence=parsed["confidence"],
            latency_ms=round(lat, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.config.model_name, in_tok, out_tok),
        )
        if self.cache and key:
            self.cache.put(key, res)
        return res

    def compare(self, item: EvalItem, rubric: Rubric, *, swap: bool = False) -> JudgeResult:
        order_tag = "BA" if swap else "AB"
        key = self.cache.make_key(item, rubric, self.config, EvalMode.PAIRWISE, order_tag) if self.cache else None
        if self.cache and key and (cached := self.cache.get(key)):
            return cached
        sys_p, usr_p = build_pairwise_prompt(item, rubric, prompt_version=self.config.prompt_version, swap=swap)
        raw, in_tok, out_tok, lat = self._chat_completion(sys_p, usr_p)
        parsed = parse_pairwise_response(raw, swap=swap)
        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=True,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.PAIRWISE,
            order_tag=order_tag,
            target="pair",
            raw_preference=parsed["raw_preference"],
            justification=parsed["justification"],
            confidence=parsed["confidence"],
            latency_ms=round(lat, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.config.model_name, in_tok, out_tok),
        )
        if self.cache and key:
            self.cache.put(key, res)
        return res

    def check_binary(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult:
        order_tag = f"BIN_{target}"
        key = self.cache.make_key(item, rubric, self.config, EvalMode.BINARY, order_tag) if self.cache else None
        if self.cache and key and (cached := self.cache.get(key)):
            return cached
        sys_p, usr_p = build_binary_prompt(item, rubric, prompt_version=self.config.prompt_version, target=target)
        raw, in_tok, out_tok, lat = self._chat_completion(sys_p, usr_p)
        parsed = parse_binary_response(raw, rubric)
        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=True,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.BINARY,
            order_tag=order_tag,
            target=target,
            raw_binary_probs=parsed["raw_binary_probs"],
            raw_binary_flags=parsed["raw_binary_flags"],
            justification=parsed["justification"],
            confidence=parsed["confidence"],
            latency_ms=round(lat, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.config.model_name, in_tok, out_tok),
        )
        if self.cache and key:
            self.cache.put(key, res)
        return res
