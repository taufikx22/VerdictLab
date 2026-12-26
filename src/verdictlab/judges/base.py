"""JudgeAdapter protocol, deterministic disk cache, and retry/cost helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

from verdictlab.domain.models import EvalItem, EvalMode, JudgeConfig, JudgeResult
from verdictlab.domain.rubrics import Rubric
from verdictlab.versioning import build_cache_key, content_hash


@runtime_checkable
class JudgeAdapter(Protocol):
    """Standardized protocol implemented by all simulated and live LLM judge adapters."""

    config: JudgeConfig

    def score(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult: ...

    def compare(
        self, item: EvalItem, rubric: Rubric, *, swap: bool = False
    ) -> JudgeResult: ...

    def check_binary(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult: ...


class DiskJudgeCache:
    """SHA-256 content-addressed cache avoiding duplicate judge API calls."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{key}.json"

    def make_key(
        self,
        item: EvalItem,
        rubric: Rubric,
        config: JudgeConfig,
        eval_mode: EvalMode,
        order_tag: str = "AB",
    ) -> str:
        item_hash = content_hash(
            {
                "id": item.id,
                "v": item.version,
                "q": item.question,
                "ev": item.reference_context,
                "a": item.candidate_a.text,
                "b": item.candidate_b.text,
            },
            length=16,
        )
        cfg_hash = content_hash(config.model_dump(mode="json"), length=16)
        return build_cache_key(
            item_id=item.id,
            eval_mode=eval_mode.value,
            item_hash=item_hash,
            rubric_hash=rubric.rubric_hash,
            judge_config_hash=cfg_hash,
            order_tag=order_tag,
        )

    def get(self, key: str) -> JudgeResult | None:
        if not self.cache_dir:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            res = JudgeResult.model_validate(data)
            res.cache_hit = True
            res.cost_usd = 0.0
            res.latency_ms = 0.5
            return res
        except Exception:
            return None

    def put(self, key: str, result: JudgeResult) -> None:
        if not self.cache_dir:
            return
        path = self._path(key)
        path.write_text(result.model_dump_json(), encoding="utf-8")


def backoff_sleep(attempt: int, base_seconds: float = 0.5) -> None:
    """Bounded exponential backoff between transient LLM API failures."""
    time.sleep(min(base_seconds * (2**attempt), 8.0))
