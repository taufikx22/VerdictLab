"""Deterministic SHA-256 hashing utilities for datasets, rubrics, configs, and calibrators."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return _canonicalize(obj.model_dump(mode="json"))
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_canonicalize(v) for v in obj)
    return obj


def canonical_json(obj: Any) -> str:
    """Serialize any object deterministically with sorted keys and compact separators."""
    return json.dumps(_canonicalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash(obj: Any, length: int = 16) -> str:
    """Return a deterministic SHA-256 hex digest (truncated to ``length`` chars if requested)."""
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest[:length] if length else digest


def hash_collection(items: Iterable[Any], length: int = 16) -> str:
    """Hash a sequence of items while ignoring ordering only if items carry deterministic serialization."""
    digests = sorted(content_hash(item, length=64) for item in items)
    return content_hash(digests, length=length)


def build_cache_key(
    *,
    item_id: str,
    eval_mode: str,
    item_hash: str,
    rubric_hash: str,
    judge_config_hash: str,
    order_tag: str = "AB",
) -> str:
    """Build deterministic cache key for judge evaluations."""
    payload = {
        "item_id": item_id,
        "eval_mode": eval_mode,
        "item_hash": item_hash,
        "rubric_hash": rubric_hash,
        "judge_config_hash": judge_config_hash,
        "order_tag": order_tag,
    }
    return content_hash(payload, length=32)
