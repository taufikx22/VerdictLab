"""Evaluation cost and latency accounting across judges, runs, and categories."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from verdictlab.domain.models import EvalItem, JudgeResult


def summarize_costs(
    results: list[JudgeResult], items_by_id: dict[str, EvalItem]
) -> dict[str, Any]:
    """Compute cost_per_item, cost_per_run, cost_by_judge, and cost_by_category."""
    total_cost = 0.0
    total_in_tok = 0
    total_out_tok = 0
    cache_hits = 0
    by_judge: dict[str, float] = defaultdict(float)
    by_judge_calls: dict[str, int] = defaultdict(int)
    by_judge_lat: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, float] = defaultdict(float)
    unique_items: set[str] = set()

    for r in results:
        total_cost += r.cost_usd
        total_in_tok += r.input_tokens
        total_out_tok += r.output_tokens
        if r.cache_hit:
            cache_hits += 1
        by_judge[r.judge_id] += r.cost_usd
        by_judge_calls[r.judge_id] += 1
        by_judge_lat[r.judge_id].append(r.latency_ms)
        item = items_by_id.get(r.item_id)
        cat = item.category if item else "unknown"
        by_category[cat] += r.cost_usd
        unique_items.add(r.item_id)

    n_items = max(len(unique_items), 1)
    return {
        "total_cost_usd": round(total_cost, 6),
        "cost_per_item_usd": round(total_cost / n_items, 6),
        "total_calls": len(results),
        "cache_hits": cache_hits,
        "unique_items": len(unique_items),
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "cost_by_judge_usd": {k: round(v, 6) for k, v in sorted(by_judge.items())},
        "mean_latency_by_judge_ms": {
            k: round(sum(v) / len(v), 1) for k, v in sorted(by_judge_lat.items())
        },
        "calls_by_judge": dict(sorted(by_judge_calls.items())),
        "cost_by_category_usd": {k: round(v, 6) for k, v in sorted(by_category.items())},
    }
