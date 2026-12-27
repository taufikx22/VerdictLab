"""Aggregation and uncertainty routing exports."""

from verdictlab.aggregation.ensemble import (
    aggregate_pairwise_ensemble,
    aggregate_pointwise_ensemble,
    compute_reliability_weights,
    summarize_strategy,
)
from verdictlab.aggregation.routing import build_reliability_curve, compute_routing_decision

__all__ = [
    "aggregate_pairwise_ensemble",
    "aggregate_pointwise_ensemble",
    "build_reliability_curve",
    "compute_reliability_weights",
    "compute_routing_decision",
    "summarize_strategy",
]
