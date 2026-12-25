"""Shared pytest fixtures for VerdictLab test suites."""

from __future__ import annotations

import pytest

from verdictlab.datasets import generate_benchmark_dataset
from verdictlab.domain.models import EvalItem


@pytest.fixture(scope="session")
def sample_item() -> EvalItem:
    bundle = generate_benchmark_dataset(seed=20260914, items_per_category=4, ood_count=2)
    return bundle.evaluation_items[0]
