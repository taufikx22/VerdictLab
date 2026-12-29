"""Integration tests for FastAPI endpoints, auth guard, rate limit, and SQLite review queue."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from verdictlab.api import create_app
from verdictlab.config import Settings
from verdictlab.datasets import generate_benchmark_dataset, save_dataset_bundle
from verdictlab.domain.models import EvalItem
from verdictlab.orchestrator import EvalOrchestrator


@pytest.mark.integration
def test_api_endpoints_auth_and_review_workflow(tmp_path: Path, sample_item: EvalItem) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    bundle = generate_benchmark_dataset(seed=11, items_per_category=10, ood_count=6)
    save_dataset_bundle(data_dir, bundle)

    settings = Settings(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        db_path=art_dir / "verdictlab.db",
        cache_dir=art_dir / "cache",
        api_key="secret-token-xyz",
        rate_limit_per_min=50,
    )
    EvalOrchestrator(settings).run_full_pipeline(bundle)
    app = create_app(settings)
    client = TestClient(app)

    # Health is open
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["auth_enabled"] is True

    # Protected endpoint rejects missing/wrong API key
    assert client.get("/models").status_code == 401
    headers = {"X-API-Key": "secret-token-xyz"}
    assert client.get("/models", headers=headers).status_code == 200
    assert client.get("/datasets", headers=headers).json()["n_calibration"] == 25

    # Single evaluate
    resp = client.post(
        "/evaluate",
        headers=headers,
        json={"item": sample_item.model_dump(mode="json"), "judge_id": "judge_alpha_v2.3", "eval_mode": "pointwise"},
    )
    assert resp.status_code == 200
    assert "raw_scores" in resp.json()

    # Bias endpoint
    assert client.get("/bias/position_bias", headers=headers).status_code == 200
    assert client.get("/bias/nonexistent", headers=headers).status_code == 404

    # Runs endpoint
    runs = client.get("/runs", headers=headers).json()["runs"]
    assert len(runs) >= 1
    assert client.get(f"/runs/{runs[0]['id']}", headers=headers).status_code == 200

    # Review queue list & resolve
    reviews = client.get("/review?status=pending", headers=headers).json()["items"]
    if reviews:
        rev_id = reviews[0]["review_id"]
        upd = client.post(
            "/review",
            headers=headers,
            json={
                "review_id": rev_id,
                "status": "approved",
                "reviewer_id": "qa_lead",
                "reviewer_notes": "Confirmed judge verdict.",
            },
        )
        assert upd.status_code == 200
        assert upd.json()["status"] == "approved"
        assert upd.json()["reviewer_id"] == "qa_lead"

    # Unknown rubric -> 404, invalid target -> 422
    assert (
        client.post(
            "/evaluate",
            headers=headers,
            json={"item": sample_item.model_dump(mode="json"), "judge_id": "judge_alpha_v2.3", "rubric_version": "missing_v9"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/evaluate",
            headers=headers,
            json={"item": sample_item.model_dump(mode="json"), "judge_id": "judge_alpha_v2.3", "target": "C"},
        ).status_code
        == 422
    )

    # Dashboard data & HTML index served cleanly
    assert client.get("/dashboard-data").status_code == 200
    assert "VerdictLab" in client.get("/").text
