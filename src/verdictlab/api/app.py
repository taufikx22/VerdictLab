"""Optional FastAPI layer exposing VerdictLab evaluation, calibration, review, and dashboard UI."""

from __future__ import annotations

import hmac
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from verdictlab.config import Settings
from verdictlab.datasets import load_dataset_bundle
from verdictlab.domain.models import EvalItem, EvalMode, ReviewStatus
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import DiskJudgeCache, build_judge_adapter, default_simulated_configs
from verdictlab.orchestrator import EvalOrchestrator
from verdictlab.storage import AuditStore


class EvaluateRequest(BaseModel):
    item: EvalItem
    judge_id: str = "judge_alpha_v2.3"
    rubric_version: str = "support_v2"
    eval_mode: EvalMode = EvalMode.POINTWISE
    swap: bool = False
    target: Literal["A", "B"] = "A"


class BatchEvaluateRequest(BaseModel):
    items: list[EvalItem] = Field(min_length=1, max_length=250)
    judge_id: str = "judge_alpha_v2.3"
    rubric_version: str = "support_v2"
    eval_mode: EvalMode = EvalMode.POINTWISE


class CalibrateRequest(BaseModel):
    rubric_version: str = "support_v2"
    calibration_method: Literal["linear", "moment_match", "isotonic", "auto"] = "auto"
    binary_calibration: Literal["platt", "temperature"] = "platt"


class ReviewResolutionRequest(BaseModel):
    review_id: str
    status: ReviewStatus
    reviewer_id: str = Field(min_length=1, max_length=80)
    reviewer_notes: str = ""
    adjudicated_scores: dict[str, int] | None = None
    adjudicated_preference: str | None = None


class _SlidingWindowRateLimiter:
    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max(1, max_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        dq = self._hits[client_key]
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= self.max_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Retry after 60 seconds.",
            )
        dq.append(now)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    store = AuditStore(cfg.db_path)
    cache = DiskJudgeCache(cfg.cache_dir)
    limiter = _SlidingWindowRateLimiter(cfg.rate_limit_per_min)
    sim_configs = default_simulated_configs()
    web_dir = cfg.project_root / "dashboards" / "web"

    app = FastAPI(
        title="VerdictLab API",
        version="0.1.0",
        description="Calibrated LLM-as-a-Judge evaluation engine with bias diagnostics, human escalation, and CI gates.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key"],
    )

    def _guard(
        request: Request,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        client_ip = request.client.host if request.client else "unknown"
        limiter.check(client_ip)
        if cfg.api_key:
            provided = x_api_key or ""
            if not provided and authorization and authorization.lower().startswith("bearer "):
                provided = authorization[7:].strip()
            if not provided or not hmac.compare_digest(provided, cfg.api_key):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing API key.",
                )

    def _load_latest_payload() -> dict[str, Any]:
        latest_path = cfg.artifacts_dir / "latest_run.json"
        if not latest_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No evaluation run artifact found. Run `python scripts/run_all.py` first.",
            )
        return json.loads(latest_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": cfg.mode,
            "db_exists": Path(cfg.db_path).exists(),
            "auth_enabled": bool(cfg.api_key),
        }

    @app.get("/models", dependencies=[Depends(_guard)])
    def list_models() -> dict[str, Any]:
        return {
            "models": [
                {
                    "judge_id": c.judge_id,
                    "provider": c.provider,
                    "model_name": c.model_name,
                    "prompt_version": c.prompt_version,
                    "rubric_version": c.rubric_version,
                    "is_live_llm": c.is_live_llm,
                }
                for c in sim_configs.values()
            ]
        }

    @app.get("/datasets", dependencies=[Depends(_guard)])
    def list_datasets() -> dict[str, Any]:
        manifest_path = cfg.data_dir / "raw" / "manifest.json"
        if not manifest_path.exists():
            raise HTTPException(status_code=404, detail="Dataset manifest not found.")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _resolve_rubric(version: str):
        try:
            return get_rubric(version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evaluate", dependencies=[Depends(_guard)])
    def evaluate_single(req: EvaluateRequest) -> dict[str, Any]:
        if req.judge_id not in sim_configs:
            raise HTTPException(status_code=404, detail=f"Unknown judge_id '{req.judge_id}'.")
        rubric = _resolve_rubric(req.rubric_version)
        adapter = build_judge_adapter(sim_configs[req.judge_id], cache=cache)
        if req.eval_mode == EvalMode.POINTWISE:
            res = adapter.score(req.item, rubric, target=req.target)
        elif req.eval_mode == EvalMode.PAIRWISE:
            res = adapter.compare(req.item, rubric, swap=req.swap)
        else:
            res = adapter.check_binary(req.item, rubric, target=req.target)
        store.log_event(
            "api_evaluate",
            "api_client",
            {"item_id": req.item.id, "judge_id": req.judge_id, "mode": req.eval_mode.value},
        )
        return res.model_dump(mode="json")

    @app.post("/evaluate/batch", dependencies=[Depends(_guard)])
    def evaluate_batch(req: BatchEvaluateRequest) -> dict[str, Any]:
        if req.judge_id not in sim_configs:
            raise HTTPException(status_code=404, detail=f"Unknown judge_id '{req.judge_id}'.")
        rubric = _resolve_rubric(req.rubric_version)
        adapter = build_judge_adapter(sim_configs[req.judge_id], cache=cache)
        results = []
        total_cost = 0.0
        for item in req.items:
            if req.eval_mode == EvalMode.POINTWISE:
                r = adapter.score(item, rubric, target="A")
            elif req.eval_mode == EvalMode.PAIRWISE:
                r = adapter.compare(item, rubric, swap=False)
            else:
                r = adapter.check_binary(item, rubric, target="A")
            total_cost += r.cost_usd
            if total_cost > cfg.max_run_cost_usd:
                raise HTTPException(
                    status_code=402,
                    detail=f"Batch aborted: cost exceeded guardrail ${cfg.max_run_cost_usd:.2f}.",
                )
            results.append(r.model_dump(mode="json"))
        store.log_event(
            "api_evaluate_batch",
            "api_client",
            {"count": len(results), "judge_id": req.judge_id, "cost_usd": round(total_cost, 6)},
        )
        return {"count": len(results), "total_cost_usd": round(total_cost, 6), "results": results}

    @app.post("/calibrate", dependencies=[Depends(_guard)])
    def trigger_calibrate(req: CalibrateRequest) -> dict[str, Any]:
        _resolve_rubric(req.rubric_version)
        try:
            bundle = load_dataset_bundle(cfg.data_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {exc}") from exc
        orch = EvalOrchestrator(cfg)
        payload = orch.run_full_pipeline(
            bundle,
            rubric_version=req.rubric_version,
            calibration_method=req.calibration_method,
            binary_calibration=req.binary_calibration,
        )
        store.log_event("api_calibrate", "api_client", {"run_id": payload["run"]["id"]})
        return {"run_id": payload["run"]["id"], "summary": payload["run"]["summary"]}

    @app.get("/runs", dependencies=[Depends(_guard)])
    def list_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        runs = store.list_runs(limit=limit)
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/runs/{run_id}", dependencies=[Depends(_guard)])
    def get_run(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run.model_dump(mode="json")

    @app.get("/bias/{experiment}", dependencies=[Depends(_guard)])
    def get_bias_experiment(experiment: str) -> dict[str, Any]:
        payload = _load_latest_payload()
        bias_map = payload["stage_c_bias_diagnostics"]
        if experiment == "all":
            return bias_map
        out: dict[str, Any] = {}
        for jid, diag in bias_map.items():
            if experiment in diag:
                out[jid] = diag[experiment]
        if not out:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown bias experiment '{experiment}'. Try 'all', 'position_bias', 'verbosity_bias', 'style_bias', 'provider_bias', 'rubric_leakage', 'score_compression', or 'capability_bias'.",
            )
        return out

    @app.get("/review", dependencies=[Depends(_guard)])
    def list_reviews(
        status_filter: ReviewStatus | None = Query(default=None, alias="status"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        items = store.list_review_items(status=status_filter, limit=limit)
        return {"items": [it.model_dump(mode="json") for it in items]}

    @app.post("/review", dependencies=[Depends(_guard)])
    def resolve_review(req: ReviewResolutionRequest) -> dict[str, Any]:
        try:
            updated = store.resolve_review_item(
                req.review_id,
                status=req.status,
                reviewer_id=req.reviewer_id,
                reviewer_notes=req.reviewer_notes,
                adjudicated_scores=req.adjudicated_scores,
                adjudicated_preference=req.adjudicated_preference,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return updated.model_dump(mode="json")

    @app.get("/audit-logs", dependencies=[Depends(_guard)])
    def audit_logs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"logs": store.list_audit_logs(limit=limit)}

    @app.get("/dashboard-data")
    def dashboard_data() -> JSONResponse:
        return JSONResponse(_load_latest_payload())

    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(web_dir / "index.html"))

    return app
