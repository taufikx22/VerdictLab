# Deployment & Production Hardening Guide

## Local Development

```bash
# Run full benchmark pipeline (generates data, executes Stages A-G, writes artifacts + SQLite DB)
python scripts/run_all.py

# Start FastAPI service + interactive dashboard
python -m verdictlab serve --host 127.0.0.1 --port 8000
```

## Docker Deployment

```bash
cp .env.example .env
# Set VERDICTLAB_API_KEY to a strong random secret before exposing beyond localhost.
docker compose up --build
```

`docker-compose.yml` binds port `8000` to `127.0.0.1` by default, mounts `./artifacts` and `./data`, runs as a container with `/health` healthcheck, and passes secrets solely through environment variables.

## Security & Operational Controls

- **Authentication:** Setting `VERDICTLAB_API_KEY` enables constant-time (`hmac.compare_digest`) validation via `X-API-Key` or `Authorization: Bearer <token>` on all operational endpoints (`/evaluate`, `/evaluate/batch`, `/calibrate`, `/review`, `/runs`, `/bias/*`, `/models`, `/datasets`, `/audit-logs`). `/health` stays open for liveness probes.
- **Rate limiting:** Sliding-window per-client-IP rate limiter configured via `VERDICTLAB_RATE_LIMIT_PER_MIN` (default `120/min`).
- **CORS:** Restricted to explicit origins configured in `VERDICTLAB_CORS_ORIGINS` (no credentialed wildcard origins).
- **Secrets management:** Never commit `.env` or API keys; live OpenAI/Anthropic/Ollama keys are read only from environment variables at adapter runtime.
- **Cost controls:** Per-run cost ceiling enforced in `/evaluate/batch` via `VERDICTLAB_MAX_RUN_COST_USD` (default `$5.00`). Disk caching (`artifacts/cache`) keys calls by SHA-256 of `(item, rubric, judge config, mode, order)` so unchanged items cost `$0.00` on re-runs.
- **Audit trail:** SQLite WAL-mode database (`artifacts/verdictlab.db`) logs runs, judge configs, raw & calibrated scores, calibration model metadata, escalated reviews, reviewer resolutions, failures, and API events in append-only `audit_logs`.

## Switching to Live LLM Judges

Instantiate `JudgeConfig(provider="openai" | "openai_compatible" | "anthropic", is_live_llm=True, ...)` and call `build_judge_adapter(cfg, cache=DiskJudgeCache(...))`.

- **OpenAI:** set `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`).
- **Local Ollama / vLLM / Groq / OpenRouter:** use `provider="openai_compatible"` with `base_url="http://localhost:11434/v1"` (or target endpoint).
- **Anthropic:** set `ANTHROPIC_API_KEY` (and optional `ANTHROPIC_BASE_URL`).

## CI/CD Gate Integration

`.github/workflows/eval-gate.yml` runs `pytest -v` and `scripts/ci_eval_gate.py` on pull requests against `main`. Exit code semantics:
- `0` → `PASS` (or `REVIEW` without `--strict-review`)
- `1` → `BLOCK` (safety FNR regression, QWK/pairwise drop, PSI drift, ECE spike, position flip ceiling, or cost budget breach)
- `2` → `REVIEW` when `--strict-review` is enabled
