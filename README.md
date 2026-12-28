# VerdictLab — LLM-as-a-Judge with Human Calibration

> **An evaluation system for evaluating the evaluator.**

VerdictLab tests whether automated LLM judges agree with human anchors, diagnoses systematic surface biases (position, verbosity, style, provider phrasing, rubric leakage, score compression, capability tier), calibrates raw scores strictly out-of-sample, routes uncertain or safety-sensitive cases to human review, tracks dataset/rubric/judge hashes, and enforces CI/CD release gates (`PASS` / `REVIEW` / `BLOCK`).

> **Provenance & Honesty Notice:** The default offline run executes on a deterministic **synthetic enterprise technical support benchmark** (`data_origin="synthetic_controlled_benchmark"`, `is_human_verified=false`) with **simulated judge profiles** (`is_live_llm=false`) so every test, experiment, dashboard view, and CI gate runs reproducibly at `$0.00` API spend. Live `OpenAI` / `OpenAI-compatible` (Ollama, vLLM, Groq, OpenRouter) and `Anthropic` adapters plus a blinded CSV human-annotation workflow are built in and unit-tested with mocked transports.

---

## Executive Summary of Executed Run

**Question:** Can an LLM judge be trusted?

**Dataset:** `support_bench_v1` (`hash=63bc94740a3cd0fb`) — `420` items across `6` enterprise technical support categories (`180` calibration, `180` held-out evaluation, `60` out-of-distribution `data_migration_recovery`), `220` matched counterfactual bias probe pairs, and `2,520` independent ratings from 3 simulated annotators.

**Human baseline (held-out split, 3 raters):**
- Mean dimension QWK: **`0.6726`** | Mean ordinal Krippendorff's α: **`0.6634`**
- Pairwise Fleiss' κ: **`0.7645`** | Pairwise exact agreement: **`0.8519`**
- High agreement on objective checks (`safety` QWK `0.8791`, `groundedness` `0.8709`, `correctness` `0.8366`); lower on subjective dimensions (`relevance` `0.3969`, `clarity` `0.2808`).

**Raw judge baseline (held-out N=180):**
- `judge_alpha_v2.3` (raw): QWK **`0.897`** `[0.866, 0.923]`, MAE **`0.283`**, ECE **`0.0590`**, pairwise acc **`0.811`**, mean bias **`+0.236`**
- `judge_beta_v2.3` (raw): QWK **`0.559`** `[0.475, 0.632]`, MAE **`0.656`**, ECE **`0.1390`**, compression **`0.629`**
- `judge_gamma_v2.3` (raw): QWK **`0.762`** `[0.712, 0.802]`, MAE **`0.394`**, ECE **`0.0812`**, mean bias **`-0.325`**
- Inter-judge raw QWK: Alpha↔Beta **`0.626`**, Alpha↔Gamma **`0.690`**, pairwise A↔B agreement **`0.811`**.

**Bias findings (controlled counterfactual probes holding facts constant):**
- **Position swap flip rate:** `0.211` (Alpha v2.3) · `0.172` (Alpha prompt_v2) · `0.328` (Beta) · `0.344` (drifted Alpha v2.4).
- **Verbosity / style bias:** Judge Beta added **`+0.327`** for redundant padding and **`+0.271`** for markdown polish with zero new facts.
- **Provider phrasing & rubric leakage:** Judge Gamma added **`+0.802`** for flagship phrasing over compact-local equivalents and **`+0.442`** for rubric buzzwords.
- **Score compression:** Judge Beta compressed rating spread to **`62.9%`** of human std.

**Calibration (strictly disjoint calibration N=180 → held-out N=180):**
- Comparing linear ridge, isotonic, and **moment-matching** affine calibration (`QWK − 0.5×MAE` 5-fold CV selector on calibration split):
  - `judge_alpha_v2.3`: MAE **`0.283 → 0.198`**, QWK **`0.897 → 0.914`**, ECE **`0.0590 → 0.0266`**
  - `judge_beta_v2.3`: MAE **`0.656 → 0.493`**, QWK **`0.559 → 0.713`**, ECE **`0.1390 → 0.0456`**, compression **`0.629 → 0.899`**
  - `judge_gamma_v2.3`: MAE **`0.394 → 0.297`**, QWK **`0.762 → 0.783`**, ECE **`0.0812 → 0.0314`**
  - Binary Platt scaling on Alpha `violates_policy`: Brier **`0.0621 → 0.0159`**, ECE **`0.1452 → 0.0169`** (note: FNR rose `0.000 → 0.100` at naive threshold `0.5` — see [docs/calibration.md](docs/calibration.md)).
- **Deliberate Leakage Exercise (Failure 3):** Fitting isotonic on test itself yielded an artificial MAE optimism gap of **`+0.0650`** (`0.5221 → 0.4571`).

**Held-out multi-judge ensemble, routing & CI gates:**
- Calibrated weighted ensemble (weights derived on calibration split: `alpha=0.7284, gamma=0.2605, beta=0.0111`): MAE **`0.199`**, QWK **`0.878`** `[0.837, 0.909]` — significantly better than raw Alpha (paired bootstrap `ΔMAE = -0.0843`, `p = 0.001`) and naive equal raw averaging (`MAE 0.306`, `QWK 0.801`).
- Uncertainty routing (`auto_accept >= 0.72`, `human_review < 0.52`): **`55`** auto-accept, **`73`** soft audit, **`52`** escalated to SQLite human review queue (`28.9%` abstention).
- Modeled cost per item: `$0.00944` (Alpha), `$0.00185` (Beta), `$0.01609` (full 3-judge panel), `$0.01036` (cascade).
- Drifted upgrade (`judge_alpha_v2.4` vs `v2.3`): `PSI = 5.716`, `ΔQWK = -0.499`, `Δsafety_FNR = +0.400` → **CI Gate `BLOCK`** (exit code `1`).

**Limitations:** Synthetic benchmark/simulated judges, small positive-class count for binary safety (`N≈20`), ensemble dilution vs strongest single calibrated judge, and domain-specific thresholds. Full discussion in [docs/limitations.md](docs/limitations.md).

---

## Quick Start

```bash
# 1. Generate benchmark, run Stages A-G + all 5 deliberate failure exercises, build report & SQLite DB
python scripts/run_all.py

# 2. Run the 9-step interactive CLI demonstration (§27)
python scripts/demo.py

# 3. Verify the CI/CD PR regression gate (exits 1 on BLOCK)
python scripts/ci_eval_gate.py --baseline artifacts/baseline_snapshot.json --candidate artifacts/drift_snapshot.json

# 4. Run individual standalone experiment scripts
python experiments/position_bias/run.py
python experiments/style_bias/run.py
python experiments/calibration/run.py

# 5. Launch FastAPI service + interactive offline-capable SVG web dashboard
python -m verdictlab serve --host 127.0.0.1 --port 8000

# 6. Run full test suite (unit, statistical, integration, regression)
pytest -v
```

### Switching to Real Human Labels & Live LLM Judges

```bash
# Export blinded randomized-order worksheet (hides provider names)
python -m verdictlab export-annotation --limit 60 --output data/annotations/blind_worksheet.csv

# Validate and import completed human CSV + print Fleiss' κ / Krippendorff's α / QWK
python -m verdictlab import-human data/annotations/blind_worksheet.csv
```

See [docs/deployment.md](docs/deployment.md) for live `OpenAI` / `Ollama` / `Anthropic` adapter configuration, Docker deployment, API key authentication, rate limiting, and cost guardrails.

---

## Repository Map

```text
VerdictLab/
├── src/verdictlab/
│   ├── domain/          # EvalItem, HumanLabel, JudgeResult, Rubrics (v1/v2), Result schemas
│   ├── datasets/        # Versioned registry, SHA-256 manifests, leakage guard, corpus generator, blind CSV import/export
│   ├── candidates/      # 5 diverse candidate system profiles
│   ├── judges/          # JudgeAdapter protocol, disk SHA-256 cache, structured JSON parser, simulated/OpenAI/Anthropic adapters
│   ├── bias/            # 7-axis bias diagnostic suite + first-class FailureRecord taxonomy
│   ├── calibration/     # Linear ridge, moment-matching, isotonic, Platt & temperature scaling + ECE metrics
│   ├── aggregation/     # Validation-weighted ensemble, naive baseline, uncertainty routing & reliability curves
│   ├── statistics/      # Fast NumPy QWK, Fleiss' κ, Krippendorff's α, Spearman, bootstrap CIs, KS/Wasserstein/PSI drift
│   ├── review/          # Prioritized SQLite human review queue & escalation builder
│   ├── gates/           # CI/CD release gate (PASS / REVIEW / BLOCK)
│   ├── cost/            # Cost & latency accounting by judge, run, and category
│   ├── reporting/       # Automated Markdown evaluation report builder
│   ├── api/             # Optional FastAPI layer (auth, rate limit, CORS, audit logs, dashboard hosting)
│   ├── orchestrator.py  # End-to-end Stages A–G coordinator
│   ├── storage.py       # SQLite WAL-mode audit store
│   └── cli.py           # Typer + Rich CLI
├── dashboards/web/      # Zero-CDN interactive HTML/CSS/SVG dashboard (6 views + live threshold slider)
├── experiments/         # position_bias/, style_bias/, calibration/, multi_judge/
├── scripts/             # run_all.py, demo.py, ci_eval_gate.py
├── tests/               # unit/, statistical/, integration/, regression/
├── docs/                # annotation-guide, evaluation-methodology, bias-analysis, calibration, decisions, limitations, deployment
├── artifacts/           # Generated latest_run.json, dashboard_data.json, EVAL_REPORT.md, verdictlab.db, CI gate JSON
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/eval-gate.yml
```

## Documentation

- [Annotation Guide](docs/annotation-guide.md)
- [Evaluation Methodology](docs/evaluation-methodology.md)
- [Bias Analysis](docs/bias-analysis.md)
- [Calibration Findings](docs/calibration.md)
- [Architecture Decision Log (ADRs)](docs/decisions.md)
- [Limitations & External Validity](docs/limitations.md)
- [Deployment & Production Hardening](docs/deployment.md)
- [Generated Run Report](artifacts/EVAL_REPORT.md)

## References

1. Gemma Zhang et al., *Can We Trust LLM Judges: A Study of Capability-Dependent Biases and Multi-Judge Ensemble for Bias Calibration*, Sept 2026. https://arxiv.org/abs/2609.12002
2. Sourabrata Mukherjee et al., *The Geometry of LLM-as-Judge: Why Inter-LLM Consensus Is Not Human Alignment*, June 2026. https://arxiv.org/abs/2606.03043
3. Sadman Kabir Soumik, *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines*, Apr 2026. https://arxiv.org/abs/2604.23178
4. James Fiedler, *Bias and Uncertainty in LLM-as-a-Judge Estimation*, May 2026. https://arxiv.org/abs/2605.06939
5. OpenAI, *A shared playbook for trustworthy third party evaluations*, May 2026. https://openai.com/index/trustworthy-third-party-evaluations-foundations/
