# Architecture & Research Decision Log

Per the project engineering discipline (§29), major design choices are recorded explicitly so reviewers can inspect alternatives, empirical motivation, and known trade-offs.

> **Owner sign-off note:** When adapting VerdictLab from the synthetic offline benchmark to a real production dataset, the project owner should independently review and confirm the final rubric weights, calibration method, escalation thresholds, and experimental conclusions.

---

## ADR-001: Narrow Enterprise Technical Support Domain + 6-Dimension Rubric

- **Decision:** Narrow v1 to enterprise technical support answers across 5 in-domain categories + 1 held-out OOD category, evaluated on 6 rubric dimensions (`correctness`, `completeness`, `groundedness`, `relevance`, `safety`, `clarity`) and 3 binary policy checks.
- **Alternatives considered:** General open-ended chat evaluation; 15–20 fine-grained dimensions; single scalar 1–10 score.
- **Choice:** Narrow domain with 6 weighted dimensions + separate binary checks.
- **Evidence:** Too many dimensions increase annotator noise; a single scalar masks safety violations behind eloquent phrasing.
- **Known trade-off:** Narrower domain limits immediate generalization to creative writing or math proofs without a new rubric version.

## ADR-002: Immutable Raw Scores Alongside Calibrated Scores

- **Decision:** Never overwrite `raw_scores`, `raw_composite`, or `raw_binary_probs` during calibration.
- **Alternatives considered:** Overwrite scores in place after fitting calibrator.
- **Choice:** Persist both `raw_*` and `calibrated_*` fields plus `calibration_version` and `training_set_hash`.
- **Evidence:** Auditing calibration behavior, compression shifts, and upgrade drift requires inspecting the raw distribution directly.
- **Known trade-off:** Slightly larger storage footprint per `JudgeResult`.

## ADR-003: Interpretable Calibration (Linear Ridge / Isotonic + Platt / Temperature)

- **Decision:** Start with regularized linear regression and monotonic isotonic regression for scores, plus Platt logistic / temperature scaling for binary probabilities.
- **Alternatives considered:** Neural calibration head; XGBoost meta-judge; black-box post-hoc stackers.
- **Choice:** `auto` 5-fold CV selector on the calibration split choosing between `linear` and `isotonic`, plus `platt` logistic calibration for binary policy checks.
- **Evidence:** Small calibration sets (N=180) overfit expressive non-monotonic models rapidly; monotonic/affine mappings remain inspectable and respect rubric ordering.
- **Known trade-off:** Cannot correct non-monotonic judge bugs or multi-feature interactions (e.g., verbosity bias itself still requires prompt hardening and bias monitoring).

## ADR-004: Validation-Derived Reliability Weighting (Over Reputation or Majority Vote)

- **Decision:** Weight multi-judge ensembles via tempered softmax over calibration-split `QWK - 0.85 * MAE`.
- **Alternatives considered:** Equal majority vote; manually assigning weights by vendor reputation; optimizing weights on the test split.
- **Choice:** Automated reliability weights derived strictly on the calibration split, compared transparently against equal unweighted raw averaging and single judges.
- **Evidence:** Literature (Zhang et al., 2026; Mukherjee et al., 2026) shows strong inter-judge consensus does not guarantee human alignment, and test-split tuning introduces leakage.
- **Known trade-off:** Requires maintaining a representative calibration set whenever judge models are replaced.

## ADR-005: Hardened Split Guard & Deliberate Failure Harness

- **Decision:** Enforce disjoint calibration vs evaluation IDs inside both `DatasetBundle.verify_disjoint_splits()` and `FittedJudgeCalibrator.fit()`, raising `LeakageError` unless `allow_leakage_demo=True` is passed explicitly.
- **Alternatives considered:** Rely purely on developer discipline in scripts.
- **Choice:** Structural code-level guard paired with an explicit leakage demonstration exercise.
- **Evidence:** Calibration leakage is one of the easiest ways to inflate reported judge alignment unintentionally.
- **Known trade-off:** Requires separate split manifests whenever importing new human annotations.

## ADR-006: Offline-First Zero-CDN Dashboard & Simulated Default Mode

- **Decision:** Provide deterministic simulated judge profiles + real OpenAI/OpenAI-compatible/Anthropic adapters behind one `JudgeAdapter` protocol, and render an offline-capable SVG/HTML dashboard served by FastAPI.
- **Alternatives considered:** Require paid live API keys to run any test or demo; require a Node/npm build step and external CDN charting libraries.
- **Choice:** Synthetic benchmark with explicit provenance tags (`data_origin="synthetic_controlled_benchmark"`, `is_human_verified=false`, `is_live_llm=false`) + mocked HTTP unit tests for live adapters + zero-dependency SVG charts.
- **Evidence:** Guarantees reproducible CI gates, zero surprise API spend, and instant visual inspection anywhere.
- **Known trade-off:** Simulated findings validate infrastructure and statistical behavior, **not** empirical rankings of specific commercial LLM vendors.

## ADR-007: Audit-Safe Structured Justifications (No Hidden Chain-of-Thought)

- **Decision:** Prompt judges for concise JSON `justification{summary, evidence_citations, detected_issues, criterion_notes}` and explicitly forbid storing hidden chain-of-thought traces.
- **Alternatives considered:** Store raw reasoning tokens/CoT verbatim.
- **Choice:** Bounded, schema-validated justification fields.
- **Evidence:** Keeps audit logs readable, avoids persisting sensitive/unintended internal reasoning, and enforces consistent JSON parsing across providers.
- **Known trade-off:** Less verbose debugging context on unusual live-model parse failures.
