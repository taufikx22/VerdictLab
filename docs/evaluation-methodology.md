# Evaluation Methodology

VerdictLab treats an LLM-as-a-Judge as a fallible measurement instrument, not ground truth. Every run executes seven explicit stages (A–G) with content-addressed SHA-256 hashes covering datasets, splits, rubrics, judge configurations, and fitted calibrators.

## Evaluation Modes

1. **Pointwise scoring (1–5):** Six rubric dimensions aggregated by normalized weights (`support_v2`), always storing both `raw_*` and `calibrated_*` values.
2. **Pairwise comparison (`A` / `B` / `tie`):** Canonicalized after un-swapping presentation order so `(A, B)` and `(B, A)` can be compared directly.
3. **Binary policy checks:** Probability + boolean predictions (`contains_unsupported_claim`, `violates_policy`, `citation_required`) enabling FPR/FNR, Brier score, and Platt/temperature calibration.

## Pipeline Stages

| Stage | Purpose | Leakage Control |
|---|---|---|
| **A — Human baseline** | Fleiss' κ, Krippendorff's α (nominal & ordinal), pairwise Cohen's QWK, Spearman ρ | Establishes subjectivity ceiling prior to judging |
| **B — Raw judge evaluation** | Score held-out split with uncalibrated judges + inter-judge agreement | Raw outputs immutable and persisted separately |
| **C — Bias diagnostics** | Position swap (A↔B), matched counterfactual probes (verbosity, style, provider, rubric leakage), score compression, capability-tier error gap | Facts strictly held constant across pairs |
| **D — Calibration** | Fit linear ridge / isotonic score calibrators + Platt / temperature binary calibrators strictly on calibration split (N=180) | `LeakageError` raised on any ID overlap with test |
| **E — Held-out & OOD evaluation** | Apply fitted calibrators to untouched test split (N=180) and unseen category `data_migration_recovery` (N=60) | Test set never touched during fitting or weight selection |
| **F — Multi-judge ensemble & routing** | Compare single judges, naive equal raw ensemble, validation-weighted calibrated ensemble, and cascaded cheap→heavy evaluation; route uncertain/safety cases to SQLite human review queue | Ensemble weights derived solely from calibration-set MAE & QWK |
| **G — Drift & CI release gate** | Two-sample KS test, Wasserstein distance, PSI, paired bootstrap significance tests (v2.3 vs v2.4 and prompt_v1 vs prompt_v2) → `PASS` / `REVIEW` / `BLOCK` | Non-parametric 1,000-resample seeded bootstrap CIs |

## Statistical Choices by Data Type

- **Nominal multi-rater labels (binary / pairwise):** Fleiss' κ and Krippendorff's α (nominal).
- **Ordinal ratings (1–5 rubric):** Quadratic Weighted Cohen's κ (QWK), Krippendorff's α (ordinal), Spearman ρ, plus MAE/RMSE on weighted composites.
- **Calibration quality:** Binary Expected Calibration Error (ECE), Brier score, normalized continuous score ECE, and score compression ratio (`std(judge) / std(human)`).
- **Uncertainty:** Non-parametric seeded bootstrap 95% CIs (`n_bootstrap=1000`) and paired bootstrap hypothesis tests for comparing raw vs calibrated, single vs ensemble, and judge version upgrades.
- **Distribution drift:** Kolmogorov–Smirnov two-sample statistic, Earth Mover's (Wasserstein) distance, and Population Stability Index (PSI).
