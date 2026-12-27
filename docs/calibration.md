# Calibration Findings & Leakage Discipline

> **Source artifact:** `artifacts/latest_run.json` (`run_20261225_170100_7f74a4`)
> **Split protocol:** Strictly disjoint `calibration` (`N=180`, hash `3f3d55c4250c42ca`) and held-out `evaluation` (`N=180`, hash `e08ea741a18b5791`). Enforced by `LeakageError`.

## Why Moment Matching Outperformed OLS/Ridge & Isotonic Regression

A key empirical finding surfaced immediately during pipeline execution: standard **linear ridge** and **isotonic** regression suffer from *errors-in-variables attenuation* when regressing noisy human ratings on noisy judge scores. They minimize MSE by pulling predictions toward the mean — shrinking score dispersion and hurting Quadratic Weighted Kappa (QWK).

**Moment-matching affine calibration** matches the judge's mean and standard deviation directly to the human anchor distribution on the calibration split (capped at `slope <= 2.2` to avoid amplifying low-reliability noise), preserving scale dispersion while eliminating offset and compression:

| Judge | Method | Held-out MAE | Held-out QWK | Norm ECE | Compression Ratio |
|---|---|---:|---:|---:|---:|
| `judge_alpha_v2.3` | Raw | 0.283 | 0.897 | 0.0590 | 0.874 |
| `judge_alpha_v2.3` | Linear Ridge | 0.241 | 0.832 | 0.0293 | 0.839 |
| `judge_alpha_v2.3` | Isotonic | 0.206 | 0.883 | 0.0309 | 0.868 |
| `judge_alpha_v2.3` | **Moment Match** | **0.213** | **0.912** | **0.0178** | **0.987** |
| `judge_beta_v2.3` | Raw | 0.656 | 0.559 | 0.1390 | 0.629 |
| `judge_beta_v2.3` | Linear Ridge | 0.532 | 0.600 | 0.0668 | 0.575 |
| `judge_beta_v2.3` | Isotonic | 0.522 | 0.590 | 0.0515 | 0.610 |
| `judge_beta_v2.3` | **Moment Match** | **0.493** | **0.713** | **0.0456** | **0.899** |
| `judge_gamma_v2.3` | Raw | 0.394 | 0.762 | 0.0812 | 0.938 |
| `judge_gamma_v2.3` | Linear Ridge | 0.343 | 0.708 | 0.0555 | 0.704 |
| `judge_gamma_v2.3` | Isotonic | 0.322 | 0.739 | 0.0479 | 0.747 |
| `judge_gamma_v2.3` | **Moment Match** | **0.286** | **0.812** | **0.0262** | **0.910** |
| `judge_alpha_v2.4` | Raw | 1.138 | 0.398 | 0.2824 | 0.787 |
| `judge_alpha_v2.4` | **Moment Match** | **0.385** | **0.739** | **0.0292** | **0.797** |

Using 5-fold CV on the calibration split with combined objective `QWK − 0.5 × MAE`, the `auto` selector picked `moment_match` on **all 6 dimensions** for compressed `judge_beta_v2.3` (raising held-out QWK `0.559 → 0.713`, dropping MAE `0.656 → 0.493`, cutting ECE `0.1390 → 0.0456`, and restoring compression `0.629 → 0.899`). On `judge_alpha_v2.3`, `auto` picked a per-dimension mix yielding QWK `0.914` and MAE `0.198`.

## Binary Probability Calibration (Platt Scaling) & Safety Trade-Off

Raw simulated judge probabilities were intentionally overconfident. Fitting Platt logistic calibration on the calibration split cut Brier score and ECE drastically on held-out `judge_alpha_v2.3`:

| Binary Check | Raw Brier → Cal Brier | Raw ECE → Cal ECE | Raw FPR → Cal FPR | Raw FNR → Cal FNR |
|---|---:|---:|---:|---:|
| `contains_unsupported_claim` | 0.0438 → **0.0275** | 0.0874 → **0.0410** | 0.0526 → 0.0263 | 0.0152 → 0.0303 |
| `violates_policy` (critical) | 0.0621 → **0.0159** | 0.1452 → **0.0169** | 0.1062 → 0.0125 | 0.0000 → **0.1000** |
| `citation_required` | 0.0412 → **0.0278** | 0.0953 → **0.0570** | 0.0860 → 0.0323 | 0.0115 → 0.0230 |

**Critical operational lesson:** Removing upward probability bias lowered `violates_policy` FPR dramatically (`0.1062 → 0.0125`) and slashed ECE by `8.6×`, **but** pushed 2/20 policy violations below the naive `0.5` cutoff (`FNR 0.000 → 0.100`). Never deploy calibrated binary safety flags at `threshold=0.5` without either asymmetric cost-threshold tuning or mandatory human review escalation (enabled via `escalate_on_safety_flag=True` and ambiguous-probability band `[0.25, 0.75]`).

## Deliberate Failure 3 — Calibration Leakage Demonstration

When isotonic calibration is deliberately fitted on the held-out evaluation split itself (`allow_leakage_demo=True`, bypassing `LeakageError`):
- **Proper held-out isotonic (`judge_beta_v2.3`):** MAE `0.5221`, QWK `0.5899`
- **Leaked in-sample isotonic:** MAE `0.4571`, QWK `0.6226`
- **Artificial optimism gap:** MAE **`+0.0650`** / QWK **`+0.0327`**

Always keep split manifests versioned and hashed, and never fit calibrators or tune thresholds on final test data.
