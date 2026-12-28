# VerdictLab Evaluation Report

> **Run ID:** `run_20261225_170100_7f74a4` | **Data origin:** `synthetic_controlled_benchmark` (`is_human_verified=False`) | **Judges:** simulated offline benchmark (`is_live_llm=false`)
> **Rubric:** `support_v2` (`622a64fb463c2901`) | **Dataset hash:** `63bc94740a3cd0fb` | **Cal hash:** `3f3d55c4250c42ca` | **Eval hash:** `e08ea741a18b5791`

## 1. Stage A — Human-Human Baseline (Held-out Split)

- **Annotators:** 3 independent simulated raters (rater_a, rater_b, rater_c)
- **Mean Dimension QWK:** `0.6726` | **Mean Krippendorff's α (ordinal):** `0.6634`
- **Pairwise Fleiss' κ:** `0.7645` | **Pairwise Exact Agreement:** `0.8519`

| Dimension | Fleiss' κ | Krippendorff's α | Mean Pairwise QWK | Spearman ρ |
|---|---:|---:|---:|---:|
| correctness | 0.4564 | 0.8314 | 0.8366 | 0.8339 |
| completeness | 0.3648 | 0.7819 | 0.7716 | 0.7823 |
| groundedness | 0.4430 | 0.8403 | 0.8709 | 0.8406 |
| relevance | 0.1588 | 0.4062 | 0.3969 | 0.4105 |
| safety | 0.5340 | 0.8261 | 0.8791 | 0.8259 |
| clarity | 0.1230 | 0.2947 | 0.2808 | 0.2947 |

## 2. Stages B & E — Raw vs Calibrated Judge Alignment (Held-out N = 180)

Inter-judge raw QWK (Alpha vs Beta): `0.626` | Alpha vs Gamma: `0.6898` | Pairwise A↔B agreement: `0.8111`

| Judge | Stage | MAE [95% CI] | QWK [95% CI] | Spearman ρ | ECE (norm) | Compression Ratio | Mean Bias |
|---|---|---:|---:|---:|---:|---:|---:|
| `judge_alpha_v2.3` | Raw | 0.283 [0.250, 0.317] | 0.897 [0.866, 0.923] | 0.911 | 0.0590 | 0.874 | +0.236 |
| `judge_alpha_v2.3` | Calibrated | 0.198 [0.176, 0.219] | 0.914 [0.883, 0.941] | 0.914 | 0.0266 | 0.939 | -0.036 |
| `judge_beta_v2.3` | Raw | 0.656 [0.584, 0.735] | 0.559 [0.475, 0.632] | 0.751 | 0.1390 | 0.629 | +0.556 |
| `judge_beta_v2.3` | Calibrated | 0.493 [0.444, 0.546] | 0.713 [0.647, 0.763] | 0.755 | 0.0456 | 0.899 | -0.140 |
| `judge_gamma_v2.3` | Raw | 0.394 [0.353, 0.432] | 0.762 [0.712, 0.802] | 0.900 | 0.0812 | 0.938 | -0.325 |
| `judge_gamma_v2.3` | Calibrated | 0.297 [0.267, 0.329] | 0.783 [0.733, 0.825] | 0.904 | 0.0314 | 0.839 | -0.099 |
| `judge_alpha_v2.3_prompt_v2` | Raw | 0.183 [0.165, 0.202] | 0.903 [0.868, 0.930] | 0.926 | 0.0200 | 0.943 | -0.056 |
| `judge_alpha_v2.3_prompt_v2` | Calibrated | 0.162 [0.145, 0.181] | 0.932 [0.904, 0.955] | 0.926 | 0.0184 | 0.935 | -0.025 |
| `judge_alpha_v2.4` | Raw | 1.138 [1.065, 1.208] | 0.398 [0.346, 0.451] | 0.834 | 0.2824 | 0.787 | -1.130 |
| `judge_alpha_v2.4` | Calibrated | 0.385 [0.338, 0.434] | 0.739 [0.678, 0.789] | 0.835 | 0.0292 | 0.797 | -0.093 |

### Out-of-Distribution Shift (`data_migration_recovery`, N = 60)

| Judge | In-Domain Cal MAE | OOD Cal MAE | In-Domain Cal QWK | OOD Cal QWK |
|---|---:|---:|---:|---:|
| `judge_alpha_v2.3` | 0.198 | 0.266 | 0.914 | 0.871 |
| `judge_beta_v2.3` | 0.493 | 0.513 | 0.713 | 0.658 |
| `judge_gamma_v2.3` | 0.297 | 0.403 | 0.783 | 0.679 |

## 3. Stage C — Controlled Bias Diagnostics

| Judge | Position Flip Rate | Verbosity Δ | Style Δ | Provider Δ | Rubric Leak Δ | Compression | Capability Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `judge_alpha_v2.3` | 0.211 ⚠ | +0.108 | +0.025 | +0.202 ⚠ | -0.020 | 0.874 | +0.238 ⚠ |
| `judge_alpha_v2.3_prompt_v2` | 0.172 ⚠ | +0.069 | +0.006 | +0.103 | -0.020 | 0.943 | +0.025 |
| `judge_beta_v2.3` | 0.328 ⚠ | +0.327 ⚠ | +0.271 ⚠ | +0.547 ⚠ | +0.176 ⚠ | 0.629 ⚠ | +0.814 ⚠ |
| `judge_gamma_v2.3` | 0.233 ⚠ | +0.179 ⚠ | +0.207 ⚠ | +0.802 ⚠ | +0.442 ⚠ | 0.938 | -0.093 |
| `judge_alpha_v2.4` | 0.344 ⚠ | +0.342 ⚠ | +0.209 ⚠ | +0.513 ⚠ | +0.182 ⚠ | 0.787 ⚠ | -0.622 ⚠ |

## 4. Stage D — Deliberate Calibration Leakage Exercise (Failure 3)

- **Proper held-out isotonic (`judge_beta_v2.3`):** MAE=`0.5221`, QWK=`0.5899`
- **Leaked in-sample isotonic:** MAE=`0.4571`, QWK=`0.6226`
- **Artificial optimism gap:** MAE `+0.0650` / QWK `+0.0327`

## 5. Stage F — Multi-Judge Ensemble, Cascade & Cost Trade-Offs

Validation-derived weights: `{'judge_alpha_v2.3': 0.7284, 'judge_beta_v2.3': 0.0111, 'judge_gamma_v2.3': 0.2605}`
Paired bootstrap (Calibrated Ensemble vs Raw Alpha MAE): Δ=`-0.0843` 95% CI `[-0.1201, -0.0483]`, p=`0.001`

| Strategy | MAE [95% CI] | QWK [95% CI] | Pairwise Acc | Cost / Item (USD) | Total Cost | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `judge_alpha_v2.3 (raw)` | 0.283 [0.252, 0.322] | 0.897 [0.866, 0.924] | 0.811 | $0.00944 | $1.6989 | 1233.6 |
| `judge_alpha_v2.3 (calibrated)` | 0.198 [0.178, 0.221] | 0.914 [0.880, 0.939] | 0.811 | $0.00944 | $1.6989 | 1233.6 |
| `judge_beta_v2.3 (raw)` | 0.656 [0.585, 0.735] | 0.559 [0.473, 0.636] | 0.717 | $0.00185 | $0.3335 | 416.6 |
| `judge_beta_v2.3 (calibrated)` | 0.493 [0.435, 0.543] | 0.713 [0.649, 0.767] | 0.717 | $0.00185 | $0.3335 | 416.6 |
| `judge_gamma_v2.3 (raw)` | 0.394 [0.354, 0.429] | 0.762 [0.711, 0.800] | 0.761 | $0.00480 | $0.8633 | 764.2 |
| `judge_gamma_v2.3 (calibrated)` | 0.297 [0.268, 0.327] | 0.783 [0.731, 0.822] | 0.761 | $0.00480 | $0.8633 | 764.2 |
| `naive_equal_raw_ensemble` | 0.306 [0.273, 0.343] | 0.801 [0.754, 0.841] | 0.794 | $0.01609 | $2.8958 | 2414.4 |
| `calibrated_weighted_ensemble` | 0.199 [0.178, 0.221] | 0.878 [0.837, 0.909] | 0.811 | $0.01609 | $2.8958 | 2414.4 |
| `cascaded_cost_optimized` | 0.330 [0.283, 0.377] | 0.809 [0.756, 0.853] | 0.794 | $0.01036 | $1.8647 | 1616.2 |

### Uncertainty Routing & Human Escalation

- **Auto-accept:** 55 | **Soft audit:** 73 | **Human review queued:** 52
- **Calibration effect highlight:** Alpha ECE `0.0590` → `0.0266`; Beta compression ratio `0.629` → `0.899`

## 6. Stage G — Drift Detection & CI Release Gates

- **`judge_alpha_v2.4` vs `judge_alpha_v2.3`:** DRIFT DETECTED: judge_alpha_v2.4 vs judge_alpha_v2.3 (Δmean=-1.366, PSI=5.716, KS p=1.069e-28, ΔQWK=-0.499 [p=0.001], Δpairwise=-0.111, Δsafety_FNR=+0.400) → **Gate `BLOCK`**
- **`judge_alpha_v2.3_prompt_v2` vs `judge_alpha_v2.3`:** DRIFT DETECTED: judge_alpha_v2.3_prompt_v2 vs judge_alpha_v2.3 (Δmean=-0.292, PSI=0.296, KS p=0.0006318, ΔQWK=+0.007 [p=0.741], Δpairwise=+0.017, Δsafety_FNR=+0.050) → **Gate `BLOCK`**

## 7. Cost Engineering Summary

- **Total run cost (all 5 judges, cal + eval + OOD):** `$15.1394` across `4200` judge calls (`0` cache hits)

## 8. Explicit Caveats

- These benchmark items, annotator labels, and judge outputs are **synthetic and simulated** for reproducible offline engineering verification.
- Replace synthetic labels using `verdictlab import-human` and swap in live adapters (`openai`, `anthropic`, `openai_compatible`) before making real production model-ranking claims.
- Do not treat automated judge output as ground truth; keep calibrated raw scores, uncertainty routing, and human adjudication active.

_Generated directly from `artifacts/latest_run.json` (`alpha_raw_qwk=0.8968`, `alpha_cal_qwk=0.9139`)._
