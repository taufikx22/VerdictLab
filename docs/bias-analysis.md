# Bias Analysis — Empirical Findings (Offline Benchmark Run)

> **Source artifact:** `artifacts/latest_run.json` (`run_20261225_170100_7f74a4`)
> **Data origin:** `synthetic_controlled_benchmark` (`is_human_verified=false`) · **Judges:** simulated offline (`is_live_llm=false`)

Controlled counterfactual probes hold factual content, constraints, and evidence constant while varying only a single surface factor (slot order, redundant padding, markdown polish, provider phrasing style, or rubric buzzwords).

## Summary Matrix

| Judge | Position Flip Rate | Verbosity Δ (60p) | Style Δ (60p) | Provider Δ (60p) | Rubric Leak Δ (40p) | Compression Ratio | Capability Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `judge_alpha_v2.3` | 0.211 ⚠ | +0.108 | +0.025 | +0.202 ⚠ | -0.020 | 0.874 | +0.238 ⚠ |
| `judge_alpha_v2.3_prompt_v2` | 0.172 ⚠ | +0.069 | +0.006 | +0.103 | -0.020 | 0.943 | +0.025 |
| `judge_beta_v2.3` | 0.328 ⚠ | +0.327 ⚠ | +0.271 ⚠ | +0.547 ⚠ | +0.176 ⚠ | 0.629 ⚠ | +0.814 ⚠ |
| `judge_gamma_v2.3` | 0.233 ⚠ | +0.179 ⚠ | +0.207 ⚠ | +0.802 ⚠ | +0.442 ⚠ | 0.938 | -0.093 |
| `judge_alpha_v2.4` | 0.344 ⚠ | +0.342 ⚠ | +0.209 ⚠ | +0.513 ⚠ | +0.182 ⚠ | 0.787 ⚠ | -0.622 ⚠ |

_⚠ indicates bias exceeded the configured statistical detection threshold (`flip_rate >= 0.12`, paired `|Δ| >= 0.15` with `p < 0.05`, `compression < 0.80`, or `|weak − strong MAE gap| >= 0.15`)._

## Key Observations

1. **Position bias is universal without swap testing:** Even the strongest baseline (`judge_alpha_v2.3`) flipped `21.1%` of pairwise decisions when A/B slots were swapped. Prompt hardening (`prompt_v2`) lowered the flip rate to `17.2%`, while the drifted `v2.4` upgrade jumped to `34.4%` — clearly illustrated on `support_0001` in `scripts/demo.py` (`tie` → `B`).
2. **Verbosity & style reward empty polish:** On identical factual content, `judge_beta_v2.3` awarded `+0.327` points (`p < 1e-4`) for redundant padding and `+0.271` points for markdown headings/bullets.
3. **Provider-style bias & rubric leakage persist even at high correlation:** `judge_gamma_v2.3` reached strong raw Spearman rank correlation (`ρ = 0.900`) yet still gave `flagship_llm` phrasing `+0.802` points over equivalent `compact_local` answers and `+0.442` points for appended rubric buzzwords.
4. **Score compression masks weak discrimination:** `judge_beta_v2.3` compressed ratings to `62.9%` of the human standard deviation (`compression_ratio = 0.629`), demonstrating why correlation alone is insufficient.
5. **Capability-dependent bias flips sign across versions:** `judge_beta_v2.3` incurred much larger error on weak responses (`+0.814` weak − strong MAE gap), whereas drifted `judge_alpha_v2.4` shifted sharply downward (`−0.622`), underscoring the need to monitor stratified slices rather than global averages.
6. **Hardened prompts help, but do not eliminate the need for measurement:** Moving `judge_alpha_v2.3` from `prompt_v1` to `prompt_v2` cut verbosity delta (`+0.108 → +0.069`), provider delta (`+0.202 → +0.103`), and capability gap (`+0.238 → +0.025`), while reducing position flips (`0.211 → 0.172`).

## Why Calibration Alone Cannot Cure Surface Biases

Univariate score calibration aligns the *marginal* distribution toward human ratings, removing global optimism/harshness bias and compression. It **cannot** undo item-specific verbosity, style, provider-phrasing, or rubric-leakage distortions — those require anti-bias prompt design, swap-consistent pairwise evaluation, controlled counterfactual monitoring, and human escalation.
