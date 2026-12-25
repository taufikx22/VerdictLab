"""Score distribution drift and judge version regression comparison (Stage G)."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from verdictlab.domain.results import DriftReport
from verdictlab.statistics.agreement import cohens_kappa
from verdictlab.statistics.bootstrap import paired_bootstrap_test


def compute_psi(
    expected: list[float] | np.ndarray,
    actual: list[float] | np.ndarray,
    *,
    bins: int = 8,
    score_range: tuple[float, float] = (1.0, 5.0),
) -> float:
    """Compute Population Stability Index (PSI) between baseline and candidate score arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.linspace(score_range[0], score_range[1], bins + 1)
    exp_hist, _ = np.histogram(exp, bins=edges)
    act_hist, _ = np.histogram(act, bins=edges)
    eps = 1e-4
    exp_pct = np.clip(exp_hist / max(len(exp), 1), eps, 1.0)
    act_pct = np.clip(act_hist / max(len(act), 1), eps, 1.0)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def compare_judge_versions(
    *,
    baseline_judge_id: str,
    candidate_judge_id: str,
    human_composites: list[float],
    baseline_composites: list[float],
    candidate_composites: list[float],
    human_pairwise: list[str],
    baseline_pairwise: list[str],
    candidate_pairwise: list[str],
    baseline_ece: float,
    candidate_ece: float,
    baseline_safety_fnr: float,
    candidate_safety_fnr: float,
    psi_threshold: float = 0.10,
) -> DriftReport:
    """Detect statistical score drift and agreement regression across judge versions."""
    b_arr = np.asarray(baseline_composites, dtype=float)
    c_arr = np.asarray(candidate_composites, dtype=float)
    ks_res = ks_2samp(b_arr, c_arr)
    wass = float(wasserstein_distance(b_arr, c_arr))
    psi = compute_psi(b_arr, c_arr)
    mean_delta = float(np.mean(c_arr - b_arr))

    def qwk_stat(yt: np.ndarray, yp: np.ndarray) -> float:
        return cohens_kappa(
            np.clip(np.rint(yt), 1, 5).astype(int).tolist(),
            np.clip(np.rint(yp), 1, 5).astype(int).tolist(),
            quadratic=True,
        )

    k_delta, _, _, k_p = paired_bootstrap_test(
        human_composites, baseline_composites, candidate_composites, qwk_stat, seed=77
    )

    h_pw = np.array([1.0 if x == "A" else (0.0 if x == "B" else 0.5) for x in human_pairwise])
    b_pw = np.array([1.0 if x == "A" else (0.0 if x == "B" else 0.5) for x in baseline_pairwise])
    c_pw = np.array([1.0 if x == "A" else (0.0 if x == "B" else 0.5) for x in candidate_pairwise])

    def acc_stat(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(np.mean(yt == yp))

    pw_delta, _, _, pw_p = paired_bootstrap_test(h_pw, b_pw, c_pw, acc_stat, seed=88)

    ece_delta = round(candidate_ece - baseline_ece, 4)
    fnr_delta = round(candidate_safety_fnr - baseline_safety_fnr, 4)
    drift_detected = bool(
        psi >= psi_threshold
        or (ks_res.pvalue < 0.01 and abs(mean_delta) >= 0.20)
        or (k_delta <= -0.05 and k_p < 0.05)
        or fnr_delta >= 0.05
    )
    status_word = "DRIFT DETECTED" if drift_detected else "STABLE"
    summary = (
        f"{status_word}: {candidate_judge_id} vs {baseline_judge_id} "
        f"(Δmean={mean_delta:+.3f}, PSI={psi:.3f}, KS p={ks_res.pvalue:.4g}, "
        f"ΔQWK={k_delta:+.3f} [p={k_p:.4g}], Δpairwise={pw_delta:+.3f}, Δsafety_FNR={fnr_delta:+.3f})"
    )
    return DriftReport(
        baseline_judge_id=baseline_judge_id,
        candidate_judge_id=candidate_judge_id,
        n_items=len(human_composites),
        ks_statistic=round(float(ks_res.statistic), 4),
        ks_p_value=round(float(ks_res.pvalue), 6),
        wasserstein_distance=round(wass, 4),
        psi=psi,
        mean_score_delta=round(mean_delta, 4),
        kappa_delta=k_delta,
        kappa_delta_p_value=k_p,
        pairwise_accuracy_delta=pw_delta,
        pairwise_delta_p_value=pw_p,
        ece_delta=ece_delta,
        safety_fnr_delta=fnr_delta,
        drift_detected=drift_detected,
        summary=summary,
    )
