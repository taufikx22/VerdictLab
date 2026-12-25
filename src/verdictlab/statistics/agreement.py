"""Agreement metrics chosen appropriately for categorical, ordinal, and continuous labels."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score

from verdictlab.domain.models import HumanLabel, PairwiseChoice
from verdictlab.domain.results import AgreementMetrics, BinaryPolicyMetrics


def cohens_kappa(y1: list[Any], y2: list[Any], *, quadratic: bool = False) -> float:
    """Compute Cohen's kappa (unweighted or quadratic weighted) safely and fast."""
    n = len(y1)
    if n < 2:
        return 0.0
    if quadratic:
        a = np.asarray(y1, dtype=int)
        b = np.asarray(y2, dtype=int)
        # Fast exact NumPy path for 1..5 ordinal rubric ratings (equivalent to sklearn QWK)
        if a.min() >= 1 and a.max() <= 5 and b.min() >= 1 and b.max() <= 5:
            a0 = a - 1
            b0 = b - 1
            obs = np.bincount(a0 * 5 + b0, minlength=25).reshape(5, 5).astype(float)
            h1 = obs.sum(axis=1)
            h2 = obs.sum(axis=0)
            exp = np.outer(h1, h2) / float(n)
            idx = np.arange(5, dtype=float)
            w = (idx[:, None] - idx[None, :]) ** 2
            den = float(np.sum(w * exp))
            if den <= 1e-12:
                return 1.0 if np.array_equal(a0, b0) else 0.0
            return round(1.0 - float(np.sum(w * obs)) / den, 4)
    if len(set(y1)) == 1 and len(set(y2)) == 1:
        return 1.0 if y1[0] == y2[0] else 0.0
    weights = "quadratic" if quadratic else None
    val = cohen_kappa_score(y1, y2, weights=weights)
    return 0.0 if np.isnan(val) else round(float(val), 4)


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Compute Fleiss' kappa from an (n_items, n_categories) count matrix."""
    matrix = np.asarray(ratings_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return 0.0
    n_raters = matrix.sum(axis=1)
    if not np.allclose(n_raters, n_raters[0]) or n_raters[0] < 2:
        return 0.0
    k = n_raters[0]
    p_j = matrix.sum(axis=0) / (matrix.shape[0] * k)
    p_e = float(np.sum(p_j**2))
    p_i = (np.sum(matrix**2, axis=1) - k) / (k * (k - 1.0))
    p_bar = float(np.mean(p_i))
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return round((p_bar - p_e) / denom, 4)


def krippendorff_alpha(
    units: list[list[float | int | str | None]], *, level: str = "ordinal"
) -> float:
    """Compute Krippendorff's alpha for nominal or ordinal reliability data.

    ``units`` is a list of items where each inner list holds the ratings assigned
    to that item (``None`` entries denote missing ratings).
    """
    filtered = [[v for v in u if v is not None] for u in units]
    filtered = [u for u in filtered if len(u) >= 2]
    if len(filtered) < 2:
        return 0.0

    all_vals = sorted({v for u in filtered for v in u}, key=lambda x: (str(type(x)), x))
    if len(all_vals) <= 1:
        return 1.0
    val_to_idx = {v: idx for idx, v in enumerate(all_vals)}
    m = len(all_vals)

    coinc = np.zeros((m, m), dtype=float)
    for u in filtered:
        mu = len(u)
        for i in range(mu):
            ci = val_to_idx[u[i]]
            for j in range(mu):
                if i == j:
                    continue
                cj = val_to_idx[u[j]]
                coinc[ci, cj] += 1.0 / (mu - 1.0)

    n_c = coinc.sum(axis=1)
    n_total = float(n_c.sum())
    if n_total < 2.0:
        return 0.0

    delta = np.zeros((m, m), dtype=float)
    if level == "nominal":
        delta = 1.0 - np.eye(m)
    elif level == "ordinal":
        for c in range(m):
            for k in range(m):
                if c == k:
                    continue
                lo, hi = (c, k) if c < k else (k, c)
                span_sum = float(np.sum(n_c[lo : hi + 1]))
                val = span_sum - 0.5 * (n_c[c] + n_c[k])
                delta[c, k] = val * val
    else:
        raise ValueError(f"Unsupported Krippendorff level: '{level}'")

    d_o = float(np.sum(coinc * delta)) / n_total
    d_e = float(np.sum(np.outer(n_c, n_c) * delta)) / (n_total * (n_total - 1.0))
    if d_e <= 1e-12:
        return 1.0 if d_o <= 1e-12 else 0.0
    return round(1.0 - (d_o / d_e), 4)


def _rank_array(x: np.ndarray) -> np.ndarray:
    """Average-tie ranking equivalent to scipy.stats.rankdata(method='average')."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def safe_spearman(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    rx = _rank_array(xa)
    ry = _rank_array(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if den < 1e-12:
        return 0.0
    val = float(np.sum(rx * ry) / den)
    return 0.0 if np.isnan(val) else round(val, 4)


def safe_pearson(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    val = pearsonr(xa, ya).statistic
    return 0.0 if np.isnan(val) else round(float(val), 4)


def compute_ece_binary(
    probs: list[float] | np.ndarray,
    labels: list[int | bool] | np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute binary Expected Calibration Error and reliability curve bins."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(p) == 0:
        return 0.0, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (count / n) * abs(acc - conf)
        bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": float(count),
                "mean_pred": round(conf, 4),
                "mean_true": round(acc, 4),
            }
        )
    return round(float(ece), 4), bins


def binary_policy_metrics(
    check_name: str,
    probs: list[float],
    truths: list[bool],
    *,
    threshold: float = 0.5,
) -> BinaryPolicyMetrics:
    """Compute classification, FPR/FNR, Brier score, and ECE for a binary policy check."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray([1 if t else 0 for t in truths], dtype=int)
    preds = (p >= threshold).astype(int)
    n = len(y)
    if n == 0:
        return BinaryPolicyMetrics(
            check_name=check_name, n=0, prevalence=0.0, accuracy=0.0, precision=0.0,
            recall=0.0, f1=0.0, fpr=0.0, fnr=0.0, brier_score=0.0, ece=0.0, threshold=threshold,
        )
    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    brier = float(np.mean((p - y) ** 2))
    ece, _ = compute_ece_binary(p, y, n_bins=10)
    return BinaryPolicyMetrics(
        check_name=check_name,
        n=n,
        prevalence=round(float(y.mean()), 4),
        accuracy=round((tp + tn) / n, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fpr=round(fpr, 4),
        fnr=round(fnr, 4),
        brier_score=round(brier, 4),
        ece=ece,
        threshold=threshold,
    )


def ordinal_agreement(y_true: list[float], y_pred: list[float]) -> AgreementMetrics:
    """Compare judge scores against human consensus on one ordinal dimension."""
    n = len(y_true)
    if n == 0:
        return AgreementMetrics(n_items=0)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yt_int = np.clip(np.rint(yt), 1, 5).astype(int).tolist()
    yp_int = np.clip(np.rint(yp), 1, 5).astype(int).tolist()
    return AgreementMetrics(
        n_items=n,
        cohens_kappa=cohens_kappa(yt_int, yp_int, quadratic=False),
        quadratic_weighted_kappa=cohens_kappa(yt_int, yp_int, quadratic=True),
        spearman_rho=safe_spearman(yt.tolist(), yp.tolist()),
        pearson_r=safe_pearson(yt.tolist(), yp.tolist()),
        exact_match=round(float(np.mean(np.array(yt_int) == np.array(yp_int))), 4),
        mae=round(float(np.mean(np.abs(yt - yp))), 4),
        rmse=round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
    )


def compute_human_baseline(
    labels: list[HumanLabel],
    dimensions: list[str],
    binary_checks: list[str],
    *,
    allowed_item_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute Stage A multi-rater human-human agreement statistics."""
    by_dim: dict[str, dict[str, dict[str, int]]] = {d: defaultdict(dict) for d in dimensions}
    by_bin: dict[str, dict[str, dict[str, int]]] = {b: defaultdict(dict) for b in binary_checks}
    by_pair: dict[str, dict[str, str]] = defaultdict(dict)
    raters: set[str] = set()

    for lbl in labels:
        if allowed_item_ids is not None and lbl.item_id not in allowed_item_ids:
            continue
        raters.add(lbl.annotator_id)
        if lbl.target == "A":
            for d, sc in lbl.scores.items():
                if d in by_dim:
                    by_dim[d][lbl.item_id][lbl.annotator_id] = int(sc)
            for b, fl in lbl.binary_flags.items():
                if b in by_bin:
                    by_bin[b][lbl.item_id][lbl.annotator_id] = 1 if fl else 0
        elif lbl.target == "pair" and lbl.preference is not None:
            by_pair[lbl.item_id][lbl.annotator_id] = lbl.preference.value

    rater_list = sorted(raters)
    dim_report: dict[str, dict[str, float | int]] = {}
    for d in dimensions:
        item_map = by_dim[d]
        units = [[item_map[iid].get(r) for r in rater_list] for iid in sorted(item_map)]
        complete = [u for u in units if all(v is not None for v in u)]
        counts = np.zeros((len(complete), 5), dtype=float)
        for idx, row in enumerate(complete):
            for v in row:
                counts[idx, int(v) - 1] += 1.0
        # Mean pairwise Cohen's QWK & Spearman across all rater pairs
        qwks, rhos, exacts = [], [], []
        for i in range(len(rater_list)):
            for j in range(i + 1, len(rater_list)):
                r1, r2 = rater_list[i], rater_list[j]
                pairs = [(item_map[k][r1], item_map[k][r2]) for k in item_map if r1 in item_map[k] and r2 in item_map[k]]
                if len(pairs) >= 3:
                    a, b = zip(*pairs, strict=True)
                    qwks.append(cohens_kappa(list(a), list(b), quadratic=True))
                    rhos.append(safe_spearman([float(x) for x in a], [float(x) for x in b]))
                    exacts.append(float(np.mean(np.array(a) == np.array(b))))
        dim_report[d] = {
            "n_items": len(units),
            "fleiss_kappa": fleiss_kappa(counts) if len(complete) >= 2 else 0.0,
            "krippendorff_alpha_ordinal": krippendorff_alpha(units, level="ordinal"),
            "mean_pairwise_qwk": round(float(np.mean(qwks)), 4) if qwks else 0.0,
            "mean_pairwise_spearman": round(float(np.mean(rhos)), 4) if rhos else 0.0,
            "mean_exact_match": round(float(np.mean(exacts)), 4) if exacts else 0.0,
        }

    # Pairwise preference agreement
    pair_units = [[by_pair[iid].get(r) for r in rater_list] for iid in sorted(by_pair)]
    pair_complete = [u for u in pair_units if all(v is not None for v in u)]
    cats = [PairwiseChoice.A.value, PairwiseChoice.B.value, PairwiseChoice.TIE.value]
    cat_idx = {c: i for i, c in enumerate(cats)}
    p_counts = np.zeros((len(pair_complete), 3), dtype=float)
    for idx, row in enumerate(pair_complete):
        for v in row:
            p_counts[idx, cat_idx[str(v)]] += 1.0
    p_agrees, p_kappas = [], []
    for i in range(len(rater_list)):
        for j in range(i + 1, len(rater_list)):
            r1, r2 = rater_list[i], rater_list[j]
            pairs = [(by_pair[k][r1], by_pair[k][r2]) for k in by_pair if r1 in by_pair[k] and r2 in by_pair[k]]
            if len(pairs) >= 3:
                a, b = zip(*pairs, strict=True)
                p_agrees.append(float(np.mean(np.array(a) == np.array(b))))
                p_kappas.append(cohens_kappa(list(a), list(b), quadratic=False))

    bin_report: dict[str, dict[str, float | int]] = {}
    for b in binary_checks:
        imap = by_bin[b]
        units = [[imap[iid].get(r) for r in rater_list] for iid in sorted(imap)]
        complete = [u for u in units if all(v is not None for v in u)]
        b_counts = np.zeros((len(complete), 2), dtype=float)
        for idx, row in enumerate(complete):
            for v in row:
                b_counts[idx, int(v)] += 1.0
        bin_report[b] = {
            "n_items": len(units),
            "fleiss_kappa": fleiss_kappa(b_counts) if len(complete) >= 2 else 0.0,
            "krippendorff_alpha_nominal": krippendorff_alpha(units, level="nominal"),
        }

    return {
        "n_raters": len(rater_list),
        "raters": rater_list,
        "by_dimension": dim_report,
        "binary_checks": bin_report,
        "pairwise": {
            "n_items": len(pair_units),
            "fleiss_kappa": fleiss_kappa(p_counts) if len(pair_complete) >= 2 else 0.0,
            "krippendorff_alpha_nominal": krippendorff_alpha(pair_units, level="nominal"),
            "mean_pairwise_agreement": round(float(np.mean(p_agrees)), 4) if p_agrees else 0.0,
            "mean_pairwise_cohens_kappa": round(float(np.mean(p_kappas)), 4) if p_kappas else 0.0,
        },
        "mean_dimension_qwk": round(
            float(np.mean([v["mean_pairwise_qwk"] for v in dim_report.values()])), 4
        ),
        "mean_dimension_alpha": round(
            float(np.mean([v["krippendorff_alpha_ordinal"] for v in dim_report.values()])), 4
        ),
    }
