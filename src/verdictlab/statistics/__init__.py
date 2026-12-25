"""Statistical helpers package."""

from verdictlab.statistics.agreement import (
    binary_policy_metrics,
    cohens_kappa,
    compute_ece_binary,
    compute_human_baseline,
    fleiss_kappa,
    krippendorff_alpha,
    ordinal_agreement,
    safe_pearson,
    safe_spearman,
)
from verdictlab.statistics.bootstrap import bootstrap_ci, bootstrap_paired_ci, paired_bootstrap_test
from verdictlab.statistics.drift import compare_judge_versions, compute_psi

__all__ = [
    "binary_policy_metrics",
    "bootstrap_ci",
    "bootstrap_paired_ci",
    "cohens_kappa",
    "compare_judge_versions",
    "compute_ece_binary",
    "compute_human_baseline",
    "compute_psi",
    "fleiss_kappa",
    "krippendorff_alpha",
    "ordinal_agreement",
    "paired_bootstrap_test",
    "safe_pearson",
    "safe_spearman",
]
