"""Statistical accuracy, calibration soundness, leakage guard, and drift tests."""

from __future__ import annotations

import numpy as np
import pytest

from verdictlab.calibration import (
    FittedJudgeCalibrator,
    IsotonicCalibrator,
    LinearCalibrator,
    PlattBinaryCalibrator,
    TemperatureScaler,
)
from verdictlab.datasets import LeakageError, aggregate_human_consensus, generate_benchmark_dataset
from verdictlab.domain.rubrics import get_rubric
from verdictlab.judges import build_judge_adapter, default_simulated_configs
from verdictlab.statistics import (
    cohens_kappa,
    compute_ece_binary,
    compute_psi,
    fleiss_kappa,
    krippendorff_alpha,
)


@pytest.mark.statistical
def test_agreement_statistics_exact_identities() -> None:
    assert cohens_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], quadratic=True) == 1.0
    assert cohens_kappa([1, 2, 3, 4], [1, 2, 3, 5], quadratic=True) < 1.0

    # Perfect multi-rater agreement matrix
    mat = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0]])
    assert fleiss_kappa(mat) == 1.0

    units_perfect = [[1, 1, 1], [2, 2, 2], [4, 4, 4], [5, 5, 5]]
    assert krippendorff_alpha(units_perfect, level="ordinal") == 1.0
    assert krippendorff_alpha(units_perfect, level="nominal") == 1.0


@pytest.mark.statistical
def test_psi_detects_shift_and_is_zero_when_identical() -> None:
    rng = np.random.default_rng(7)
    base = np.clip(rng.normal(3.6, 0.7, 300), 1.0, 5.0)
    shifted = np.clip(rng.normal(2.5, 0.7, 300), 1.0, 5.0)
    assert compute_psi(base, base) == pytest.approx(0.0, abs=1e-3)
    assert compute_psi(base, shifted) > 0.25


@pytest.mark.statistical
def test_calibrators_improve_error_and_binary_ece() -> None:
    rng = np.random.default_rng(123)
    true_y = np.clip(rng.normal(3.0, 1.1, 200), 1.0, 5.0)
    # Compressed + shifted raw scores
    raw_x = np.clip(1.6 + 0.55 * true_y + rng.normal(0, 0.25, 200), 1.0, 5.0)
    lin = LinearCalibrator().fit(raw_x[:100], true_y[:100])
    iso = IsotonicCalibrator().fit(raw_x[:100], true_y[:100])
    raw_mae = np.mean(np.abs(raw_x[100:] - true_y[100:]))
    assert np.mean(np.abs(lin.transform(raw_x[100:]) - true_y[100:])) < raw_mae
    assert np.mean(np.abs(iso.transform(raw_x[100:]) - true_y[100:])) < raw_mae

    # Overconfident logits -> Platt and temperature scaling lower ECE
    logits = rng.normal(0, 2.2, 400)
    y_bin = (rng.random(400) < 1.0 / (1.0 + np.exp(-0.5 * logits))).astype(int)
    p_raw = 1.0 / (1.0 + np.exp(-logits))
    raw_ece, _ = compute_ece_binary(p_raw[200:], y_bin[200:])
    platt_ece, _ = compute_ece_binary(PlattBinaryCalibrator().fit(p_raw[:200], y_bin[:200]).transform(p_raw[200:]), y_bin[200:])
    temp_ece, _ = compute_ece_binary(TemperatureScaler().fit(p_raw[:200], y_bin[:200]).transform(p_raw[200:]), y_bin[200:])
    assert platt_ece < raw_ece
    assert temp_ece < raw_ece


@pytest.mark.statistical
def test_calibration_pipeline_blocks_leakage_by_default() -> None:
    bundle = generate_benchmark_dataset(seed=99, items_per_category=10, ood_count=6)
    rubric = get_rubric("support_v2")
    human_pw, human_bin, _ = aggregate_human_consensus(bundle.labels, rubric.dimension_names)
    adapter = build_judge_adapter(default_simulated_configs()["judge_alpha_v2.3"])
    eval_res = [adapter.score(i, rubric, target="A") for i in bundle.evaluation_items]

    cal = FittedJudgeCalibrator("judge_alpha_v2.3", rubric, method="linear")
    with pytest.raises(LeakageError):
        cal.fit(eval_res, human_pw, human_bin, eval_item_ids={i.id for i in bundle.evaluation_items})
