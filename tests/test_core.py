
import numpy as np
import pandas as pd

from persevex.data_generator import generate_dataset
from persevex.estimators.aipw import estimate_aipw


def test_data_generator_returns_two_dataframes():
    observed, truth = generate_dataset(
        n_samples=2000,
        seed=42,
        scenario="standard"
    )

    assert isinstance(observed, pd.DataFrame)
    assert isinstance(truth, pd.DataFrame)
    assert len(observed) == 2000
    assert len(truth) == 2000


def test_data_generation_is_reproducible():
    observed_1, truth_1 = generate_dataset(
        n_samples=1000,
        seed=42,
        scenario="standard"
    )

    observed_2, truth_2 = generate_dataset(
        n_samples=1000,
        seed=42,
        scenario="standard"
    )

    pd.testing.assert_frame_equal(observed_1, observed_2)
    pd.testing.assert_frame_equal(truth_1, truth_2)


def test_observed_data_contains_no_ground_truth():
    observed, truth = generate_dataset(
        n_samples=2000,
        seed=42,
        scenario="standard"
    )

    forbidden_columns = {
        "mu_0",
        "mu_1",
        "true_ite",
        "true_propensity"
    }

    assert forbidden_columns.isdisjoint(observed.columns)

    assert {"mu_0", "mu_1", "true_ite"}.issubset(
        set(truth.columns)
    )


def test_treatment_and_outcome_are_binary():
    observed, _ = generate_dataset(
        n_samples=2000,
        seed=42,
        scenario="standard"
    )

    assert set(observed["treatment"].unique()).issubset({0, 1})
    assert set(observed["renewed_30d"].unique()).issubset({0, 1})


def test_ground_truth_ite_is_consistent():
    _, truth = generate_dataset(
        n_samples=2000,
        seed=42,
        scenario="standard"
    )

    expected_ite = truth["mu_1"] - truth["mu_0"]

    np.testing.assert_allclose(
        truth["true_ite"].to_numpy(),
        expected_ite.to_numpy(),
        atol=1e-8
    )


def test_aipw_returns_valid_estimates():
    observed, _ = generate_dataset(
        n_samples=3000,
        seed=42,
        scenario="standard"
    )

    result = estimate_aipw(
        observed,
        n_splits=3,
        seed=42
    )

    required_keys = {
        "ate",
        "standard_error",
        "ci_lower",
        "ci_upper",
        "propensity_min",
        "propensity_max",
        "clipped_fraction",
        "pseudo_outcomes",
        "propensity_scores"
    }

    assert required_keys.issubset(result.keys())

    assert np.isfinite(result["ate"])
    assert np.isfinite(result["standard_error"])
    assert result["standard_error"] >= 0

    assert result["ci_lower"] <= result["ci_upper"]

    assert 0 <= result["propensity_min"] <= 1
    assert 0 <= result["propensity_max"] <= 1

    assert 0 <= result["clipped_fraction"] <= 1

    assert len(result["pseudo_outcomes"]) == len(observed)
    assert len(result["propensity_scores"]) == len(observed)
