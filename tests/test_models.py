
import numpy as np
import pandas as pd
import pytest

from persevex.data_generator import generate_dataset
from persevex.models.t_learner import run_t_learner


def test_t_learner_returns_expected_structure(tmp_path):
    observed, truth = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard",
    )

    result = run_t_learner(
        scenario="standard",
        seed=42,
        test_size=0.20,
        observed_data=observed,
        ground_truth_data=truth,
        export_path=tmp_path / "predictions.csv",
    )

    assert set(result.keys()) == {
        "metrics",
        "predictions",
        "evaluation",
    }


def test_t_learner_predictions_are_valid(tmp_path):
    observed, truth = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard",
    )

    result = run_t_learner(
        observed_data=observed,
        ground_truth_data=truth,
        export_path=tmp_path / "predictions.csv",
    )

    predictions = result["predictions"]

    assert len(predictions) == 240
    assert predictions["subscriber_id"].is_unique

    required = {
        "subscriber_id",
        "estimated_mu_0",
        "estimated_mu_1",
        "estimated_ite",
    }

    assert required.issubset(predictions.columns)

    assert np.isfinite(
        predictions["estimated_ite"]
    ).all()

    np.testing.assert_allclose(
        predictions["estimated_ite"],
        predictions["estimated_mu_1"]
        - predictions["estimated_mu_0"],
        atol=1e-10,
    )

    assert predictions["estimated_mu_0"].between(0, 1).all()
    assert predictions["estimated_mu_1"].between(0, 1).all()


def test_t_learner_evaluation_is_valid(tmp_path):
    observed, truth = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard",
    )

    result = run_t_learner(
        observed_data=observed,
        ground_truth_data=truth,
        export_path=tmp_path / "predictions.csv",
    )

    evaluation = result["evaluation"]

    assert len(evaluation) == 240
    assert evaluation["true_ite"].notna().all()

    required_metrics = {
        "estimated_ate",
        "true_ate",
        "ate_bias",
        "ite_mae",
        "ite_rmse",
        "ite_correlation",
    }

    assert required_metrics.issubset(result["metrics"])


def test_exported_predictions_exclude_ground_truth(tmp_path):
    observed, truth = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard",
    )

    export_path = tmp_path / "predictions.csv"

    run_t_learner(
        observed_data=observed,
        ground_truth_data=truth,
        export_path=export_path,
    )

    exported = pd.read_csv(export_path)

    assert "estimated_ite" in exported.columns
    assert "true_ite" not in exported.columns
    assert "mu_0" not in exported.columns
    assert "mu_1" not in exported.columns


def test_t_learner_rejects_missing_features():
    observed, truth = generate_dataset(
        n_samples=500,
        seed=42,
        scenario="standard",
    )

    observed = observed.drop(columns=["tenure_months"])

    with pytest.raises(ValueError, match="Missing observed columns"):
        run_t_learner(
            observed_data=observed,
            ground_truth_data=truth,
        )
