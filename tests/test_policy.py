
import numpy as np
import pandas as pd
import yaml
import pytest
from sklearn.model_selection import train_test_split

from persevex import policy_engine
from persevex.data_generator import generate_dataset


def test_evaluate_policy_calculates_incremental_value():
    evaluation_data = pd.DataFrame({
        "subscriber_id": [1, 2, 3, 4],
        "true_ite": [0.10, 0.20, 0.05, 0.15],
    })

    result = policy_engine.evaluate_policy(
        name="Test policy",
        selected_ids=[1, 2],
        evaluation_data=evaluation_data,
        renewal_margin=1000,
        offer_cost=100,
    )

    assert result["policy"] == "Test policy"
    assert result["subscribers_selected"] == 2
    assert result["selection_rate"] == 0.5
    assert result["expected_incremental_renewals"] == pytest.approx(0.30)
    assert result["expected_incremental_net_value"] == pytest.approx(100)


def test_evaluate_policy_no_offers():
    evaluation_data = pd.DataFrame({
        "subscriber_id": [1, 2, 3],
        "true_ite": [0.10, 0.20, 0.30],
    })

    result = policy_engine.evaluate_policy(
        name="No offers",
        selected_ids=[],
        evaluation_data=evaluation_data,
        renewal_margin=1000,
        offer_cost=100,
    )

    assert result["subscribers_selected"] == 0
    assert result["selection_rate"] == 0
    assert result["expected_incremental_renewals"] == 0
    assert result["expected_incremental_net_value"] == 0


def test_estimated_propensity_is_valid():
    observed, _ = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard"
    )

    train, test = train_test_split(
        observed,
        test_size=0.20,
        random_state=42,
        stratify=observed["treatment"],
    )

    propensity = policy_engine.estimate_propensity(
        train,
        test,
    )

    assert len(propensity) == len(test)
    assert np.isfinite(propensity).all()
    assert ((propensity >= 0) & (propensity <= 1)).all()


def test_policy_rejects_invalid_scenario():
    with pytest.raises(ValueError, match="Scenario must be"):
        policy_engine.run_policy("invalid_scenario")


def test_policy_engine_respects_budget_and_exports_decisions(
    tmp_path,
    monkeypatch,
):
    observed, truth = generate_dataset(
        n_samples=1200,
        seed=42,
        scenario="standard"
    )

    raw_dir = tmp_path / "data/raw"
    truth_dir = tmp_path / "data/processed/evaluation_only"
    export_dir = tmp_path / "data/exports"
    config_dir = tmp_path / "configs"

    raw_dir.mkdir(parents=True)
    truth_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)

    observed.to_csv(
        raw_dir / "standard_observed_data.csv",
        index=False,
    )

    truth.to_csv(
        truth_dir / "standard_ground_truth.csv",
        index=False,
    )

    _, test = train_test_split(
        observed,
        test_size=0.20,
        random_state=42,
        stratify=observed["treatment"],
    )

    predictions = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
        "estimated_ite": np.full(len(test), 0.50),
    })

    prediction_path = export_dir / "test_predictions.csv"
    export_dir.mkdir(parents=True)

    predictions.to_csv(prediction_path, index=False)

    config = {
        "economics": {
            "renewal_margin": 1000,
            "offer_cost": 100,
        },
        "simulation": {
            "contact_budget": 0.20,
        },
        "overlap": {
            "propensity_lower": 0.05,
            "propensity_upper": 0.95,
        },
    }

    with open(config_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    monkeypatch.setattr(policy_engine, "ROOT", tmp_path)

    monkeypatch.setattr(
        policy_engine,
        "MODEL_FILES",
        {
            "standard": (
                "test_model",
                prediction_path,
            ),
        },
    )

    policy_engine.run_policy("standard")

    decision_path = export_dir / "standard_retention_decisions.csv"
    evaluation_path = export_dir / "standard_policy_evaluation.csv"

    assert decision_path.exists()
    assert evaluation_path.exists()

    decisions = pd.read_csv(decision_path)
    results = pd.read_csv(evaluation_path)

    budget_count = int(np.floor(len(test) * 0.20))

    assert len(decisions) == len(test)
    assert decisions["subscriber_id"].is_unique

    assert set(decisions["decision"]).issubset({
        "OFFER",
        "NO_OFFER",
        "REVIEW",
    })

    assert (decisions["decision"] == "OFFER").sum() <= budget_count

    assert not {
        "true_ite",
        "mu_0",
        "mu_1",
    }.intersection(decisions.columns)

    assert len(results) == 4

    assert set(results["policy"]) == {
        "Causal allocation",
        "Random 20% allocation",
        "Historical assignment tendency",
        "No offers",
    }

    no_offer = results.loc[
        results["policy"] == "No offers"
    ].iloc[0]

    assert no_offer["subscribers_selected"] == 0
    assert no_offer["expected_incremental_net_value"] == 0
