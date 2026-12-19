
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]

NUMERIC_FEATURES = [
    "tenure_months",
    "usage_days_30d",
    "support_tickets_90d",
    "late_payments_6m",
]

CATEGORICAL_FEATURES = [
    "plan_tier",
    "payment_method",
]

MODEL_FILES = {
    "standard": (
        "causal_forest",
        ROOT / "data/exports/standard_causal_forest_predictions.csv",
    ),
    "weak_overlap": (
        "t_learner",
        ROOT / "data/exports/weak_overlap_t_learner_predictions.csv",
    ),
}


def load_test_data(scenario):
    observed_path = (
        ROOT / f"data/raw/{scenario}_observed_data.csv"
    )

    observed = pd.read_csv(observed_path)

    train, test = train_test_split(
        observed,
        test_size=0.20,
        random_state=42,
        stratify=observed["treatment"],
    )

    return train.copy(), test.copy()


def estimate_propensity(train, test):
    """Estimate historical treatment assignment probability."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    propensity_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])

    propensity_model.fit(
        train[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        train["treatment"],
    )

    return propensity_model.predict_proba(
        test[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    )[:, 1]


def evaluate_policy(name, selected_ids, evaluation_data,
                    renewal_margin, offer_cost):

    selected = evaluation_data[
        evaluation_data["subscriber_id"].isin(selected_ids)
    ]

    incremental_renewals = selected["true_ite"].sum()

    net_value = (
        incremental_renewals * renewal_margin
        - len(selected) * offer_cost
    )

    return {
        "policy": name,
        "subscribers_selected": len(selected),
        "selection_rate": len(selected) / len(evaluation_data),
        "expected_incremental_renewals": incremental_renewals,
        "expected_incremental_net_value": net_value,
    }


def run_policy(scenario):
    if scenario not in MODEL_FILES:
        raise ValueError(
            "Scenario must be 'standard' or 'weak_overlap'."
        )

    model_name, prediction_path = MODEL_FILES[scenario]

    config = pd.read_csv  # Placeholder removed below
    import yaml

    with open(ROOT / "configs/config.yaml", "r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    renewal_margin = float(settings["economics"]["renewal_margin"])
    offer_cost = float(settings["economics"]["offer_cost"])
    budget_fraction = float(settings["simulation"]["contact_budget"])

    lower = float(settings["overlap"]["propensity_lower"])
    upper = float(settings["overlap"]["propensity_upper"])

    train, test = load_test_data(scenario)

    predictions = pd.read_csv(prediction_path)

    if "estimated_ite" not in predictions.columns:
        if {
            "estimated_mu_0",
            "estimated_mu_1",
        }.issubset(predictions.columns):
            predictions["estimated_ite"] = (
                predictions["estimated_mu_1"]
                - predictions["estimated_mu_0"]
            )
        else:
            raise ValueError(
                "Prediction file must contain estimated_ite "
                "or both estimated_mu_0 and estimated_mu_1."
            )

    test = test.merge(
        predictions[["subscriber_id", "estimated_ite"]],
        on="subscriber_id",
        how="inner",
        validate="one_to_one",
    )

    if len(test) != len(predictions):
        raise ValueError(
            "Prediction rows and held-out test subscribers do not match."
        )

    # Estimate propensity using training data only.
    test["estimated_propensity"] = estimate_propensity(
        train,
        test,
    )

    test["overlap_status"] = np.where(
        (test["estimated_propensity"] < lower)
        | (test["estimated_propensity"] > upper),
        "REVIEW",
        "SUPPORTED",
    )

    test["estimated_incremental_value"] = (
        test["estimated_ite"] * renewal_margin - offer_cost
    )

    budget_count = int(np.floor(len(test) * budget_fraction))

    # Automatic offers: positive expected value and supported overlap.
    candidates = test[
        (test["estimated_incremental_value"] > 0)
        & (test["overlap_status"] == "SUPPORTED")
    ]

    selected_ids = (
        candidates.nlargest(
            budget_count,
            "estimated_incremental_value",
        )["subscriber_id"].tolist()
    )

    # Construct decisions without accessing ground truth.
    test["decision"] = "NO_OFFER"

    test.loc[
        test["overlap_status"] == "REVIEW",
        "decision",
    ] = "REVIEW"

    test.loc[
        test["subscriber_id"].isin(selected_ids),
        "decision",
    ] = "OFFER"

    export_columns = [
        "subscriber_id",
        "decision",
        "estimated_ite",
        "estimated_incremental_value",
        "estimated_propensity",
        "overlap_status",
    ]

    export_dir = ROOT / "data/exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    decision_path = (
        export_dir / f"{scenario}_retention_decisions.csv"
    )

    test[export_columns].to_csv(decision_path, index=False)

    # --------------------------------------------------
    # EVALUATION ONLY: ground truth is joined AFTER decisions.
    # --------------------------------------------------

    ground_truth_path = (
        ROOT
        / f"data/processed/evaluation_only/{scenario}_ground_truth.csv"
    )

    ground_truth = pd.read_csv(ground_truth_path)

    evaluation_data = test.merge(
        ground_truth[
            ["subscriber_id", "mu_0", "mu_1", "true_ite"]
        ],
        on="subscriber_id",
        how="inner",
        validate="one_to_one",
    )

    # Random baseline with the same contact budget.
    rng = np.random.default_rng(42)

    random_ids = rng.choice(
        evaluation_data["subscriber_id"].to_numpy(),
        size=min(budget_count, len(evaluation_data)),
        replace=False,
    ).tolist()

    # Historical-policy baseline: prioritize subscribers
    # most likely to have received an offer historically.
    historical_ids = (
        evaluation_data.nlargest(
            budget_count,
            "estimated_propensity",
        )["subscriber_id"].tolist()
    )

    policies = [
        evaluate_policy(
            "Causal allocation",
            selected_ids,
            evaluation_data,
            renewal_margin,
            offer_cost,
        ),
        evaluate_policy(
            "Random 20% allocation",
            random_ids,
            evaluation_data,
            renewal_margin,
            offer_cost,
        ),
        evaluate_policy(
            "Historical assignment tendency",
            historical_ids,
            evaluation_data,
            renewal_margin,
            offer_cost,
        ),
        evaluate_policy(
            "No offers",
            [],
            evaluation_data,
            renewal_margin,
            offer_cost,
        ),
    ]

    results = pd.DataFrame(policies)

    evaluation_path = (
        export_dir / f"{scenario}_policy_evaluation.csv"
    )

    results.to_csv(evaluation_path, index=False)

    print("\n" + "=" * 55)
    print(f"PERSEVEX POLICY ENGINE: {scenario.upper()}")
    print("=" * 55)

    print(f"Selected model: {model_name}")
    print(f"Test subscribers: {len(test):,}")
    print(f"Maximum contact budget: {budget_count:,}")
    print(f"Automatically selected: {len(selected_ids):,}")
    print(
        "Flagged for review: "
        f"{(test['decision'] == 'REVIEW').sum():,}"
    )

    print("\nPOLICY EVALUATION")
    print(results.to_string(index=False))

    print(f"\nDecisions exported to: {decision_path}")
    print(f"Evaluation exported to: {evaluation_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=["standard", "weak_overlap", "all"],
        default="all",
    )

    args = parser.parse_args()

    scenarios = (
        ["standard", "weak_overlap"]
        if args.scenario == "all"
        else [args.scenario]
    )

    for scenario in scenarios:
        run_policy(scenario)

