 
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[3]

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

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_outcome_model(seed=42):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            random_state=seed,
            n_jobs=-1,
        )),
    ])


def positive_probability(model, X):
    probabilities = model.predict_proba(X)
    classes = model.named_steps["model"].classes_

    positive_index = np.where(classes == 1)[0]

    if len(positive_index) == 0:
        raise ValueError("No positive outcome class found.")

    return probabilities[:, positive_index[0]]


def evaluate_ite(estimated, actual):
    estimated = np.asarray(estimated)
    actual = np.asarray(actual)

    correlation = np.corrcoef(estimated, actual)[0, 1]

    if not np.isfinite(correlation):
        correlation = np.nan

    return {
        "estimated_ate": float(estimated.mean()),
        "true_ate": float(actual.mean()),
        "ate_bias": float((estimated - actual).mean()),
        "ite_mae": float(mean_absolute_error(actual, estimated)),
        "ite_rmse": float(np.sqrt(mean_squared_error(actual, estimated))),
        "ite_correlation": float(correlation),
    }


def run_t_learner(
    scenario="standard",
    seed=42,
    test_size=0.20,
    observed_data=None,
    ground_truth_data=None,
    export_path=None,
):
    if observed_data is None:
        observed = pd.read_csv(
            ROOT / "data/raw" / f"{scenario}_observed_data.csv"
        )
    else:
        observed = observed_data.copy()

    if ground_truth_data is None:
        truth = pd.read_csv(
            ROOT / "data/processed/evaluation_only"
            / f"{scenario}_ground_truth.csv"
        )
    else:
        truth = ground_truth_data.copy()

    required = FEATURES + [
        "subscriber_id",
        "treatment",
        "renewed_30d",
    ]

    missing = set(required) - set(observed.columns)

    if missing:
        raise ValueError(
            f"Missing observed columns: {sorted(missing)}"
        )

    if observed["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate observed subscriber IDs.")

    if truth["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate ground-truth subscriber IDs.")

    indices = np.arange(len(observed))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=observed["treatment"],
    )

    train = observed.iloc[train_idx]
    test = observed.iloc[test_idx]

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    treatment = train["treatment"].to_numpy()
    outcome = train["renewed_30d"].to_numpy()

    control_mask = treatment == 0
    treated_mask = treatment == 1

    if not control_mask.any() or not treated_mask.any():
        raise ValueError(
            "Both treatment and control groups must be present."
        )

    model_0 = build_outcome_model(seed)
    model_1 = build_outcome_model(seed + 1)

    model_0.fit(
        X_train.iloc[np.where(control_mask)[0]],
        outcome[control_mask],
    )

    model_1.fit(
        X_train.iloc[np.where(treated_mask)[0]],
        outcome[treated_mask],
    )

    mu_0 = positive_probability(model_0, X_test)
    mu_1 = positive_probability(model_1, X_test)

    estimated_ite = mu_1 - mu_0

    predictions = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
        "estimated_mu_0": mu_0,
        "estimated_mu_1": mu_1,
        "estimated_ite": estimated_ite,
    })

    evaluation = predictions.merge(
        truth[["subscriber_id", "true_ite"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    if evaluation["true_ite"].isna().any():
        raise ValueError("Missing ground-truth matches.")

    metrics = evaluate_ite(
        evaluation["estimated_ite"],
        evaluation["true_ite"],
    )

    if export_path is None:
        export_path = (
            ROOT / "data/exports"
            / f"{scenario}_t_learner_predictions.csv"
        )

    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(export_path, index=False)

    print(f"\nT-LEARNER: {scenario.upper()}")
    print(f"Seed: {seed}")
    print(f"Training subscribers: {len(train):,}")
    print(f"Test subscribers: {len(test):,}")

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print(f"Exported: {export_path}")

    return {
        "metrics": metrics,
        "predictions": predictions,
        "evaluation": evaluation,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["standard", "weak_overlap", "all"],
        default="all",
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    scenarios = (
        ["standard", "weak_overlap"]
        if args.scenario == "all"
        else [args.scenario]
    )

    for scenario in scenarios:
        run_t_learner(scenario, args.seed)
