
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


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


def preprocess_features(X):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformer = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

    return transformer.fit_transform(X)


def run_causal_forest(
    scenario="standard",
    seed=42,
    test_size=0.20,
):
    observed_path = (
        ROOT / "data" / "raw" / f"{scenario}_observed_data.csv"
    )

    truth_path = (
        ROOT / "data" / "processed" / "evaluation_only"
        / f"{scenario}_ground_truth.csv"
    )

    observed = pd.read_csv(observed_path)
    truth = pd.read_csv(truth_path)

    indices = np.arange(len(observed))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=observed["treatment"],
    )

    train = observed.iloc[train_idx]
    test = observed.iloc[test_idx]

    # Fit preprocessing using training features only.
    transformer = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])

    X_train = transformer.fit_transform(train[FEATURES])
    X_test = transformer.transform(test[FEATURES])

    T_train = train["treatment"].to_numpy()
    Y_train = train["renewed_30d"].to_numpy()

    forest = CausalForestDML(
        model_y=cast(Any, RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=seed,
            n_jobs=-1,
        )),
        model_t=cast(Any, RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=seed,
            n_jobs=-1,
        )),
        n_estimators=400,
        min_samples_leaf=20,
        max_depth=None,
        discrete_treatment=True,
        cv=3,
        random_state=seed,
        n_jobs=-1,
    )

    forest.fit(
        Y_train,
        T_train,
        X=X_train,
    )

    estimated_ite = forest.effect(X_test).reshape(-1)

    predictions = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
        "estimated_ite": estimated_ite,
    })

    # Join simulator truth only after fitting and prediction.
    evaluation = predictions.merge(
        truth[["subscriber_id", "true_ite"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    if evaluation["true_ite"].isna().any():
        raise ValueError("Missing ground-truth matches.")

    actual = evaluation["true_ite"].to_numpy()

    correlation = np.corrcoef(estimated_ite, actual)[0, 1]

    metrics = {
        "estimated_ate": float(np.mean(estimated_ite)),
        "true_ate": float(np.mean(actual)),
        "ate_bias": float(np.mean(estimated_ite - actual)),
        "ite_mae": float(mean_absolute_error(actual, estimated_ite)),
        "ite_rmse": float(np.sqrt(
            mean_squared_error(actual, estimated_ite)
        )),
        "ite_correlation": float(correlation),
    }

    output_dir = ROOT / "data" / "exports"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"{scenario}_causal_forest_predictions.csv"
    )

    predictions.to_csv(output_path, index=False)

    print("\n" + "=" * 55)
    print(f"CAUSAL FOREST: {scenario.upper()}")
    print("=" * 55)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print(f"\nPredictions exported to: {output_path}")

    return metrics


def main():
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
        run_causal_forest(scenario, args.seed)


if __name__ == "__main__":
    main()
