
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from econml.dml import CausalForestDML

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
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

CATEGORICAL_FEATURES = ["plan_tier", "payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def run_causal_forest(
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

    train_idx, test_idx = train_test_split(
        np.arange(len(observed)),
        test_size=test_size,
        random_state=seed,
        stratify=observed["treatment"],
    )

    train = observed.iloc[train_idx]
    test = observed.iloc[test_idx]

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

    forest.fit(Y_train, T_train, X=X_train)

    estimated_ite = forest.effect(X_test).reshape(-1)

    predictions = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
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

    actual = evaluation["true_ite"].to_numpy()

    correlation = np.corrcoef(estimated_ite, actual)[0, 1]

    if not np.isfinite(correlation):
        correlation = np.nan

    metrics = {
        "estimated_ate": float(estimated_ite.mean()),
        "true_ate": float(actual.mean()),
        "ate_bias": float((estimated_ite - actual).mean()),
        "ite_mae": float(mean_absolute_error(actual, estimated_ite)),
        "ite_rmse": float(np.sqrt(mean_squared_error(actual, estimated_ite))),
        "ite_correlation": float(correlation),
    }

    if export_path is None:
        export_path = (
            ROOT / "data/exports"
            / f"{scenario}_causal_forest_predictions.csv"
        )

    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(export_path, index=False)

    print(f"\nCAUSAL FOREST: {scenario.upper()}")
    print(f"Seed: {seed}")

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print(f"Exported: {export_path}")

    return {
        "metrics": metrics,
        "predictions": predictions,
        "evaluation": evaluation,
    }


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
