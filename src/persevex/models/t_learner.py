
from __future__ import annotations

import argparse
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


def build_outcome_model(seed: int = 42) -> Pipeline:
    """Create a preprocessing + renewal probability model."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=seed,
        n_jobs=-1,
        class_weight=None,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", classifier),
    ])


def positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return P(Y=1 | X), regardless of class-column ordering."""

    probabilities = model.predict_proba(X)
    classes = model.named_steps["model"].classes_

    positive_index = np.where(classes == 1)[0]

    if len(positive_index) == 0:
        raise ValueError("The fitted model has no positive outcome class.")

    return probabilities[:, positive_index[0]]


def evaluate_ite(
    estimated_ite: np.ndarray,
    true_ite: np.ndarray,
) -> dict:
    """Evaluate ITE predictions against simulator truth."""

    estimated_ite = np.asarray(estimated_ite)
    true_ite = np.asarray(true_ite)

    correlation = np.corrcoef(estimated_ite, true_ite)[0, 1]

    return {
        "estimated_ate": float(np.mean(estimated_ite)),
        "true_ate": float(np.mean(true_ite)),
        "ate_bias": float(np.mean(estimated_ite - true_ite)),
        "ite_mae": float(mean_absolute_error(true_ite, estimated_ite)),
        "ite_rmse": float(np.sqrt(
            mean_squared_error(true_ite, estimated_ite)
        )),
        "ite_correlation": float(correlation),
    }


def run_t_learner(
    scenario: str = "standard",
    seed: int = 42,
    test_size: float = 0.20,
) -> dict:
    """Train a T-learner and evaluate its ITE estimates."""

    observed_path = (
        ROOT / "data" / "raw" / f"{scenario}_observed_data.csv"
    )
    truth_path = (
        ROOT / "data" / "processed" / "evaluation_only"
        / f"{scenario}_ground_truth.csv"
    )

    if not observed_path.exists():
        raise FileNotFoundError(f"Observed data not found: {observed_path}")

    if not truth_path.exists():
        raise FileNotFoundError(f"Ground truth not found: {truth_path}")

    observed = pd.read_csv(observed_path)
    ground_truth = pd.read_csv(truth_path)

    required_observed = FEATURES + [
        "subscriber_id",
        "treatment",
        "renewed_30d",
    ]

    missing = set(required_observed) - set(observed.columns)
    if missing:
        raise ValueError(f"Missing observed-data columns: {sorted(missing)}")

    # Ground truth is kept separate from all model-fitting operations.
    missing_truth = {"subscriber_id", "true_ite"} - set(ground_truth.columns)
    if missing_truth:
        raise ValueError(f"Missing ground-truth columns: {sorted(missing_truth)}")

    if observed["subscriber_id"].duplicated().any():
        raise ValueError("Observed data contains duplicate subscriber IDs.")

    if ground_truth["subscriber_id"].duplicated().any():
        raise ValueError("Ground truth contains duplicate subscriber IDs.")

    # Split indices once so both treatment models use the same held-out set.
    indices = np.arange(len(observed))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=observed["treatment"],
    )

    train = observed.iloc[train_indices]
    test = observed.iloc[test_indices]

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    T_train = train["treatment"].to_numpy()
    Y_train = train["renewed_30d"].to_numpy()

    # Model 0: estimate renewal probability without an offer.
    control_mask = T_train == 0

    model_0 = build_outcome_model(seed)
    model_0.fit(
        X_train.iloc[np.where(control_mask)[0]],
        Y_train[control_mask],
    )

    # Model 1: estimate renewal probability with an offer.
    treated_mask = T_train == 1

    model_1 = build_outcome_model(seed + 1)
    model_1.fit(
        X_train.iloc[np.where(treated_mask)[0]],
        Y_train[treated_mask],
    )

    # Predict both potential outcome probabilities for every test subscriber.
    estimated_mu_0 = positive_probability(model_0, X_test)
    estimated_mu_1 = positive_probability(model_1, X_test)

    estimated_ite = estimated_mu_1 - estimated_mu_0

    predictions = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
        "estimated_mu_0": estimated_mu_0,
        "estimated_mu_1": estimated_mu_1,
        "estimated_ite": estimated_ite,
    })

    # Ground truth is joined only after all model predictions are complete.
    evaluation = predictions.merge(
        ground_truth[["subscriber_id", "true_ite"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    if evaluation["true_ite"].isna().any():
        raise ValueError("Some test subscribers have no ground-truth match.")

    metrics = evaluate_ite(
        evaluation["estimated_ite"].to_numpy(),
        evaluation["true_ite"].to_numpy(),
    )

    # Export predictions without exposing ground truth to the decision engine.
    export_dir = ROOT / "data" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    output_path = export_dir / f"{scenario}_t_learner_predictions.csv"
    predictions.to_csv(output_path, index=False)

    print("\n" + "=" * 55)
    print(f"T-LEARNER: {scenario.upper()}")
    print("=" * 55)
    print(f"Training subscribers: {len(train):,}")
    print(f"Test subscribers: {len(test):,}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print(f"\nPredictions exported to: {output_path}")

    return {
        "metrics": metrics,
        "predictions": predictions,
        "evaluation": evaluation,
    }


def main():
    parser = argparse.ArgumentParser(description="PERSEVEX T-learner")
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
        run_t_learner(scenario=scenario, seed=args.seed)


if __name__ == "__main__":
    main()
