
import numpy as np
import pandas as pd

from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

def build_propensity_model(seed):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                random_state=seed,
            ),
        ),
    ])

def build_outcome_model(seed):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "model",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=20,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ])

def estimate_aipw(
    data,
    n_splits=5,
    seed=42,
):
    """
    Estimate ATE using cross-fitted AIPW.

    Ground-truth variables must never be included
    in the input features.
    """

    X = data[FEATURES].copy()
    treatment = data["treatment"].to_numpy()
    outcome = data["renewed_30d"].to_numpy()

    n = len(data)

    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must be binary.")

    if not np.isin(outcome, [0, 1]).all():
        raise ValueError("Outcome must be binary.")

    if len(np.unique(treatment)) != 2:
        raise ValueError("Both treatment groups are required.")

    if n_splits < 2:
        raise ValueError("At least two folds are required.")

    # Cross-fitted nuisance predictions
    propensity = np.zeros(n)
    mu1 = np.zeros(n)
    mu0 = np.zeros(n)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, treatment)
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        t_train = treatment[train_idx]
        y_train = outcome[train_idx]

        # Propensity model
        propensity_model = build_propensity_model(
            seed + fold
        )

        propensity_model.fit(X_train, t_train)

        propensity[test_idx] = (
            propensity_model.predict_proba(X_test)[:, 1]
        )

        # Outcome model: treatment group
        treated_mask = t_train == 1

        model_treated = build_outcome_model(seed + fold)
        model_treated.fit(
            X_train.iloc[np.where(treated_mask)[0]],
            y_train[treated_mask],
        )

        mu1[test_idx] = (
            model_treated.predict_proba(X_test)[:, 1]
        )

        # Outcome model: control group
        control_mask = t_train == 0

        model_control = build_outcome_model(seed + fold)
        model_control.fit(
            X_train.iloc[np.where(control_mask)[0]],
            y_train[control_mask],
        )

        mu0[test_idx] = (
            model_control.predict_proba(X_test)[:, 1]
        )

    # Numerical stabilization.
    # This is NOT a solution to weak overlap.
    propensity_clipped = np.clip(
        propensity,
        0.01,
        0.99,
    )

    # AIPW pseudo-outcomes
    pseudo_outcomes = (
        mu1 - mu0
        + treatment * (outcome - mu1) / propensity_clipped
        - (1 - treatment) * (outcome - mu0)
        / (1 - propensity_clipped)
    )

    ate = np.mean(pseudo_outcomes)

    standard_error = (
        np.std(pseudo_outcomes, ddof=1)
        / np.sqrt(n)
    )

    z_score = norm.ppf(0.975)

    ci_lower = ate - z_score * standard_error
    ci_upper = ate + z_score * standard_error

    return {
        "ate": ate,
        "standard_error": standard_error,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "propensity_min": propensity.min(),
        "propensity_max": propensity.max(),
        "clipped_fraction": np.mean(
            propensity != propensity_clipped
        ),
        "pseudo_outcomes": pseudo_outcomes,
        "propensity_scores": propensity,
    }