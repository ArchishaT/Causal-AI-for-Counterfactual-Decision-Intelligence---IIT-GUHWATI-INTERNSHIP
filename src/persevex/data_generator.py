
"""
PERSEVEX - Synthetic Data Generator

Generates a reproducible synthetic subscription dataset
with confounded treatment assignment and heterogeneous
treatment effects.

Evaluation-only ground truth is exported separately.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit


ROOT_DIR = Path(__file__).resolve().parents[2]


def generate_customer_features(n_samples, rng):
    """Generate pre-treatment subscriber characteristics."""

    tenure = rng.integers(1, 61, size=n_samples)

    plan_tier = rng.choice(
        ["Basic", "Standard", "Premium"],
        size=n_samples,
        p=[0.45, 0.35, 0.20],
    )

    usage_days = rng.integers(0, 31, size=n_samples)

    support_tickets = rng.poisson(
        lam=1.2,
        size=n_samples,
    )
    support_tickets = np.clip(support_tickets, 0, 8)

    late_payments = rng.poisson(
        lam=0.45,
        size=n_samples,
    )
    late_payments = np.clip(late_payments, 0, 5)

    payment_method = rng.choice(
        ["Card", "Bank Transfer", "Digital Wallet"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )

    customers = pd.DataFrame({
        "subscriber_id": [
            f"SUB_{i:06d}" for i in range(1, n_samples + 1)
        ],
        "tenure_months": tenure,
        "plan_tier": plan_tier,
        "usage_days_30d": usage_days,
        "support_tickets_90d": support_tickets,
        "late_payments_6m": late_payments,
        "payment_method": payment_method,
    })

    return customers


def calculate_baseline_renewal_probability(customers):
    """
    Estimate baseline renewal probability without treatment.

    Customer characteristics influence the natural
    probability of renewal.
    """

    plan_effect = customers["plan_tier"].map({
        "Basic": -0.15,
        "Standard": 0.10,
        "Premium": 0.30,
    }).to_numpy()

    payment_effect = customers["payment_method"].map({
        "Card": 0.12,
        "Bank Transfer": 0.02,
        "Digital Wallet": 0.08,
    }).to_numpy()

    linear_score = (
        -0.65
        + 0.018 * customers["tenure_months"].to_numpy()
        + 0.065 * customers["usage_days_30d"].to_numpy()
        - 0.22 * customers["support_tickets_90d"].to_numpy()
        - 0.48 * customers["late_payments_6m"].to_numpy()
        + plan_effect
        + payment_effect
    )

    return expit(linear_score)


def calculate_true_uplift(customers):
    """
    Generate heterogeneous treatment effects.

    Positive, negligible and negative uplift segments
    are deliberately included.
    """

    usage = customers["usage_days_30d"].to_numpy()
    support = customers["support_tickets_90d"].to_numpy()
    late = customers["late_payments_6m"].to_numpy()
    tenure = customers["tenure_months"].to_numpy()

    uplift = np.zeros(len(customers))

    # Segment 1: Strong positive treatment effects.
    strong_positive = (
        (usage >= 8)
        & (usage <= 20)
        & (support <= 2)
        & (late <= 1)
    )

    uplift[strong_positive] = 0.25

    # Segment 2: Moderate positive treatment effects.
    moderate_positive = (
        (usage < 8)
        & (late <= 1)
        & (~strong_positive)
    )

    uplift[moderate_positive] = 0.14

    # Segment 3: Negative treatment effects.
    negative = (
        (late >= 2)
        | (support >= 5)
    )

    uplift[negative] = -0.12

    # Segment 4: Little or no treatment effect.
    negligible = (
        (usage > 23)
        & (support <= 2)
        & (late == 0)
    )

    uplift[negligible] = 0.01

    # Small heterogeneous variation.
    # Tenure modifies how effective the offer is.
    tenure_modifier = np.clip(
        (tenure - 12) / 48,
        0,
        1,
    )

    uplift += 0.025 * tenure_modifier

    return uplift


def calculate_propensity(customers, scenario="standard"):
    """
    Simulate historical treatment assignment.

    The historical company targets customers with low
    usage and more support issues.

    The weak_overlap scenario makes assignment more
    deterministic, reducing common support.
    """

    usage = customers["usage_days_30d"].to_numpy()
    support = customers["support_tickets_90d"].to_numpy()
    late = customers["late_payments_6m"].to_numpy()

    usage_risk = 1 - usage / 30
    support_risk = support / 8
    payment_risk = late / 5

    if scenario == "standard":

        assignment_score = (
            -1.0
            + 1.6 * usage_risk
            + 0.65 * support_risk
            + 0.50 * payment_risk
        )

    elif scenario == "weak_overlap":

        assignment_score = (
            -3.5
            + 6.0 * usage_risk
            + 3.0 * support_risk
            + 2.0 * payment_risk
        )

    else:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    propensity = expit(assignment_score)

    return np.clip(propensity, 0.01, 0.99)


def generate_dataset(
    n_samples=10000,
    seed=42,
    scenario="standard",
):
    """
    Generate observed data and evaluation-only ground truth.

    Returns
    -------
    observed_data:
        Features, treatment and factual outcome.

    ground_truth:
        Potential outcome probabilities, true uplift
        and historical assignment probabilities.
    """

    rng = np.random.default_rng(seed)

    customers = generate_customer_features(
        n_samples,
        rng,
    )

    # Potential outcome probabilities.
    mu_0 = calculate_baseline_renewal_probability(
        customers
    )

    true_uplift = calculate_true_uplift(
        customers
    )

    mu_1 = np.clip(
        mu_0 + true_uplift,
        0.01,
        0.99,
    )

    # Historical treatment assignment.
    propensity = calculate_propensity(
        customers,
        scenario=scenario,
    )

    treatment = rng.binomial(
        1,
        propensity,
        size=n_samples,
    )

    # Observe only the potential outcome corresponding
    # to the treatment actually received.
    factual_probability = np.where(
        treatment == 1,
        mu_1,
        mu_0,
    )

    outcome = rng.binomial(
        1,
        factual_probability,
        size=n_samples,
    )

    observed_data = customers.copy()

    observed_data["treatment"] = treatment
    observed_data["renewed_30d"] = outcome

    # Ground truth is kept in a separate dataset.
    ground_truth = pd.DataFrame({
        "subscriber_id": customers["subscriber_id"],
        "mu_0": mu_0,
        "mu_1": mu_1,
        "true_ite": mu_1 - mu_0,
        "propensity_score": propensity,
    })

    return observed_data, ground_truth


def save_datasets(
    observed_data,
    ground_truth,
    scenario="standard",
):
    """Save observed data and evaluation truth separately."""

    raw_dir = ROOT_DIR / "data" / "raw"

    truth_dir = (
        ROOT_DIR / "data" / "processed" / "evaluation_only"
    )

    raw_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    observed_path = raw_dir / f"{scenario}_observed_data.csv"

    truth_path = (
        truth_dir / f"{scenario}_ground_truth.csv"
    )

    observed_data.to_csv(
        observed_path,
        index=False,
    )

    ground_truth.to_csv(
        truth_path,
        index=False,
    )

    return observed_path, truth_path
