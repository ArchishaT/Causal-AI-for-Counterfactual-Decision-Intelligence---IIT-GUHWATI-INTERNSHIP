
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]


def validate_scenario(scenario):

    observed_path = (
        ROOT_DIR / "data" / "raw"
        / f"{scenario}_observed_data.csv"
    )

    truth_path = (
        ROOT_DIR / "data" / "processed"
        / "evaluation_only"
        / f"{scenario}_ground_truth.csv"
    )

    observed = pd.read_csv(observed_path)
    truth = pd.read_csv(truth_path)

    data = observed.merge(
        truth,
        on="subscriber_id",
        validate="one_to_one",
    )

    treated = data[data["treatment"] == 1]
    untreated = data[data["treatment"] == 0]

    print("\n" + "=" * 55)
    print(f"SCENARIO: {scenario.upper()}")
    print("=" * 55)

    print("\n1. Renewal rates")

    print(
        f"Treated renewal rate: "
        f"{treated['renewed_30d'].mean():.4f}"
    )

    print(
        f"Untreated renewal rate: "
        f"{untreated['renewed_30d'].mean():.4f}"
    )

    raw_difference = (
        treated["renewed_30d"].mean()
        - untreated["renewed_30d"].mean()
    )

    print(
        f"Raw difference: {raw_difference:.4f}"
    )

    print("\n2. Ground truth")

    print(
        f"True ATE: {data['true_ite'].mean():.4f}"
    )

    print(
        f"Average mu_0: {data['mu_0'].mean():.4f}"
    )

    print(
        f"Average mu_1: {data['mu_1'].mean():.4f}"
    )

    print("\n3. Propensity distribution")

    print(
        data["propensity_score"].quantile(
            [0, 0.05, 0.25, 0.50, 0.75, 0.95, 1]
        ).to_string()
    )

    weak = (
        (data["propensity_score"] < 0.05)
        | (data["propensity_score"] > 0.95)
    )

    print(
        f"\nCustomers outside [0.05, 0.95]: "
        f"{weak.sum()} ({weak.mean():.2%})"
    )

    print("\n4. Treatment group sizes")

    print(f"Treated: {len(treated)}")
    print(f"Untreated: {len(untreated)}")


if __name__ == "__main__":

    for scenario in ["standard", "weak_overlap"]:
        validate_scenario(scenario)
