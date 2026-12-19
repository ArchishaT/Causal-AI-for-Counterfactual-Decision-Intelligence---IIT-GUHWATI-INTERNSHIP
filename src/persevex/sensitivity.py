
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from persevex.data_generator import generate_dataset
from persevex.policy_engine import estimate_propensity


ROOT = Path(__file__).resolve().parents[2]

SEEDS = [42, 123, 2026, 7, 99]
SCENARIOS = ["standard", "weak_overlap"]

BUDGET_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
OFFER_COST_LEVELS = [50, 75, 100, 125, 150, 200]


def load_config():
    with open(ROOT / "configs/config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_experiment_data(seed, scenario, test_size):
    """Regenerate the exact synthetic dataset used by a robustness seed."""

    observed, truth = generate_dataset(
        n_samples=10000,
        seed=seed,
        scenario=scenario,
    )

    train_indices, test_indices = train_test_split(
        np.arange(len(observed)),
        test_size=test_size,
        random_state=seed,
        stratify=observed["treatment"],
    )

    train = observed.iloc[train_indices].reset_index(drop=True)
    test = observed.iloc[test_indices].reset_index(drop=True)

    test_truth = truth.iloc[test_indices].reset_index(drop=True)

    evaluation = test.copy()
    evaluation["true_ite"] = test_truth["true_ite"].to_numpy()

    return train, test, evaluation


def load_model_predictions(seed, scenario):
    """Load predictions from the completed robustness experiments."""

    if scenario == "standard":
        model_file = "causal_forest.csv"
    else:
        model_file = "t-learner.csv"

    prediction_path = (
        ROOT
        / "data/exports/robustness"
        / f"seed_{seed}"
        / scenario
        / model_file
    )

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {prediction_path}\n"
            "Run the existing robustness experiments first."
        )

    predictions = pd.read_csv(prediction_path)

    if "subscriber_id" not in predictions.columns:
        raise ValueError(
            f"{prediction_path} has no subscriber_id column."
        )

    if "estimated_ite" not in predictions.columns:
        if {"estimated_mu_0", "estimated_mu_1"}.issubset(
            predictions.columns
        ):
            predictions["estimated_ite"] = (
                predictions["estimated_mu_1"]
                - predictions["estimated_mu_0"]
            )
        else:
            raise ValueError(
                f"{prediction_path} has no usable ITE predictions."
            )

    if predictions["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber IDs in predictions.")

    return predictions[["subscriber_id", "estimated_ite"]]


def prepare_experiment(seed, scenario, test_size, lower, upper):
    """Prepare predictions, propensity scores and evaluation truth."""

    train, test, evaluation = load_experiment_data(
        seed,
        scenario,
        test_size,
    )

    predictions = load_model_predictions(seed, scenario)

    evaluation = evaluation.merge(
        predictions,
        on="subscriber_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (evaluation["_merge"] != "both").any():
        raise ValueError(
            f"Missing model predictions for seed {seed}, "
            f"scenario {scenario}."
        )

    evaluation = evaluation.drop(columns="_merge")

    if not np.isfinite(evaluation["estimated_ite"]).all():
        raise ValueError("Non-finite ITE predictions detected.")

    # Estimate propensity using observed training data only.
    evaluation["estimated_propensity"] = estimate_propensity(
        train,
        evaluation,
    )

    evaluation["overlap_status"] = np.where(
        (evaluation["estimated_propensity"] < lower)
        | (evaluation["estimated_propensity"] > upper),
        "REVIEW",
        "SUPPORTED",
    )

    return evaluation


def evaluate_selection(
    evaluation,
    selected_ids,
    policy,
    seed,
    scenario,
    parameter_type,
    parameter_value,
    budget_fraction,
    renewal_margin,
    offer_cost,
):
    """Calculate policy metrics using evaluation-only ground truth."""

    selected = evaluation[
        evaluation["subscriber_id"].isin(selected_ids)
    ]

    incremental_renewals = float(selected["true_ite"].sum())

    net_value = (
        incremental_renewals * renewal_margin
        - len(selected) * offer_cost
    )

    return {
        "seed": seed,
        "scenario": scenario,
        "parameter_type": parameter_type,
        "parameter_value": parameter_value,
        "policy": policy,
        "budget_fraction": budget_fraction,
        "offer_cost": offer_cost,
        "subscribers_selected": len(selected),
        "selection_rate": len(selected) / len(evaluation),
        "expected_incremental_renewals": incremental_renewals,
        "expected_incremental_net_value": net_value,
        "review_rate": float(
            (evaluation["overlap_status"] == "REVIEW").mean()
        ),
    }


def run_parameter_experiment(
    evaluation,
    seed,
    scenario,
    parameter_type,
    parameter_value,
    budget_fraction,
    renewal_margin,
    offer_cost,
    random_order,
):
    """Evaluate causal and benchmark policies at one parameter setting."""

    budget_count = int(np.floor(len(evaluation) * budget_fraction))

    data = evaluation.copy()

    data["estimated_incremental_value"] = (
        data["estimated_ite"] * renewal_margin - offer_cost
    )

    # Causal policy: positive expected value and supported overlap.
    candidates = data[
        (data["estimated_incremental_value"] > 0)
        & (data["overlap_status"] == "SUPPORTED")
    ]

    causal_ids = (
        candidates.nlargest(
            budget_count,
            "estimated_incremental_value",
        )["subscriber_id"].tolist()
    )

    # Random benchmark: same contact budget.
    random_ids = (
        data.iloc[random_order[:budget_count]]["subscriber_id"].tolist()
    )

    # Historical assignment-tendency benchmark.
    historical_ids = (
        data.nlargest(
            budget_count,
            "estimated_propensity",
        )["subscriber_id"].tolist()
    )

    policies = {
        "Causal allocation": causal_ids,
        "Random allocation": random_ids,
        "Historical propensity": historical_ids,
        "No offers": [],
    }

    rows = []

    for policy, selected_ids in policies.items():
        rows.append(
            evaluate_selection(
                evaluation=evaluation,
                selected_ids=selected_ids,
                policy=policy,
                seed=seed,
                scenario=scenario,
                parameter_type=parameter_type,
                parameter_value=parameter_value,
                budget_fraction=budget_fraction,
                renewal_margin=renewal_margin,
                offer_cost=offer_cost,
            )
        )

    return rows


def summarize_results(results):
    """Aggregate experimental results across random seeds."""

    return (
        results.groupby(
            [
                "scenario",
                "parameter_type",
                "parameter_value",
                "policy",
            ]
        )
        .agg(
            mean_selected=("subscribers_selected", "mean"),
            mean_selection_rate=("selection_rate", "mean"),
            mean_incremental_renewals=(
                "expected_incremental_renewals",
                "mean",
            ),
            std_incremental_renewals=(
                "expected_incremental_renewals",
                "std",
            ),
            mean_net_value=(
                "expected_incremental_net_value",
                "mean",
            ),
            std_net_value=(
                "expected_incremental_net_value",
                "std",
            ),
            mean_review_rate=("review_rate", "mean"),
        )
        .reset_index()
    )


def create_sensitivity_charts(budget_summary, cost_summary, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)

    scenarios = SCENARIOS

    # Budget sensitivity.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, scenario in zip(axes, scenarios):
        subset = budget_summary[
            (budget_summary["scenario"] == scenario)
            & (budget_summary["policy"] == "Causal allocation")
        ].sort_values("parameter_value")

        ax.plot(
            subset["parameter_value"] * 100,
            subset["mean_net_value"],
            marker="o",
        )

        ax.set_title(f"{scenario.replace('_', ' ').title()}")
        ax.set_xlabel("Contact budget (%)")
        ax.set_ylabel("Mean expected net value")
        ax.grid(True, alpha=0.3)

    fig.suptitle("PERSEVEX — Budget Sensitivity")
    fig.tight_layout()
    fig.savefig(
        figure_dir / "budget_sensitivity.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Offer-cost sensitivity.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, scenario in zip(axes, scenarios):
        subset = cost_summary[
            (cost_summary["scenario"] == scenario)
            & (cost_summary["policy"] == "Causal allocation")
        ].sort_values("parameter_value")

        ax.plot(
            subset["parameter_value"],
            subset["mean_net_value"],
            marker="o",
        )

        ax.set_title(f"{scenario.replace('_', ' ').title()}")
        ax.set_xlabel("Offer cost (simulator units)")
        ax.set_ylabel("Mean expected net value")
        ax.grid(True, alpha=0.3)

    fig.suptitle("PERSEVEX — Offer-Cost Sensitivity")
    fig.tight_layout()
    fig.savefig(
        figure_dir / "offer_cost_sensitivity.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def run_sensitivity():
    settings = load_config()

    renewal_margin = float(settings["economics"]["renewal_margin"])
    baseline_cost = float(settings["economics"]["offer_cost"])
    baseline_budget = float(settings["simulation"]["contact_budget"])

    test_size = float(settings["models"]["test_size"])
    lower = float(settings["overlap"]["propensity_lower"])
    upper = float(settings["overlap"]["propensity_upper"])

    budget_rows = []
    cost_rows = []

    for scenario in SCENARIOS:
        for seed in SEEDS:
            print(
                f"\nPreparing {scenario.upper()} | seed {seed}"
            )

            evaluation = prepare_experiment(
                seed,
                scenario,
                test_size,
                lower,
                upper,
            )

            random_order = np.random.default_rng(seed).permutation(
                len(evaluation)
            )

            # Budget sensitivity: hold offer cost constant.
            for budget in BUDGET_LEVELS:
                budget_rows.extend(
                    run_parameter_experiment(
                        evaluation=evaluation,
                        seed=seed,
                        scenario=scenario,
                        parameter_type="budget",
                        parameter_value=budget,
                        budget_fraction=budget,
                        renewal_margin=renewal_margin,
                        offer_cost=baseline_cost,
                        random_order=random_order,
                    )
                )

            # Cost sensitivity: hold contact budget constant.
            for cost in OFFER_COST_LEVELS:
                cost_rows.extend(
                    run_parameter_experiment(
                        evaluation=evaluation,
                        seed=seed,
                        scenario=scenario,
                        parameter_type="offer_cost",
                        parameter_value=cost,
                        budget_fraction=baseline_budget,
                        renewal_margin=renewal_margin,
                        offer_cost=cost,
                        random_order=random_order,
                    )
                )

    budget_results = pd.DataFrame(budget_rows)
    cost_results = pd.DataFrame(cost_rows)

    budget_summary = summarize_results(budget_results)
    cost_summary = summarize_results(cost_results)

    output_dir = ROOT / "reports" / "sensitivity"
    figure_dir = ROOT / "reports" / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)

    budget_results.to_csv(
        output_dir / "budget_sensitivity.csv",
        index=False,
    )

    cost_results.to_csv(
        output_dir / "cost_sensitivity.csv",
        index=False,
    )

    budget_summary.to_csv(
        output_dir / "budget_sensitivity_summary.csv",
        index=False,
    )

    cost_summary.to_csv(
        output_dir / "cost_sensitivity_summary.csv",
        index=False,
    )

    create_sensitivity_charts(
        budget_summary,
        cost_summary,
        figure_dir,
    )

    print("\n" + "=" * 60)
    print("PERSEVEX SENSITIVITY ANALYSIS COMPLETE")
    print("=" * 60)

    print("\nBUDGET SENSITIVITY — CAUSAL ALLOCATION")

    print(
        budget_summary[
            budget_summary["policy"] == "Causal allocation"
        ].to_string(index=False)
    )

    print("\nOFFER-COST SENSITIVITY — CAUSAL ALLOCATION")

    print(
        cost_summary[
            cost_summary["policy"] == "Causal allocation"
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")
    print(f"Charts saved to: {figure_dir}")


if __name__ == "__main__":
    run_sensitivity()
