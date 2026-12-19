
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from persevex.data_generator import generate_dataset
from persevex.estimators.aipw import estimate_aipw
import persevex.models.t_learner as t_learner
from persevex.models.causal_forest import run_causal_forest


ROOT = Path(__file__).resolve().parents[2]

SEEDS = [42, 123, 2026, 7, 99]
SCENARIOS = ["standard", "weak_overlap"]

CONTACT_BUDGET = 0.20
RENEWAL_MARGIN = 1000.0
OFFER_COST = 100.0
TEST_SIZE = 0.20


def evaluate_policy(test_data, predictions, scenario, seed):
    """Evaluate causal allocation against simple baselines."""

    test = test_data.copy().reset_index(drop=True)
    preds = predictions.copy().reset_index(drop=True)

    if len(test) != len(preds):
        raise ValueError("Test data and model predictions have different lengths.")

    if "estimated_ite" not in preds.columns:
        raise ValueError("Predictions must contain estimated_ite.")

    if "true_ite" not in test.columns:
        raise ValueError("Evaluation data must contain true_ite.")

    test["estimated_ite"] = preds["estimated_ite"].to_numpy()

    # Estimate propensity using observed training data only.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    features = [
        col for col in test.columns
        if col not in {
            "treatment", "outcome", "mu_0", "mu_1",
            "true_ite", "true_propensity", "estimated_ite"
        }
    ]

    numeric = test[features].select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features if c not in numeric]

    observed = pd.read_csv(
        ROOT / "data" / "raw" / f"{scenario}_observed_data.csv"
    )

    # This file is regenerated for the current seed below by the caller.
    # The caller supplies the matching training data through the module state.
    train = _CURRENT_TRAIN_DATA
    if train is None:
        raise RuntimeError("Training data must be set before evaluating policy.")

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical
        ))

    preprocessor = ColumnTransformer(transformers)

    propensity_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ])

    propensity_model.fit(train[features], train["treatment"])
    propensity = propensity_model.predict_proba(test[features])[:, 1]

    test["estimated_propensity"] = propensity
    test["incremental_value"] = (
        test["estimated_ite"] * RENEWAL_MARGIN - OFFER_COST
    )

    test["review"] = (
        (test["estimated_propensity"] < 0.05)
        | (test["estimated_propensity"] > 0.95)
    )

    budget = int(len(test) * CONTACT_BUDGET)

    eligible = test[
        (~test["review"]) & (test["incremental_value"] > 0)
    ].copy()

    causal = eligible.nlargest(budget, "incremental_value")
    random_baseline = test.sample(
        n=min(budget, len(test)),
        random_state=seed
    )
    historical_baseline = test.nlargest(
        budget, "estimated_propensity"
    )

    policies = {
        "Causal allocation": causal,
        "Random allocation": random_baseline,
        "Historical propensity": historical_baseline,
        "No offers": test.iloc[0:0]
    }

    rows = []

    for name, selected in policies.items():
        incremental_renewals = selected["true_ite"].sum()
        net_value = (
            incremental_renewals * RENEWAL_MARGIN
            - len(selected) * OFFER_COST
        )

        rows.append({
            "seed": seed,
            "scenario": scenario,
            "policy": name,
            "subscribers_selected": len(selected),
            "selection_rate": len(selected) / len(test),
            "expected_incremental_renewals": incremental_renewals,
            "expected_incremental_net_value": net_value
        })

    review_rate = float(test["review"].mean())

    for row in rows:
        row["review_rate"] = review_rate
        row["contact_budget"] = budget

    return rows


_CURRENT_TRAIN_DATA = None


def run_experiment(seed, scenario):
    global _CURRENT_TRAIN_DATA

    print(f"\n{'=' * 60}")
    print(f"SEED: {seed} | SCENARIO: {scenario.upper()}")
    print(f"{'=' * 60}")

    observed, truth = generate_dataset(
        n_samples=10000,
        seed=seed,
        scenario=scenario
    )

    train_indices, test_indices = train_test_split(
        np.arange(len(observed)),
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=observed["treatment"]
    )

    train_data = observed.iloc[train_indices].reset_index(drop=True)
    test_data = observed.iloc[test_indices].reset_index(drop=True)

    _CURRENT_TRAIN_DATA = train_data

    test_truth = truth.iloc[test_indices].reset_index(drop=True)

    evaluation_data = test_data.copy()
    evaluation_data["true_ite"] = test_truth["true_ite"].to_numpy()

    # AIPW estimation on the complete observed dataset.
    aipw = estimate_aipw(
        observed,
        n_splits=5,
        seed=seed
    )

    true_ate = truth["true_ite"].mean()

    aipw_row = {
        "seed": seed,
        "scenario": scenario,
        "estimated_ate": aipw["ate"],
        "true_ate": true_ate,
        "ate_bias": aipw["ate"] - true_ate,
        "standard_error": aipw["standard_error"],
        "ci_lower": aipw["ci_lower"],
        "ci_upper": aipw["ci_upper"],
        "ci_coverage": (
            aipw["ci_lower"] <= true_ate <= aipw["ci_upper"]
        ),
        "propensity_min": aipw["propensity_min"],
        "propensity_max": aipw["propensity_max"],
        "clipped_fraction": aipw["clipped_fraction"]
    }

    print(
        f"AIPW: estimated ATE={aipw['ate']:.4f}, "
        f"true ATE={true_ate:.4f}"
    )

    run_dir = (
        ROOT / "data" / "exports" / "robustness"
        / f"seed_{seed}" / scenario
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    aipw_rows = [aipw_row]
    model_rows = []
    policy_rows = []

    models = [
        ("T-learner", getattr(t_learner, "run_t_learner")),
        ("Causal forest", run_causal_forest)
    ]

    for model_name, model_function in models:
        print(f"\nRunning {model_name}...")

        result = model_function(
            scenario=scenario,
            seed=seed,
            test_size=TEST_SIZE,
            observed_data=observed,
            ground_truth_data=truth,
            export_path=run_dir / f"{model_name.lower().replace(' ', '_')}.csv"
        )

        metrics = result["metrics"].copy()
        metrics.update({
            "seed": seed,
            "scenario": scenario,
            "model": model_name
        })
        model_rows.append(metrics)

        predictions = result["predictions"].reset_index(drop=True)

        if scenario == "standard":
            selected_model = "Causal forest"
        else:
            selected_model = "T-learner"

        if model_name == selected_model:
            policy_rows = evaluate_policy(
                evaluation_data,
                predictions,
                scenario,
                seed
            )

        print(
            f"{model_name}: "
            f"ATE bias={metrics.get('ate_bias', float('nan')):.4f}"
        )

    return aipw_rows, model_rows, policy_rows


def create_report(aipw_df, models_df, policies_df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    aipw_df.to_csv(output_dir / "aipw_robustness.csv", index=False)
    models_df.to_csv(output_dir / "model_robustness.csv", index=False)
    policies_df.to_csv(output_dir / "policy_robustness.csv", index=False)

    model_summary = (
        models_df.groupby(["scenario", "model"])
        .agg(
            mean_ate_bias=("ate_bias", "mean"),
            std_ate_bias=("ate_bias", "std"),
            mean_ite_mae=("ite_mae", "mean"),
            mean_ite_rmse=("ite_rmse", "mean"),
            mean_ite_correlation=("ite_correlation", "mean")
        )
        .reset_index()
    )

    aipw_summary = (
        aipw_df.groupby("scenario")
        .agg(
            mean_ate=("estimated_ate", "mean"),
            mean_bias=("ate_bias", "mean"),
            std_bias=("ate_bias", "std"),
            ci_coverage=("ci_coverage", "mean")
        )
        .reset_index()
    )

    policy_summary = (
        policies_df.groupby(["scenario", "policy"])
        .agg(
            mean_incremental_renewals=(
                "expected_incremental_renewals", "mean"
            ),
            std_incremental_renewals=(
                "expected_incremental_renewals", "std"
            ),
            mean_net_value=(
                "expected_incremental_net_value", "mean"
            ),
            mean_selection_rate=("selection_rate", "mean"),
            mean_review_rate=("review_rate", "mean")
        )
        .reset_index()
    )

    model_summary.to_csv(
        output_dir / "model_summary.csv", index=False
    )
    aipw_summary.to_csv(
        output_dir / "aipw_summary.csv", index=False
    )
    policy_summary.to_csv(
        output_dir / "policy_summary.csv", index=False
    )

    report = [
        "# PERSEVEX — Robustness Report",
        "",
        "Repeated-seed evaluation across synthetic scenarios.",
        "",
        "## AIPW summary",
        aipw_summary.to_string(index=False),
        "",
        "## Heterogeneous treatment effect models",
        model_summary.to_string(index=False),
        "",
        "## Policy evaluation",
        policy_summary.to_string(index=False),
        "",
        "## Interpretation",
        "",
        "- Results are averaged across the evaluated random seeds.",
        "- Confidence interval coverage is empirical coverage across these runs.",
        "- Policy values use simulator ground truth and are expected values,",
        "  not observed real-world revenue.",
        "- Results do not establish universal superiority of either model.",
        ""
    ]

    (output_dir / "ROBUSTNESS_REPORT.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReports saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        choices=[2, 5]
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=SCENARIOS
    )

    args = parser.parse_args()

    aipw_results = []
    model_results = []
    policy_results = []

    selected_seeds = SEEDS[:args.seeds]

    for scenario in args.scenarios:
        for seed in selected_seeds:
            aipw, models, policies = run_experiment(seed, scenario)
            aipw_results.extend(aipw)
            model_results.extend(models)
            policy_results.extend(policies)

    output_dir = ROOT / "reports" / "robustness"

    create_report(
        pd.DataFrame(aipw_results),
        pd.DataFrame(model_results),
        pd.DataFrame(policy_results),
        output_dir
    )


if __name__ == "__main__":
    main()
