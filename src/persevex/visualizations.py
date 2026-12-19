
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "reports" / "robustness" / "policy_robustness.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"

POLICY_ORDER = [
    "Causal allocation",
    "Historical propensity",
    "Random allocation",
    "No offers",
]

POLICY_COLORS = {
    "Causal allocation": "#2563eb",
    "Historical propensity": "#d97706",
    "Random allocation": "#64748b",
    "No offers": "#94a3b8",
}


def load_results():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find robustness results: {INPUT_FILE}\n"
            "Run the robustness experiment first."
        )

    data = pd.read_csv(INPUT_FILE)

    required = {
        "seed",
        "scenario",
        "policy",
        "expected_incremental_renewals",
        "expected_incremental_net_value",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Policy results are missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Policy results file is empty.")

    return data


def summarize_results(data):
    metrics = [
        "expected_incremental_renewals",
        "expected_incremental_net_value",
    ]

    summary = (
        data.groupby(["scenario", "policy"])[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in column if part).strip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    summary["policy"] = pd.Categorical(
        summary["policy"],
        categories=POLICY_ORDER,
        ordered=True,
    )

    summary = summary.sort_values(
        ["scenario", "policy"]
    )

    return summary


def plot_metric(
    summary,
    metric,
    title,
    ylabel,
    filename,
    show_error_bars=True,
):
    scenarios = ["standard", "weak_overlap"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
        sharey=False,
    )

    for ax, scenario in zip(axes, scenarios):
        subset = summary[
            summary["scenario"] == scenario
        ].copy()

        subset = subset.sort_values("policy")

        means = subset[f"{metric}_mean"].to_numpy()

        stds = subset[f"{metric}_std"].fillna(0).to_numpy()

        policies = subset["policy"].astype(str).tolist()

        colors = [
            POLICY_COLORS.get(policy, "#64748b")
            for policy in policies
        ]

        bars = ax.bar(
            policies,
            means,
            color=colors,
            width=0.65,
            edgecolor="black",
            linewidth=0.5,
            yerr=stds if show_error_bars else None,
            capsize=4,
        )

        ax.set_title(
            scenario.replace("_", " ").title(),
            fontsize=13,
            fontweight="bold",
        )

        ax.set_ylabel(ylabel)
        ax.set_xlabel("Policy")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.tick_params(axis="x", rotation=20)

        for bar, value in zip(bars, means):
            ax.annotate(
                f"{value:,.1f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def plot_policy_consistency(data):
    scenarios = ["standard", "weak_overlap"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
        sharey=False,
    )

    for ax, scenario in zip(axes, scenarios):
        subset = data[
            data["scenario"] == scenario
        ].copy()

        for policy in POLICY_ORDER:
            policy_data = subset[
                subset["policy"] == policy
            ].sort_values("seed")

            if policy_data.empty:
                continue

            ax.plot(
                policy_data["seed"].astype(str),
                policy_data["expected_incremental_renewals"],
                marker="o",
                linewidth=2,
                label=policy,
                color=POLICY_COLORS[policy],
            )

        ax.set_title(
            scenario.replace("_", " ").title(),
            fontweight="bold",
        )

        ax.set_xlabel("Random seed")
        ax.set_ylabel("Expected incremental renewals")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Policy Performance Across Random Seeds",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "policy_seed_consistency.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    print("=" * 65)
    print("PERSEVEX POLICY VISUALIZATION")
    print("=" * 65)

    data = load_results()

    summary = summarize_results(data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = (
        ROOT
        / "reports"
        / "robustness"
        / "policy_visualization_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print("\nPOLICY SUMMARY")
    print(summary.to_string(index=False))

    plot_metric(
        summary,
        metric="expected_incremental_renewals",
        title="Policy Comparison: Expected Incremental Renewals",
        ylabel="Mean incremental renewals",
        filename="policy_incremental_renewals.png",
    )

    plot_metric(
        summary,
        metric="expected_incremental_net_value",
        title="Policy Comparison: Expected Net Value",
        ylabel="Mean incremental net value",
        filename="policy_net_value.png",
    )

    plot_policy_consistency(data)

    print("\n" + "=" * 65)
    print("POLICY VISUALIZATION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
