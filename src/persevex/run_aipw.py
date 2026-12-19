
import pandas as pd

from persevex.estimators.aipw import estimate_aipw

SCENARIOS = ["standard", "weak_overlap"]

for scenario in SCENARIOS:

    print("\n" + "=" * 55)
    print(f"AIPW ESTIMATION: {scenario.upper()}")
    print("=" * 55)

    data = pd.read_csv(
        f"data/raw/{scenario}_observed_data.csv"
    )

    ground_truth = pd.read_csv(
        f"data/processed/evaluation_only/"
        f"{scenario}_ground_truth.csv"
    )

    result = estimate_aipw(
        data,
        n_splits=5,
        seed=42,
    )

    true_ate = ground_truth["true_ite"].mean()

    raw_difference = (
        data.loc[data["treatment"] == 1, "renewed_30d"].mean()
        - data.loc[data["treatment"] == 0, "renewed_30d"].mean()
    )

    print(f"Raw difference: {raw_difference:.4f}")
    print(f"AIPW estimate: {result['ate']:.4f}")
    print(f"True ATE: {true_ate:.4f}")

    print(
        f"95% CI: "
        f"[{result['ci_lower']:.4f}, "
        f"{result['ci_upper']:.4f}]"
    )

    print(
        f"Standard error: "
        f"{result['standard_error']:.4f}"
    )

    print(
        f"Estimated propensity range: "
        f"{result['propensity_min']:.4f} - "
        f"{result['propensity_max']:.4f}"
    )

    print(
        f"Numerically clipped: "
        f"{result['clipped_fraction']:.2%}"
    )
    from persevex.diagnostics import diagnose_aipw

    diagnose_aipw(result, data["treatment"])