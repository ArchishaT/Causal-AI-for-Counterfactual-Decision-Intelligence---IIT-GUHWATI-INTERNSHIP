
from src.persevex.data_generator import (
    generate_dataset,
    save_datasets,
)


def main():
    print("=" * 55)
    print("       PERSEVEX")
    print(" Causal Decision Intelligence")
    print("=" * 55)

    scenarios = ["standard", "weak_overlap"]

    for scenario in scenarios:

        print(f"\nGenerating scenario: {scenario}")

        observed, truth = generate_dataset(
            n_samples=10000,
            seed=42,
            scenario=scenario,
        )

        observed_path, truth_path = save_datasets(
            observed,
            truth,
            scenario=scenario,
        )

        print(f"Subscribers: {len(observed)}")
        print(
            f"Treatment rate: "
            f"{observed['treatment'].mean():.2%}"
        )
        print(
            f"Observed renewal rate: "
            f"{observed['renewed_30d'].mean():.2%}"
        )
        print(
            f"True average treatment effect: "
            f"{truth['true_ite'].mean():.4f}"
        )
        print(
            f"Propensity range: "
            f"{truth['propensity_score'].min():.4f} "
            f"to "
            f"{truth['propensity_score'].max():.4f}"
        )

        print(f"Observed data: {observed_path}")
        print(f"Ground truth: {truth_path}")

    print("\nData generation completed successfully.")


if __name__ == "__main__":
    main()
