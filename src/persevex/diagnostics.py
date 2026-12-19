
import numpy as np
import pandas as pd


def diagnose_aipw(result, treatment):
    propensity = np.asarray(result["propensity_scores"])
    pseudo = np.asarray(result["pseudo_outcomes"])
    treatment = np.asarray(treatment)

    propensity = np.clip(propensity, 1e-6, 1 - 1e-6)

    # 1. Propensity overlap
    treated = propensity[treatment == 1]
    control = propensity[treatment == 0]

    print("\n1. PROPENSITY OVERLAP")
    print("Treated:", np.quantile(treated, [0, .05, .25, .5, .75, .95, 1]))
    print("Control:", np.quantile(control, [0, .05, .25, .5, .75, .95, 1]))

    # 2. Inverse propensity weights
    weights = np.where(
        treatment == 1,
        1 / propensity,
        1 / (1 - propensity)
    )

    print("\n2. IPW WEIGHT DISTRIBUTION")
    print(pd.Series(weights).describe(
        percentiles=[.50, .90, .95, .99, .999]
    ))

    # 3. Effective sample size
    ess = (weights.sum() ** 2) / (weights ** 2).sum()

    print("\n3. EFFECTIVE SAMPLE SIZE")
    print(f"ESS: {ess:.2f}")
    print(f"Original sample size: {len(weights)}")
    print(f"ESS / N: {ess / len(weights):.4f}")

    # 4. AIPW pseudo-outcomes
    print("\n4. PSEUDO-OUTCOME DISTRIBUTION")
    print(pd.Series(pseudo).describe(
        percentiles=[.01, .05, .50, .95, .99]
    ))
