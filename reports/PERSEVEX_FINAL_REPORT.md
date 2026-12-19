# PERSEVEX
## Final Technical Report
**Version:** 1.0.0 (Release candidate)  
**Project type:** Synthetic Causal Decision Intelligence System  
**Language:** Python 3.11

---

# 1. Executive Summary

PERSEVEX is a synthetic causal decision intelligence system designed to investigate how causal treatment-effect estimation can improve subscriber retention decisions.

Traditional predictive retention systems often prioritize subscribers based on their probability of renewing. However, subscribers with the highest renewal probability are not necessarily those who benefit most from a retention intervention.

PERSEVEX approaches this problem through individual treatment-effect estimation.

The system generates synthetic subscriber data with confounded historical treatment assignment and heterogeneous treatment effects. It implements multiple causal estimation approaches, evaluates treatment-assignment overlap, and uses estimated incremental value to allocate a limited intervention budget.

The system also includes robustness testing, sensitivity analysis, policy comparisons, and visual reporting.

Across five simulation seeds, the causal allocation policy achieved higher expected incremental renewals and net value than random allocation and historical propensity-based allocation in both simulated treatment-assignment scenarios.

These results demonstrate the potential of causal allocation under the assumptions of the synthetic environment. They do not establish real-world business effectiveness.

# 2. Problem Statement

Subscription businesses frequently use retention interventions such as discounts, incentives, or targeted offers.

A major challenge is determining which subscribers should receive these interventions when the available contact budget is limited.

A subscriber who is already highly likely to renew may not need an incentive. Another subscriber may have a lower baseline renewal probability but respond strongly to an intervention.

Consequently, optimizing for renewal probability alone can result in inefficient resource allocation.

PERSEVEX investigates an alternative:

**Allocate interventions according to estimated incremental treatment benefit rather than baseline renewal probability alone.**

The central objective is to estimate which subscribers are likely to renew because of an intervention and prioritize those subscribers within a defined economic and operational budget.

# 3. System Overview

PERSEVEX consists of the following major components:

1. Synthetic data generation.
2. Data validation and diagnostics.
3. Average treatment-effect estimation.
4. Individual treatment-effect modelling.
5. Overlap assessment.
6. Policy optimization.
7. Economic evaluation.
8. Robustness and sensitivity analysis.
9. Visualization and reporting.

## 3.1 Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Data manipulation | Pandas |
| Numerical computation | NumPy |
| Statistical functions | SciPy |
| Machine learning | Scikit-learn |
| Testing | Pytest |
| Configuration | YAML |
| Visualization | Matplotlib |
| Version control | Git and GitHub |

## 3.2 Project Structure

```text
PERSEVEX/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── exports/
│
├── docs/
│   ├── causal_dag.md
│   ├── system_architecture.md
│   ├── methodology.md
│   └── data_dictionary.md
│
├── reports/
│   ├── figures/
│   ├── robustness/
│   ├── sensitivity/
│   └── PERSEVEX_FINAL_REPORT.md
│
├── src/
│   └── persevex/
│       ├── data_generator.py
│       ├── diagnostics.py
│       ├── policy_engine.py
│       ├── robustness.py
│       ├── run_aipw.py
│       ├── sensitivity.py
│       ├── validate_data.py
│       ├── visualizations.py
│       │
│       ├── estimators/
│       │   └── aipw.py
│       │
│       └── models/
│           ├── causal_forest.py
│           └── t_learner.py
│
└── tests/
    ├── test_core.py
    ├── test_models.py
    └── test_policy.py
```

# 4. Synthetic Data Generation

PERSEVEX uses a configurable synthetic data generator to create subscriber populations.

The default configuration generates 10,000 subscribers using random seed 42.

## 4.1 Subscriber Characteristics

The generated dataset contains six pre-treatment characteristics:

- Tenure in months.
- Subscription plan tier.
- Usage days during the previous 30 days.
- Support tickets during the previous 90 days.
- Late payments during the previous six months.
- Payment method.

Treatment assignment and factual renewal outcomes are subsequently generated.

## 4.2 Confounded Treatment Assignment

Historical treatment assignment depends on subscriber usage, support interactions, and payment history.

The simulated propensity score is:

\[
e(X_i)=P(T_i=1\mid X_i)
\]

Two scenarios are implemented:

**Standard scenario**

Represents moderately probabilistic historical treatment assignment.

**Weak-overlap scenario**

Uses a more deterministic assignment mechanism, creating reduced common support between treatment groups.

This allows PERSEVEX to investigate how causal estimation and policy allocation behave under different treatment-assignment conditions.

## 4.3 Heterogeneous Treatment Effects

The simulator deliberately introduces different treatment-effect segments:

- Strong positive uplift.
- Moderate positive uplift.
- Negative uplift.
- Negligible uplift.

Tenure additionally modifies treatment effectiveness.

This allows the system to evaluate whether individual treatment-effect models can distinguish between subscribers who benefit differently from an intervention.

# 5. Causal Methodology

## 5.1 Potential Outcomes Framework

PERSEVEX uses the potential outcomes framework.

For each subscriber:

\[
Y_i(0)=\text{Potential outcome without treatment}
\]

\[
Y_i(1)=\text{Potential outcome with treatment}
\]

The individual treatment effect is:

\[
ITE_i=Y_i(1)-Y_i(0)
\]

In the synthetic environment, the corresponding potential renewal probabilities are known:

\[
\mu_0(X_i)=P(Y_i=1\mid T_i=0,X_i)
\]

\[
\mu_1(X_i)=P(Y_i=1\mid T_i=1,X_i)
\]

Therefore, the true simulated treatment effect is:

\[
ITE_i=\mu_1(X_i)-\mu_0(X_i)
\]

Only the outcome corresponding to the treatment actually received is observed.

The separate ground-truth dataset contains the counterfactual probabilities and is reserved for evaluation.

## 5.2 AIPW Estimation

Augmented Inverse Probability Weighting combines outcome modelling with propensity estimation.

Its estimator is:

\[
\hat{\tau}_{AIPW}=
\frac{1}{n}\sum_{i=1}^{n}
\left[
\hat{\mu}_1(X_i)-\hat{\mu}_0(X_i)
+\frac{T_i(Y_i-\hat{\mu}_1(X_i))}{\hat e(X_i)}
-\frac{(1-T_i)(Y_i-\hat{\mu}_0(X_i))}{1-\hat e(X_i)}
\right]
\]

AIPW is used to estimate the average treatment effect and compare the estimated result against the known synthetic ground truth.

In one recorded standard-scenario experiment:

| Metric | Result |
|---|---:|
| Raw difference | 0.0737 |
| AIPW estimate | 0.1278 |
| True average treatment effect | 0.1144 |
| 95% confidence interval | [0.1101, 0.1454] |
| Standard error | 0.0090 |

The AIPW estimate was close to the simulated true average treatment effect in this run.

This is an individual experiment result, not an aggregate performance claim across all seeds.

## 5.3 Heterogeneous Treatment-Effect Models

PERSEVEX implements two additional approaches.

**T-Learner**

Trains separate outcome models for treated and untreated subscribers and estimates their difference.

\[
\hat{\tau}(X)=\hat{\mu}_1(X)-\hat{\mu}_0(X)
\]

**Causal Forest**

Uses a causal forest approach to estimate heterogeneous treatment effects across subscriber characteristics.

The two models provide alternative estimates for downstream policy allocation.

# 6. Overlap Diagnostics

Reliable observational causal estimation requires adequate overlap in treatment probabilities.

The configured propensity bounds are:

\[
0.05\leq\hat e(X)\leq0.95
\]

Observations outside these bounds can be flagged for review.

The weak-overlap scenario deliberately challenges this condition.

Overlap diagnostics are important because highly deterministic treatment assignment can make it difficult to estimate what would have happened under the alternative treatment condition.

# 7. Policy Engine

The policy engine converts estimated treatment effects into subscriber-level decisions.

## 7.1 Economic Value

Expected incremental net value is calculated as:

\[
V_i=\hat{\tau}(X_i)\times M-C
\]

Where:

- \(V_i\) is estimated incremental net value.
- \(\hat{\tau}(X_i)\) is estimated treatment effect.
- \(M\) is the renewal margin.
- \(C\) is the treatment offer cost.

The default economic configuration uses:

| Parameter | Value |
|---|---:|
| Renewal margin | 1,000 |
| Offer cost | 100 |
| Contact budget | 20% |

## 7.2 Allocation Logic

The policy engine:

1. Loads subscriber-level treatment-effect predictions.
2. Evaluates estimated incremental value.
3. Checks overlap support.
4. Excludes ineligible or unsupported cases.
5. Prioritizes eligible subscribers.
6. Respects the configured contact budget.
7. Exports subscriber-level decisions.

The resulting decision records include estimated uplift, expected incremental value, recommended action, model information, scenario, and decision reason.

# 8. Policy Evaluation

The causal allocation policy is compared against three alternatives:

- Random allocation.
- Historical propensity-based allocation.
- No offers.

The policy evaluation uses synthetic potential outcomes to estimate the expected incremental renewals and net value associated with each allocation strategy.

## 8.1 Five-Seed Policy Comparison

The following values are five-seed averages from the recorded robustness evaluation.

### Standard scenario

| Policy | Expected incremental renewals | Expected incremental net value |
|---|---:|---:|
| Causal allocation | 96.41 | 56,413.59 |
| Historical propensity | 51.06 | 11,064.40 |
| Random allocation | 47.11 | 7,113.65 |
| No offers | 0.00 | 0.00 |

### Weak-overlap scenario

| Policy | Expected incremental renewals | Expected incremental net value |
|---|---:|---:|
| Causal allocation | 98.07 | 58,070.36 |
| Historical propensity | 46.33 | 6,327.58 |
| Random allocation | 44.55 | 4,554.57 |
| No offers | 0.00 | 0.00 |

## 8.2 Interpretation

Across the recorded five-seed experiments, causal allocation achieved higher expected incremental renewals and net value than the benchmark policies in both scenarios.

The results support the central hypothesis being investigated:

**Prioritizing subscribers according to estimated incremental treatment benefit can outperform allocation based on random selection or historical targeting in the specified synthetic environment.**

However, the weak-overlap scenario also demonstrates why overlap diagnostics and review mechanisms matter.

These results should not be interpreted as proof that causal allocation will outperform every alternative on real subscriber data.

# 9. Sensitivity Analysis

Sensitivity analysis investigates how policy outcomes change when operational and economic parameters are varied.

Two dimensions are evaluated:

1. Contact budget.
2. Treatment offer cost.

## 9.1 Budget Sensitivity

The contact budget was evaluated at 5%, 10%, 15%, 20%, 25%, and 30%.

At the default 20% budget, one recorded sensitivity experiment produced:

| Scenario | Selected subscribers | Expected incremental renewals | Expected incremental net value |
|---|---:|---:|---:|
| Standard | 400 | 96.41 | 56,413.59 |
| Weak overlap | 400 | 97.94 | 57,940.47 |

The five-seed robustness averages in Section 8 are separate results and should not be confused with this individual sensitivity experiment.

### Findings

- Increasing the contact budget increased expected incremental renewals.
- Additional renewals increased at a diminishing marginal rate.
- A larger budget increased total expected net value across the tested range.
- The weak-overlap scenario produced a higher review burden.

At a 30% budget, the recorded sensitivity experiment selected 600 subscribers in both scenarios.

## 9.2 Offer-Cost Sensitivity

Offer cost was evaluated at 50, 75, 100, 125, 150, and 200.

At a fixed 20% contact budget, increasing offer cost reduced expected incremental net value.

Expected incremental renewals remained constant because the subscriber ranking and selected population remained unchanged in the tested implementation.

This demonstrates that intervention economics can materially affect the value of an allocation policy even when its estimated treatment-effect ranking remains stable.

## 9.3 Interpretation

The sensitivity analysis suggests that the contact budget and intervention cost should be treated as explicit policy parameters rather than fixed assumptions.

The best operational allocation depends not only on estimated treatment effects but also on available capacity and intervention economics.

# 10. Robustness Analysis

PERSEVEX evaluates performance across five random seeds:

\[
S=\{42,123,2026,7,99\}
\]

Each seed is evaluated under both treatment-assignment scenarios.

This produces repeated experiments that help assess whether the observed policy results depend heavily on one random sample.

The robustness module evaluates:

- AIPW estimation.
- Treatment-effect model behaviour.
- Policy performance.
- Incremental renewals.
- Incremental net value.
- Review rates.

The generated outputs include:

- `aipw_robustness.csv`
- `model_robustness.csv`
- `policy_robustness.csv`
- `ROBUSTNESS_REPORT.md`

The visualization module also generates:

- `policy_incremental_renewals.png`
- `policy_net_value.png`
- `policy_seed_consistency.png`

The recorded five-seed policy averages show that causal allocation maintained its advantage over the two allocation benchmarks in both simulated scenarios.

A complete assessment of model-level consistency should also consider the individual model robustness results, not only downstream policy performance.

# 11. Limitations

PERSEVEX is a synthetic simulation and decision-policy prototype.

Its results depend on the assumptions and mechanisms built into its data generator.

Important limitations include:

### 11.1 Synthetic Data

The subscriber population and treatment outcomes are simulated. They do not represent actual customer behaviour.

### 11.2 No Unobserved Confounding

The simulated treatment-assignment mechanism depends on observed subscriber characteristics.

The environment does not introduce unobserved confounders.

Real-world observational data may contain unmeasured variables that influence both treatment assignment and outcomes.

### 11.3 Known Ground Truth

The simulator provides potential outcome probabilities that would not ordinarily be available in a real observational setting.

This makes it possible to evaluate estimation accuracy, but it also means that success in the simulator does not guarantee success on real data.

### 11.4 Model Dependence

Treatment-effect estimates depend on model specification, data quality, overlap, and sample characteristics.

### 11.5 Simplified Economics

The economic evaluation uses configurable renewal margins and offer costs.

It does not account for every possible business cost, customer interaction, or long-term effect.

### 11.6 Limited Operational Scope

PERSEVEX is not yet a production retention platform. It does not establish real-world intervention effectiveness or replace operational and human oversight.

# 12. Proposed Randomized Controlled Pilot

Before using a causal allocation policy in a real retention operation, its performance should be assessed through a controlled randomized pilot.

The proposed pilot would compare the causal allocation strategy against a suitable benchmark using real, appropriately governed subscriber data.

## 12.1 Objective

Determine whether selecting subscribers according to estimated incremental treatment benefit improves retention outcomes and economic value compared with an existing allocation strategy.

## 12.2 Proposed Experimental Groups

| Group | Allocation approach |
|---|---|
| Treatment group | Eligible subscribers selected by the causal policy receive the intervention. |
| Control group | Comparable eligible subscribers are randomly assigned to receive no intervention. |
| Benchmark group | Where operationally appropriate, subscribers are selected using the existing allocation policy. |

The precise design should be determined before recruitment and should avoid contamination between groups.

## 12.3 Experimental Design

1. Define the target subscriber population and eligibility criteria.
2. Validate the data and estimate treatment effects using historical information.
3. Assess propensity overlap and exclude or separately investigate unsupported regions.
4. Determine the sample size using a prospective statistical power calculation.
5. Randomize eligible subscribers into the experimental groups.
6. Keep the intervention and outcome definitions consistent.
7. Measure renewal outcomes over the predefined observation window.
8. Compare incremental renewals, net value, and customer-related guardrails.
9. Report uncertainty and any differences between expected and observed performance.

## 12.4 Primary Metrics

- Renewal rate.
- Incremental renewal rate.
- Incremental net value.
- Intervention cost per additional renewal.

## 12.5 Guardrail Metrics

- Customer complaints.
- Unsubscribes and opt-outs.
- Unintended differences in treatment across subscriber groups.
- Operational contact limits.
- Data quality and eligibility errors.

## 12.6 Pilot Safeguards

The pilot should include:

- Appropriate authorization and privacy protections for subscriber data.
- Clear intervention eligibility rules.
- A predefined analysis plan.
- Human review of unusual or unsupported decisions.
- A process for stopping or modifying the pilot if predefined guardrails are breached.
- Independent review of results before any broader rollout.

No real-world rollout should be justified solely by synthetic simulation results.

# 13. Conclusion

PERSEVEX demonstrates a modular workflow for applying causal inference to subscriber retention allocation.

It moves beyond predicting renewal probability by estimating incremental treatment effects and using those estimates to inform economically constrained decisions.

The project integrates synthetic data generation, AIPW estimation, heterogeneous treatment-effect modelling, overlap diagnostics, policy optimization, economic evaluation, robustness testing, and sensitivity analysis.

The recorded simulations show that causal allocation outperformed random and historical propensity-based allocation in the tested synthetic scenarios.

The next major research and engineering step is to validate the approach using appropriately governed real-world data and a randomized controlled pilot.

**PERSEVEX establishes a reproducible foundation for exploring causal decision intelligence and economically informed intervention allocation.**

---

*End of report.*

**Reproducibility note:** All reported values are simulation-specific. Refer to the generated CSV files and experiment configuration for the underlying results. Results from individual sensitivity runs and five-seed robustness averages are identified separately above.