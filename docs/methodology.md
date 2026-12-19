# PERSEVEX — Methodology

## 1. Overview

PERSEVEX is a synthetic causal decision intelligence system designed to evaluate how treatment-effect estimation can improve subscriber retention decisions.

Rather than predicting which subscribers are most likely to renew, PERSEVEX estimates which subscribers are most likely to renew *because of an intervention*.

The system combines synthetic data generation, causal effect estimation, overlap diagnostics, decision optimization, economic evaluation, and robustness analysis.

## 2. Synthetic Data Generation

The simulator generates subscriber characteristics before treatment assignment.

The pre-treatment features are:

- `tenure_months`
- `plan_tier`
- `usage_days_30d`
- `support_tickets_90d`
- `late_payments_6m`
- `payment_method`

Treatment assignment is simulated using a propensity model:

\[
e(X_i)=P(T_i=1\mid X_i)
\]

where \(X_i\) represents subscriber characteristics and \(T_i\) indicates whether the subscriber receives treatment.

Two assignment scenarios are supported:

- **Standard:** Moderately probabilistic historical treatment assignment.
- **Weak overlap:** More deterministic treatment assignment, producing reduced common support.

## 3. Potential Outcomes Framework

PERSEVEX uses the potential outcomes framework.

For each subscriber:

- \(Y_i(0)\): potential renewal outcome without treatment.
- \(Y_i(1)\): potential renewal outcome with treatment.

The conditional average treatment effect is:

\[
\tau(X_i)=E[Y_i(1)-Y_i(0)\mid X_i]
\]

The simulator generates potential renewal probabilities:

\[
\mu_0(X_i)=P(Y_i=1\mid T_i=0,X_i)
\]

\[
\mu_1(X_i)=P(Y_i=1\mid T_i=1,X_i)
\]

The true individual treatment effect is:

\[
ITE_i=\mu_1(X_i)-\mu_0(X_i)
\]

Treatment effects are heterogeneous and include positive, negligible, and negative uplift segments.

Only the outcome corresponding to the treatment actually received is observed. The other potential outcome remains counterfactual.

## 4. Ground Truth Separation

The simulator exports two separate datasets:

**Observed dataset**

Contains subscriber features, treatment assignment, and factual renewal outcome.

**Evaluation-only ground truth**

Contains:

- `mu_0`
- `mu_1`
- `true_ite`
- `propensity_score`

Ground truth is reserved for simulation evaluation and must not enter model training or policy decisions.

This separation helps prevent information leakage.

## 5. Causal Effect Estimation

PERSEVEX implements multiple estimation approaches.

### AIPW

Augmented Inverse Probability Weighting combines outcome models and propensity estimates to estimate the average treatment effect.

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

### T-Learner

The T-Learner trains separate outcome models for treated and untreated observations.

Its estimated treatment effect is:

\[
\hat{\tau}(X)=\hat{\mu}_1(X)-\hat{\mu}_0(X)
\]

### Causal Forest

The causal forest estimates heterogeneous treatment effects across subscriber characteristics, allowing treatment-effect variation between individuals.

## 6. Overlap Diagnostics

Causal estimation requires sufficient overlap in treatment probabilities.

The propensity score is:

\[
e(X)=P(T=1\mid X)
\]

PERSEVEX evaluates whether subscribers have sufficiently plausible probabilities of receiving either treatment.

The configured diagnostic bounds are:

\[
0.05\leq \hat e(X)\leq 0.95
\]

Observations outside the configured bounds can be flagged for review.

The weak-overlap scenario tests the system under more difficult assignment conditions.

## 7. Decision Policy

The policy engine uses estimated treatment effects to prioritize subscribers.

Expected incremental net value is calculated as:

\[
V_i=\hat{\tau}(X_i)\times M-C
\]

where:

- \(M\) is the renewal margin.
- \(C\) is the treatment offer cost.

Subscribers with positive estimated incremental value and sufficient overlap support are eligible for selection.

The engine respects a configurable contact budget and prioritizes eligible subscribers according to estimated incremental value.

The resulting decision export includes subscriber identifiers, estimated uplift, expected incremental value, recommended actions, and decision reasons.

## 8. Policy Evaluation

The causal allocation policy is compared against:

- Random allocation.
- Historical propensity-based allocation.
- No-offer baseline.

Evaluation uses the synthetic ground truth to estimate expected incremental renewals and net value.

These results are simulation-based estimates, not observed real-world business outcomes.

## 9. Robustness and Sensitivity Analysis

PERSEVEX evaluates performance across multiple random seeds and two treatment-assignment scenarios.

Sensitivity analysis examines:

- Different contact-budget levels.
- Different treatment offer costs.

Robustness analysis evaluates whether the policy's performance remains consistent across repeated simulations and assignment conditions.

## 10. Limitations

PERSEVEX is a synthetic simulation and decision-policy prototype.

Its conclusions depend on the assumptions built into the data generator, including:

- Correctly specified synthetic potential outcome mechanisms.
- No unobserved confounding in the simulated assignment process.
- Binary treatment and renewal outcomes.
- Simulated treatment costs and renewal margins.
- Adequate overlap for the relevant population.

Performance on synthetic data does not establish real-world effectiveness.

Before operational deployment, the policy should be evaluated through a properly designed randomized controlled pilot with appropriate oversight.