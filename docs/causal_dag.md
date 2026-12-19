# PERSEVEX — Causal DAG

## 1. Purpose

This document describes the causal structure assumed by the PERSEVEX synthetic data generator.

The Directed Acyclic Graph (DAG) represents the relationships between subscriber characteristics, historical treatment assignment, and renewal outcomes.

It provides the conceptual foundation for causal effect estimation.

## 2. Variables

### Pre-treatment characteristics

| Variable | Description |
|---|---|
| Tenure | Subscriber's time with the service. |
| Plan tier | Subscription category. |
| Usage | Number of active usage days in the previous 30 days. |
| Support tickets | Support interactions during the previous 90 days. |
| Late payments | Late payments during the previous six months. |
| Payment method | Subscriber's payment method. |

### Treatment

\(T\) represents whether a subscriber receives the simulated retention intervention.

### Outcome

\(Y\) represents whether the subscriber renews within the simulated 30-day outcome window.

## 3. Causal Structure

```mermaid
flowchart TD
    TEN["Tenure"]
    PLAN["Plan tier"]
    USAGE["Usage days"]
    SUPPORT["Support tickets"]
    LATE["Late payments"]
    PAYMENT["Payment method"]

    T["Treatment assignment"]
    Y["Renewal outcome"]

    TEN --> T
    USAGE --> T
    SUPPORT --> T
    LATE --> T

    TEN --> Y
    PLAN --> Y
    USAGE --> Y
    SUPPORT --> Y
    LATE --> Y
    PAYMENT --> Y

    T --> Y
```

## 4. Interpretation

The simulator introduces confounding through historical treatment assignment.

Usage, support tickets, and late payments influence both treatment assignment and baseline renewal probability. Consequently, treated and untreated subscribers may differ systematically before receiving treatment.

A simple comparison of their observed renewal rates may therefore fail to recover the causal treatment effect.

The DAG also shows that tenure, plan tier, usage, support tickets, late payments, and payment method influence renewal outcomes.

Treatment assignment directly influences the renewal outcome through the simulated intervention.

## 5. Heterogeneous Treatment Effects

Treatment effectiveness is not assumed to be identical across subscribers.

The simulator assigns different uplift levels based on subscriber characteristics:

- Strong positive uplift.
- Moderate positive uplift.
- Negative uplift.
- Negligible uplift.

Tenure additionally modifies treatment effectiveness.

These mechanisms allow PERSEVEX to evaluate whether individual treatment-effect models can distinguish subscribers who are more likely to benefit from an intervention.

## 6. Identification Assumptions

The synthetic environment is designed around the following assumptions:

**Conditional exchangeability**

Given the simulated pre-treatment characteristics, treatment assignment is independent of the potential outcomes.

\[
(Y(0),Y(1))\perp T\mid X
\]

**Positivity**

Subscribers should have a non-zero probability of receiving either treatment condition within the population being evaluated.

\[
0<P(T=1\mid X)<1
\]

The weak-overlap scenario deliberately makes this condition more difficult to satisfy in practice.

**Consistency**

The observed outcome corresponds to the potential outcome associated with the treatment actually received.

\[
Y=T Y(1)+(1-T)Y(0)
\]

## 7. Limitations

The simulator does not introduce unobserved confounding.

Its causal assumptions are known by construction, unlike most real-world observational datasets.

Therefore, successful estimation on PERSEVEX demonstrates performance under the specified synthetic assumptions, not guaranteed identification or effectiveness in real-world environments.