# PERSEVEX — System Architecture

## 1. Overview

PERSEVEX is a modular synthetic causal decision intelligence system.

Its architecture separates data generation, causal estimation, diagnostics, decision optimization, policy evaluation, and reporting.

The system is implemented in Python and organized into reusable modules.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["Synthetic Data Generator"] --> B["Observed Dataset"]
    A --> C["Evaluation-only Ground Truth"]

    B --> D["Data Validation"]
    D --> E["Model Training and Evaluation"]

    E --> F["Propensity and Overlap Diagnostics"]
    E --> G["AIPW Estimation"]
    E --> H["T-Learner"]
    E --> I["Causal Forest"]

    F --> J["Policy Engine"]
    H --> J
    I --> J

    J --> K["Subscriber Decision Export"]
    K --> L["Policy Evaluation"]

    C --> M["Ground-Truth Evaluation"]
    L --> M

    M --> N["Robustness Analysis"]
    M --> O["Sensitivity Analysis"]

    N --> P["Visualizations and Reports"]
    O --> P
```

## 3. Core Modules

### Data Generation

**File:** `src/persevex/data_generator.py`

Generates synthetic subscriber characteristics, historical treatment assignment, factual renewal outcomes, and separate evaluation-only ground truth.

Supports standard and weak-overlap scenarios.

### Data Validation

**File:** `src/persevex/validate_data.py`

Provides validation functionality for generated datasets and their expected structure.

### Diagnostics

**File:** `src/persevex/diagnostics.py`

Provides diagnostic functionality for examining treatment assignment and the quality of the data used for causal estimation.

### AIPW Estimation

**File:** `src/persevex/estimators/aipw.py`

Implements Augmented Inverse Probability Weighting for estimating average treatment effects.

### Treatment-Effect Models

**Files:**
- `src/persevex/models/t_learner.py`
- `src/persevex/models/causal_forest.py`

Provide alternative approaches to estimating heterogeneous treatment effects.

### Policy Engine

**File:** `src/persevex/policy_engine.py`

Transforms estimated treatment effects into subscriber-level recommendations.

Considers estimated incremental value, overlap support, and the configured contact budget.

### Robustness Analysis

**File:** `src/persevex/robustness.py`

Evaluates model and policy performance across multiple random seeds and treatment-assignment scenarios.

### Sensitivity Analysis

**File:** `src/persevex/sensitivity.py`

Examines the effect of changing contact budgets and treatment offer costs on policy outcomes.

### Visualizations

**File:** `src/persevex/visualizations.py`

Generates visual summaries of policy comparisons, incremental renewals, net value, and consistency across simulation seeds.

## 4. Data Separation

PERSEVEX maintains a strict distinction between observed data and evaluation-only ground truth.

**Observed data** is used for training, estimation, and policy decisions.

**Ground truth** is reserved for evaluating estimated treatment effects and simulated policy outcomes.

Ground-truth information must not leak into model training or subscriber-level decision-making.

## 5. Outputs

The system produces several categories of outputs:

- Synthetic observed datasets.
- Evaluation-only ground-truth datasets.
- Causal estimation results.
- Propensity and overlap diagnostics.
- Subscriber-level decision exports.
- Policy comparison results.
- Robustness and sensitivity reports.
- Figures and analytical summaries.

## 6. Reproducibility

Experiments use configurable random seeds and treatment-assignment scenarios.

This supports repeatable comparisons across simulation runs.

The configuration file is located at:

`configs/config.yaml`

## 7. Design Principles

PERSEVEX follows these architectural principles:

1. **Modularity:** Each analytical component has a dedicated module.
2. **Reproducibility:** Experiments use controlled random seeds.
3. **Separation of concerns:** Data generation, estimation, decisions, and evaluation are distinct stages.
4. **Leakage prevention:** Evaluation-only ground truth is isolated from decision-making.
5. **Comparative evaluation:** Multiple estimators and allocation policies can be assessed.
6. **Transparency:** Decisions and evaluation outputs are exported for inspection.

## 8. Scope and Limitations

PERSEVEX is currently a synthetic causal decision intelligence prototype.

Its architecture demonstrates a reproducible analytical workflow, but real-world deployment would require validation against actual data, operational integration, and a controlled evaluation of the resulting intervention policy.