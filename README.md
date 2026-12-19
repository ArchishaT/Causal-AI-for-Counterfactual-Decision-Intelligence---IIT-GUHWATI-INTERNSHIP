# PERSEVEX

### Causal Decision Intelligence for Retention Optimization

**PERSEVEX** is a synthetic causal decision intelligence system designed to estimate heterogeneous treatment effects and optimize subscriber-retention decisions under operational and economic constraints.

Rather than targeting subscribers based solely on their likelihood of renewal, PERSEVEX estimates the incremental effect of an intervention and prioritizes subscribers expected to benefit from it.

> **Core principle:** Predicting who will renew is different from identifying who will renew because of an intervention.

---

## Key Capabilities

- **Synthetic data generation:** Reproducible subscriber datasets with known potential outcomes and heterogeneous treatment effects.
- **Causal effect estimation:** Augmented Inverse Probability Weighting (AIPW).
- **Treatment-effect modelling:** T-Learner and Causal Forest implementations.
- **Overlap diagnostics:** Propensity-score estimation and identification of weak-overlap cases.
- **Decision optimization:** Budget-constrained allocation based on estimated incremental value.
- **Policy evaluation:** Comparison against random allocation, historical propensity and no-offer baselines.
- **Robustness analysis:** Evaluation across multiple random seeds and simulation scenarios.
- **Sensitivity analysis:** Assessment of budget and intervention-cost assumptions.
- **Visualization:** Analytical plots and evaluation summaries.

## Architecture

```text
Synthetic Data Generator
          |
          v
   Data Validation
          |
          v
   Causal Estimation
     /          \
    v            v
  AIPW       Treatment-Effect Models
             /             \
        T-Learner      Causal Forest
             \             /
              v           v
             Policy Engine
                   |
                   v
          Decision Evaluation
                   |
          +--------+--------+
          |                 |
          v                 v
     Robustness         Sensitivity
          |                 |
          +--------+--------+
                   |
                   v
             Reports
```

See [`docs/system_architecture.md`](docs/system_architecture.md) and [`docs/causal_dag.md`](docs/causal_dag.md) for further details.

## Technology Stack

- Python 3.11
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Pytest

## Project Structure

```text
PERSEVEX/
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── exports/
├── docs/
│   ├── causal_dag.md
│   ├── system_architecture.md
│   ├── methodology.md
│   └── data_dictionary.md
├── reports/
│   ├── PERSEVEX_FINAL_REPORT.md
│   ├── figures/
│   ├── robustness/
│   └── sensitivity/
├── src/
│   └── persevex/
│       ├── estimators/
│       ├── models/
│       ├── data_generator.py
│       ├── diagnostics.py
│       ├── policy_engine.py
│       ├── robustness.py
│       ├── sensitivity.py
│       └── visualizations.py
├── tests/
├── main.py
├── pyproject.toml
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd PERSEVEX
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Running the Project

Run the test suite:

```bash
python -m pytest -v
```

Run AIPW estimation:

```bash
python -m persevex.run_aipw
```

Run sensitivity analysis:

```bash
python -m persevex.sensitivity
```

Run robustness analysis:

```bash
python -m persevex.robustness
```

Run visualizations:

```bash
python -m persevex.visualizations
```

Run commands from the project root with the virtual environment activated.

## Evaluation Scenarios

PERSEVEX supports two synthetic scenarios:

| Scenario | Purpose |
|---|---|
| Standard | Evaluates the system under comparatively stronger treatment overlap. |
| Weak overlap | Evaluates performance when treatment assignment is more concentrated among particular subscriber profiles. |

The synthetic environment provides known potential outcomes, allowing estimated causal effects and policy decisions to be evaluated against simulation ground truth.

## Results

The project includes:

- Multi-seed policy comparisons.
- AIPW estimation and robustness outputs.
- Budget sensitivity analysis.
- Intervention-cost sensitivity analysis.
- Policy performance visualizations.
- A consolidated technical report.

See [`reports/PERSEVEX_FINAL_REPORT.md`](reports/PERSEVEX_FINAL_REPORT.md).

## Important Limitations

PERSEVEX is currently a research and simulation project.

Its results are generated using synthetic data and should not be interpreted as evidence of real-world business impact. The simulation has known causal mechanisms and does not reproduce every challenge of observational data.

Before real-world deployment, the system would require validation on appropriately governed real-world data, assessment of identification assumptions, and prospective randomized evaluation.

## Documentation

- [Causal DAG](docs/causal_dag.md)
- [System Architecture](docs/system_architecture.md)
- [Methodology](docs/methodology.md)
- [Data Dictionary](docs/data_dictionary.md)
- [Final Technical Report](reports/PERSEVEX_FINAL_REPORT.md)

## Project Status

**Version:** 1.0.0 — Release candidate

**Status:** Research prototype; synthetic evaluation completed.

---

*PERSEVEX — From prediction to intervention-aware decision intelligence.*