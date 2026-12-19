# PERSEVEX — Robustness Report

Repeated-seed evaluation across synthetic scenarios.

## AIPW summary
    scenario  mean_ate  mean_bias  std_bias  ci_coverage
    standard  0.119221   0.002749  0.007121          1.0
weak_overlap  0.125609   0.009137  0.009260          1.0

## Heterogeneous treatment effect models
    scenario         model  mean_ate_bias  std_ate_bias  mean_ite_mae  mean_ite_rmse  mean_ite_correlation
    standard Causal forest       0.003518      0.008226      0.042711       0.056564              0.884890
    standard     T-learner      -0.006091      0.006845      0.057400       0.073139              0.835873
weak_overlap Causal forest       0.010524      0.011705      0.054969       0.069724              0.836772
weak_overlap     T-learner      -0.028645      0.010311      0.063776       0.080677              0.844878

## Policy evaluation
    scenario                policy  mean_incremental_renewals  std_incremental_renewals  mean_net_value  mean_selection_rate  mean_review_rate
    standard     Causal allocation                  96.413590                  3.161961    56413.589564                  0.2            0.0000
    standard Historical propensity                  51.064397                  2.069798    11064.396517                  0.2            0.0000
    standard             No offers                   0.000000                  0.000000        0.000000                  0.0            0.0000
    standard     Random allocation                  47.113649                  2.654864     7113.649364                  0.2            0.0000
weak_overlap     Causal allocation                  98.070365                  1.931161    58070.364569                  0.2            0.1306
weak_overlap Historical propensity                  46.327579                  1.396790     6327.579103                  0.2            0.1306
weak_overlap             No offers                   0.000000                  0.000000        0.000000                  0.0            0.1306
weak_overlap     Random allocation                  44.554570                  2.844155     4554.570314                  0.2            0.1306

## Interpretation

- Results are averaged across the evaluated random seeds.
- Confidence interval coverage is empirical coverage across these runs.
- Policy values use simulator ground truth and are expected values,
  not observed real-world revenue.
- Results do not establish universal superiority of either model.
