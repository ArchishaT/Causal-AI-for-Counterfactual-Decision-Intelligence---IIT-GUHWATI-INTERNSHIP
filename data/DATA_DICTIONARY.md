
# PERSEVEX - Data Dictionary

## Observed Dataset

| Feature | Type | Description |
|---|---|---|
| subscriber_id | String | Unique subscriber identifier |
| tenure_months | Integer | Subscription duration |
| plan_tier | Categorical | Basic, Standard, Premium |
| usage_days_30d | Integer | Active product usage days |
| support_tickets_90d | Integer | Recent support interactions |
| late_payments_6m | Integer | Late payment count |
| payment_method | Categorical | Payment method |
| treatment | Binary | Retention offer received |
| renewed_30d | Binary | Renewal within 30 days |

## Evaluation-Only Ground Truth

| Feature | Type | Description |
|---|---|---|
| subscriber_id | String | Unique subscriber identifier |
| mu_0 | Float | Renewal probability without treatment |
| mu_1 | Float | Renewal probability with treatment |
| true_ite | Float | True individual conditional treatment effect |
| propensity_score | Float | Historical treatment assignment probability |

## Important Definitions

Treatment:
Sending a retention offer, regardless of whether
the subscriber opens or redeems it.

Outcome:
Renewal within 30 days of the decision date.

Ground truth:
Generated potential outcome probabilities are reserved
for simulation evaluation and must never be used as
predictors during model training.

Random seed:
42.

Scenarios:
- standard
- weak_overlap
