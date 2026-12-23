# Network Telemetry Anomaly Detection

Finds network incidents in hourly cell telemetry with a Random Forest, and shows the results in a Streamlit dashboard.

This is a personal project. **All data is simulated** by the code in this repo. It contains no employer data, and the results describe the simulation only.

![Precision-recall curve and top features](reports/evaluation.png)

## Results

Scored on the last weeks of the simulated period, which the model never saw:

| | Random Forest | Z-score baseline |
|---|---|---|
| PR-AUC | **0.74** | 0.07 |
| Precision | 78% | 9% |
| Recall (hours) | 65% | 20% |
| Incidents detected | 72 of 74 | 70 of 74 |
| Median detection delay | 3.5 h | 3.0 h |
| False-alarm hours per day (60 cells) | **10** | 116 |

The simple rule finds almost as many incidents, slightly sooner. It also raises about 12 times more false alarms, which is what makes it unusable for an operations team. The model's value here is precision.

## How it works

1. **Simulate** (`telemetry/generate.py`): 60 cells over 120 days. Incidents ramp up gradually. Traffic surges and maintenance disturb the same KPIs without being incidents.
2. **Validate** (`telemetry/validate.py`): schema, key, range, duplicate and missing-value checks. Bad rows go to a reject table with a reason. The 1,425 injected defects are all caught, and accepted plus rejected rows equal the rows received.
3. **Build features** (`telemetry/features.py`): 24-hour z-scores, change from the same hour yesterday, and 3-hour averages. All use past data only.
4. **Check for leakage**: label-derived columns are refused, and so is any single feature that nearly solves the task alone.
5. **Train and evaluate** (`telemetry/train.py`): split by time with a 48-hour gap. The alert threshold is chosen on validation data, never on test data.

Splitting rows at random gives a PR-AUC of 0.76. That number is flattering: hours from the same incident land on both sides of the split, and the model trains on data from after the period it is tested on. The time-based 0.74 is the one to trust.

![Dashboard](reports/dashboard.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # uses the scored results in reports/
python -m telemetry.train     # rebuilds everything, about 2 minutes
pytest                        # 11 tests
```

## Limits

- Simulated incidents are cleaner than real ones, so real performance would be lower.
- Every incident here is labelled. Real labels come from tickets, which arrive late and are incomplete.
- The threshold maximises F1. A real team would set it from the cost of a missed incident against the cost of a false call-out.
