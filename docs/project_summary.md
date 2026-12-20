# Project summary

## What was built

A reproducible pipeline: a physics-informed data simulator, causal cleaning, 70 features with a dictionary, a 14-day
prediction target, Random Forest, XGBoost and LSTM models with two ablations each, event-level alert evaluation against
simple rules, a second unseen dataset, four notebooks and automated tests including leakage checks.

## Why these methods

| Choice | Reason |
|---|---|
| Simulator instead of a public or LLM-written table | Matches the required columns, gives gradual degradation and known fault dates, and can be explained and regenerated |
| Chronological split with purge | The model must predict the future; random splitting would leak neighbouring readings and overlapping label windows |
| Deviations from expected readings | Raw values mostly follow the weather |
| Random Forest and XGBoost | Required tree models; robust on tabular features; fast; explainable with importance and SHAP |
| Small LSTM | Tests whether the order of readings adds information, kept small because faults are few |
| Simple threshold rules | A model is only useful if it beats what an operator could do without it |
| Event-level alert evaluation | The goal is warnings about episodes, not rows correctly classified |
| Frozen thresholds and a second dataset | So results cannot be tuned after the fact |

## What the experiments showed

1. Validation numbers (about 0.82 average precision) greatly overstated test performance (0.53 to 0.64).
2. No model was consistently best: the ranking differed between validation, test and seed 100.
3. Simple rules were competitive. On test, the vibration rule warned more faults early than any model, with more false
   alerts, and two rules had higher average precision than both tree models. On seed 100 the rules matched all three
   models on average precision.
4. Removing the features that exploit a simulator identity did not change the conclusion.
5. A tighter false alert budget on validation did not guarantee it on new data.
6. The model scores are not probabilities.

## Which model, and why

**None for deployment.** XGBoost was the validation choice and is recorded as such. For further study the LSTM is the
candidate: highest average precision of the three models on test and seed 100, and the fewest false alerts among
models on test. Against it:
it led on early warnings on test only by 1 fault to 0, not on seed 100, it is the hardest to explain, and the preference
uses test results.

## Limitations

Synthetic data from one simulator; 8 training, 3 validation, 3 test and 3 seed-100 faults; harmless dips never coincide
with degradation; test readings partly inspected during cleaning; no probability calibration; one chiller; CPU only.

## Needed to validate on real equipment

1. History from real chillers covering several seasons, with many fault episodes.
2. Maintenance logs that give the true onset, type and repair of each fault.
3. Sensor checks: calibration, placement, and what `Chiller_Load_%` measures.
4. Walk-forward evaluation, then a shadow-mode trial with technicians judging each alert.
5. Costs of a missed fault and of a false alert, to set thresholds.
6. Monitoring for drift, set-point changes and post-repair baselines, with a retraining rule.
