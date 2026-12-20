# Walkthrough notes (20 to 30 minutes)

For your own preparation. Do not submit unless you want to.

## Plan

| Minutes | Topic | Show |
|---|---|---|
| 3 | The question, the label, why it is hard | `report.md`, figure `04_fault_timeline` |
| 5 | Data and cleaning | `data_generation_spec.md`, `preprocessing.py`, figure `13` |
| 5 | Features, split, leakage controls | `features.py`, `dataset.py`, `tests/test_features.py` |
| 4 | Models and thresholds | `train_models.py`, `select_thresholds.py`, `models/frozen.json` |
| 6 | Results, including the failures | `model_comparison.md`, figures `16`, `19`, `20` |
| 4 | Live change and questions | `what_if.py` |

**Say early:** "The models do not work well enough to deploy. Here is how I know, and what I would need."

## Ideas to be able to explain

**Label.** `y(t) = 1` if an onset lies in `(t, t + 14 d]`. Onset is the first `Fault = 1` row of an episode. Rows during
a fault are excluded: predicting a fault that is already happening is not the task.

**Why the positive share (46 to 49%) is far above the fault share (3.7%).** Every row in the 14 days before an onset is
positive: 3 faults times 14 days is 42 days out of about 90 scored days.

**Leakage controls.** Chronological split; 14-day purge; only backward-looking windows; scalers and baselines fitted on
training; thresholds on validation; unknown outcomes excluded; `Fault` and simulator metadata never features. The test
that matters: changing future readings changes no earlier feature.

**Precision, recall, F1.** `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2PR/(P+R)`.

**Average precision.** Area under the precision-recall curve, `sum (R_n - R_{n-1}) P_n`. A random score gets the positive
share, so 0.55 with 46% positives is barely better than chance. Accuracy is not used: it hides what matters.

**Brier score.** `mean((score - outcome)^2)`. Ours is worse than always predicting the positive share, so the scores are
rankings, not probabilities.

**Random Forest against XGBoost.** The forest averages many deep trees grown independently on resamples, which reduces
variance. Boosting adds shallow trees one after another, each correcting the errors so far (gradient of log loss),
controlled by learning rate, depth, minimum child weight, L2 penalty and early stopping.

**LSTM.** Reads the last 192 readings in order, with gates deciding what to keep. The trees see only what the hand-made
features summarise. With 8 training faults, the LSTM memorised within a few epochs (figure `25`).

**Class weighting.** Tried for all three; classes are not very imbalanced here, so differences were small.

**SHAP and importance.** How the model used its inputs on this data. Correlated features share credit. Not cause.

## Questions to expect

**Why is test so much worse than validation?** Validation was used to stop training, pick settings and pick thresholds,
so it is optimistic. It is also the hot season, and efficiency and vibration hardly separate the classes on test. With 3
faults each, I cannot separate these reasons.

**Which model would you choose?** None for deployment. XGBoost was my validation choice and it did not hold. The LSTM had
the best average precision of the three models on test and on seed 100 (rules matched it on seed 100), but it did not lead on early warnings on seed 100, and preferring it
uses test results.

**Why not tune more until test improves?** Then test is no longer a test. Seed 100 would also lose its meaning.

**Why does a simple vibration rule compete with ML?** Few fault examples, strong single signals in this simulator, and
models that fitted validation conditions.

**How would you do it on a real chiller?** Maintenance records for true onsets; at least a year and many episodes;
expected-value models per operating condition; walk-forward evaluation; shadow mode with technician feedback; costs to
set the threshold; monitoring for drift and repairs that reset the baseline.

**What did the AI do?** Answer honestly, from `ai_usage_note.md`.

**What is weakest?** Synthetic data written by the same hands as the models; 3 test faults; uncalibrated scores; test
readings partly seen while cleaning rules were set.

## Changing a parameter live

`what_if.py` writes nothing, so it is safe. Do not edit files in `src/` that are listed in `models/frozen.json`:
`evaluate.py` will then refuse to run (which is also a fair thing to demonstrate).

| Command | Takes | What you should see on validation (XGBoost) |
|---|---|---|
| `python src/what_if.py` | seconds | Threshold 0.771, k 4: 2 of 3 early, 0.28 false alerts per month |
| `... --threshold 0.5 --k 48` | seconds | Recall up (0.34 to 0.70), precision down (0.95 to 0.75), false alerts 0.84 |
| `... --budget 2` | under a minute | Threshold drops to 0.26: 3 of 3 early, alert open 64% of the time |
| `... --horizon 7` | under a minute | Average precision 0.73 against no-skill 0.24; 0 early, because a warning within 7 days cannot lead by more than 7 |
| `... --horizon 21` | under a minute | Average precision 0.89, but no-skill is 0.72, so the lift is not better |

What to say about each: a lower threshold buys recall with false alerts; the horizon changes the question itself, so the
model must be retrained and numbers are not comparable across horizons without the no-skill line.

To change model settings: edit `GRIDS` in `train_models.py`, on a copy of the repository.
