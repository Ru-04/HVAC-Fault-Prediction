### What the seed-100 check shows

**Average precision looks much higher, but so does the no-skill line** (0.65 here, 0.46 on test), because faults fill
more of a 90-day set. Measured as the share of the gap between no-skill and perfect, the models are about as weak:

| Model | Test | Seed 100 |
|---|---|---|
| Random Forest | 0.18 | 0.23 |
| XGBoost | 0.12 | 0.21 |
| LSTM | 0.32 | 0.29 |

**The ranking changed again.** At budget 0.5, Random Forest warned 2 of 3 faults at least 7 days early, XGBoost 1 and
the LSTM 1. On test the order was LSTM 1, the trees 0. The supply temperature rule also got 2, the vibration rule 1
(2 on test), and a schedule that ignores the sensors expects 0.75.

**The single-signal rules rank risk as well as the models here:** their average precision is 0.73 to 0.76, the models'
0.73 to 0.75.

**The LSTM preference recorded before this check did not clearly hold.** It still has the highest average precision of
the three main models, by about 0.02, but it warned fewer faults early than Random Forest and raised more false alerts
than XGBoost. There is no defensible winner among the three.

**False alert budget:** Random Forest and the LSTM exceed 0.5 per month (0.68), XGBoost does not (0.34). One alert is
0.34 per month over 90 days, so this budget separates "one false alert" from "two".

**A lower threshold can shorten the measured lead.** At budget 1, an alert that opens more than 14 days before an onset
counts as false and expires; the next notification then arrives close to the fault.

**Scores remain uncalibrated:** Brier 0.25, 0.24 and 0.42 against 0.23 for a constant guess.

**An ablation variant did best here** (LSTM without load-derived inputs: 3 of 3 early, average precision 0.86). It was
the weakest LSTM on validation and unremarkable on test, so picking it now would be choosing from the evaluation data.
It is a sign of how unstable the comparison is.

**Likely reasons for the differences from test:** different fault dates, speeds and severities, different disturbances,
a shorter period with more of it labelled positive, and 3 faults. They cannot be separated with one extra set. This
check uses the same simulator, so it says nothing about real chillers or about unfamiliar kinds of fault.

Nothing was changed after these results: no model, feature, threshold, rule or dataset.
