# Predicting chiller faults 14 days ahead: report

## Question and approach

At each 15-minute reading, using only information available then: will a **new** fault begin within 14 days? The aim is a warning at least 7 days ahead for as many fault episodes as possible, with few false alerts.

**Data (synthetic).** I used a physics-informed simulator in Python rather than a public or LLM-written table: weather and occupancy drive cooling demand, load, efficiency, power, temperatures and vibration, and a hidden degradation variable acts on them before each fault. 18 months, 52,416 readings, 14 fault episodes (mechanical, heat transfer, cooling), about 3.7% fault rows, with harmless dips, set-point changes, sensor spikes, frozen values, gaps and duplicates. The eight sample rows were used for calibration only: their two-hour drift contradicts gradual degradation. Seed 42; specification, generation prompt, configuration and raw CSV are in the repository.

**Cleaning and features.** Duplicates removed, impossible values and long frozen runs removed, suspicious values flagged rather than deleted, short holes filled forward only. 70 causal features: sensors, physical ratios (cooling temperature difference, delivered cooling, output and power per unit of load), deviations from expected readings fitted on healthy training data, lags, rolling statistics, changes, trends and time-of-day. The label comes from the observed `Fault` column; rows whose outcome is unknown are excluded, never treated as healthy.

**Split.** Chronological: training to 24 Nov 2026 (8 faults), validation to 13 Mar 2027 (3), test to 30 Jun 2027 (3). The last 14 days of each part are not scored, so no label window crosses a boundary.

**Models.** Random Forest, XGBoost and a small LSTM (one layer, 192 steps = 48 h, training-only scaling), each with a small search scored by validation average precision. Baselines: single thresholds on vibration, COP, supply temperature and output per load, "always alert", and alerts on a fixed schedule.

**Alert rule and threshold.** An alert opens after *k* consecutive scores above a threshold, closes after 24 h below, and expires after 14 days. Threshold and *k* were chosen on validation to give the most early warnings within **0.5 false alerts per month** (about one every two months, a workload an operations team could plausibly investigate; 1 per month is also reported). Models, thresholds and rules were then frozen and test was scored once.

## Results

Test period, budget 0.5 per month, 3 faults (one of each type). Precision, recall and F1 are per timestamp.

| Approach | PR-AUC, as average precision (no skill 0.46) | Precision | Recall | F1 | Warned / 7 days early | Mean lead (days) | False alerts per month |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.56 | 0.57 | 0.31 | 0.40 | 3 / 0 | 3.6 | 0.84 |
| XGBoost | 0.53 | 0.53 | 0.20 | 0.28 | 3 / 0 | 4.4 | 1.12 |
| LSTM | 0.64 | 0.56 | 0.48 | 0.52 | 3 / 1 | 5.9 | 0.56 |
| Vibration threshold | 0.54 | 0.51 | 0.38 | 0.43 | 3 / 2 | 6.4 | 1.12 |
| Output-per-load threshold | 0.61 | 0.76 | 0.33 | 0.46 | 2 / 1 | 8.3 | 0.28 |
| Fixed schedule (expected) | | | | | 1.5 / 0.8 | | 0.49 |

- **The results are weak.** Average precision was about 0.82 on validation and 0.53 to 0.64 on test. All three models exceeded the false alert budget on test.
- **The model chosen on validation (XGBoost) did not hold up**, and no model beat the vibration threshold on early warnings.
- **Simple rules were as good at ranking risk:** the output-per-load and supply temperature thresholds (PR-AUC 0.61) beat both tree models; only the LSTM was higher.
- **At a budget of 1 per month** XGBoost warned all 3 early, but its alert was open 93% of the time, which is not a usable warning.
- **Why validation and test differ (likely, not proven):** validation is the hot season; efficiency and vibration separate the classes on validation but hardly on test; validation also chose the settings; and 3 faults make every number unstable.
- **Ablation:** removing the capacity ratios, or everything derived from load, did not consistently change the picture.
- **Scores are not calibrated probabilities** (Brier 0.26 to 0.35 against 0.25 for a constant guess). The "failure probability (%)" column is a risk score.

**Unseen data, seed 100** (90 new days, configuration frozen before modelling, no refitting): 7-day-early warnings were Random Forest 2, XGBoost 1, LSTM 1 of 3, with 0.68, 0.34 and 0.68 false alerts per month. PR-AUC was 0.73 to 0.75 for the models and 0.73 to 0.76 for single-signal rules, against a no-skill 0.65. The ranking changed again, so **there is no defensible best model**. If one is carried forward for study, I would take the LSTM (highest PR-AUC of the three models in both evaluations, though not above every rule on seed 100), accepting that it is the hardest to explain and did not lead on early warnings on seed 100.

![Lead time per test fault](../outputs/figures/20_test_lead_times.png)

## Recommendations

1. **Do not deploy these models.** Use them as a baseline and a working evaluation method.
2. Get real history with maintenance logs that record when each fault actually started and what it was. Dozens of episodes across several chillers and seasons are needed before models can be ranked.
3. Run simple monitoring (vibration and efficiency against expected values) in shadow mode meanwhile, and record which alerts technicians find useful.
4. Set the alert threshold from real costs: a missed fault against a site visit.
5. With more data: walk-forward backtesting, probability calibration, and separate detectors per fault type.

## Limits

- All data is synthetic, and the same people and tools wrote the simulator and the models. The results show that the method works end to end, **not** how it would perform on a chiller.
- 3 test faults: one fault is 33 percentage points.
- In the simulator, output per load reveals available capacity exactly; real sensors would not.
- Some validation and test readings were inspected while the cleaning rules were refined, so test is not completely untouched. Seed 100 is, but it comes from the same simulator.
- Harmless dips never coincide with degradation, which real life does not guarantee.
