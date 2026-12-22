# Phase 2 final report: can chiller faults be predicted earlier than a simple rule does it?

**Status:** development work complete; the two sealed test sets have **not** been evaluated. Phase 2 is separate from the original submission package. All data are synthetic.

## 1. Answer so far

**No model has a demonstrated meaningful advantage.** On development data none warns at least 7 days early for half of the faults within 0.5 false alerts per chiller per month, which is one of the six conditions fixed in advance. The best sensor-only model (Random Forest, load variant A) reaches 42 %. Because every condition must hold on development **and** on the sealed test, no sealed result can change this answer; the sealed evaluation can only confirm or weaken the other findings.

What does hold on development data:

* The models rank risk clearly better than simple sensor rules (average precision 0.67 against 0.48 for the best rule, Random Forest, variant A) and warn early for more faults (42 % against 15 %; the best sensor rule on early warnings, not on average precision, reaches 24 %).
* On the regularly spaced simulated faults, a rule that only counts the days since the last fault beats every sensor model (0.78). This is produced by the schedule: with irregular spacing that rule falls to chance (0.23 where 0.20 of rows are positive) and the sensor models do not.

## 2. How it was tested

24 development chillers in 4 folds, each scored on 6 chillers it never saw and on a later period (`validation_report.md`). Frozen models were then scored on separate fleets: pilot (6), stress (4), memoryless (6), irregular development (8) and three replicate fleets (8 each). The acceptance conditions were written before the data were generated (`plan.md` section 9). Results per condition: `acceptance_criteria.md`; all tables: `model_comparison.md`.

## 3. Development results (14-day horizon, variant A)

| Approach | Average precision (mean of 4 folds) | Faults warned 7+ days early | False alerts per chiller-month |
|---|---|---|---|
| Random Forest + days since last fault (diagnostic) | 0.83 | 45 % | 0.51 |
| Days since last fault (rule, diagnostic) | 0.78 | 33 % | 0.38 |
| Random Forest | 0.67 | 42 % | 0.47 |
| XGBoost | 0.65 | 29 % | 0.46 |
| Logistic regression | 0.61 | 34 % | 0.48 |
| LSTM | 0.59 | 24 % | 0.45 |
| Vibration level (best sensor rule by average precision) | 0.48 | 15 % | 0.50 |

No-skill average precision is about 0.30. Thresholds are chosen on three folds and applied to the fourth, so the realised false-alert rate can differ from 0.5. Variant B (load as a share of rated capacity) gives the same picture: Random Forest 0.67 and 30 %, logistic regression 0.61 and 39 %.

## 4. Frozen models on separate fleets (14 days, variant A; average precision / early share / false alerts)

| Approach | Pilot | Stress | Memoryless | Irregular |
|---|---|---|---|---|
| Random Forest | 0.70 / 38 % / 0.34 | 0.58 / 15 % / 0.19 | 0.72 / 38 % / 0.37 | 0.64 / 28 % / 0.32 |
| XGBoost | 0.67 / 31 % / 0.30 | 0.59 / 2 % / 0.00 | 0.69 / 39 % / 0.39 | 0.61 / 30 % / 0.28 |
| RF + days since last fault | 0.83 / 59 % / 0.37 | 0.83 / 39 % / 0.37 | 0.48 / 48 % / 0.61 | 0.24 / 37 % / 1.11 |
| Days since last fault | 0.75 / 33 % / 0.25 | 0.78 / 46 % / 0.29 | 0.46 / 20 % / 0.54 | 0.23 / 28 % / 0.93 |
| Vibration rule | 0.53 / 31 % / 0.37 | 0.41 / 29 % / 0.50 | 0.48 / 18 % / 0.36 | 0.38 / 16 % / 0.33 |
| Original Random Forest (Phase 1) | 0.53 / 49 % / 0.81 | 0.44 / 27 % / 0.52 | 0.47 / 49 % / 1.40 | 0.39 / 35 % / 1.23 |

* **Changed operating conditions break the alert thresholds** more than the ranking. On the stress fleet XGBoost raises almost no alert (6 alerts, 1 early warning in 41 faults) although its ranking is still well above chance. A threshold set in one environment should not be carried to another.
* The original Phase-1 models were trained on one chiller; they exceed the false-alert limit on new chillers, so their higher early share is not comparable.

## 5. Why half of the faults are not warned early

Diagnostic on development chillers; simulator truth is used only to group results, never as a model input.

| Question | Finding |
|---|---|
| Is degradation present 7 days before onset? | Yes for 96 % of faults, but typically only about half developed (median level 0.36 against a final severity of 0.76) |
| Is it visible in the sensors by then? | Weakly. The largest load- and weather-adjusted residual is above the chiller's healthy 95th percentile for 16 % of faults (5 % would be chance). The Random Forest score is above its healthy 95th percentile for 37 % |
| Are low-severity faults harder? | No clear difference (Random Forest: low 53 %, middle 33 %, high 41 %) |
| Are some fault types harder? | Yes. Heat-transfer faults: Random Forest 24 % early, against 65 % for cooling and 37 % for mechanical |
| Is the alert threshold too strict? | It is the binding limit. At 2 false alerts per chiller-month Random Forest warns early for 60 % |
| Do useful scores fail to last long enough? | Rarely. Of the faults Random Forest did not warn early, only 30 % had any score above threshold in the window 14 to 7 days before |
| Does the 14-day label penalise early degradation? | Somewhat. 29 % of Random Forest's false alerts occur while a fault is already developing more than 14 days ahead; leaving those rows out raises lift from 0.36 to 0.40 |
| Do chillers differ in baseline? | The healthy score median ranges from 0.11 to 0.23 and follows efficiency and climate. Chiller-relative features were tested and did not help |

The target was not reached by making the data easier, and nothing here suggests tuning would close the gap: it needs an earlier physical signal (better or additional sensors) or a tolerance for more false alerts.

## 6. What did not help

Larger feature sets (109 against 53), more hyper-parameter search, class weighting (Random Forest +0.005, XGBoost none), ensembles of models, a model-plus-sensor-rule ensemble, more training chillers for XGBoost and LSTM, and the alternative cleaning methods. Details and numbers: `model_comparison.md`, `preprocessing_report.md`.

**Seeds.** Refitting with other random seeds moves development lift by up to 0.004 for Random Forest, 0.036 for XGBoost and 0.029 for the LSTM. Differences of a few hundredths between XGBoost, LSTM and logistic regression are therefore not meaningful.

**Separate fleets.** Over three independent 8-chiller replicate fleets (frozen models, variant A, lift): Random Forest 0.37 (0.36 to 0.38), XGBoost 0.36 (0.34 to 0.38), logistic regression 0.30 (0.27 to 0.33), LSTM 0.26 (0.23 to 0.28), vibration rule 0.17 (0.16 to 0.19), days since last fault 0.48 (0.45 to 0.51). The gap between sensor models and sensor rules is several times the fleet-to-fleet variation; the gap between Random Forest and XGBoost is within it. Random Forest warned 26 to 31 % of faults early on these fleets, below its 42 % on development, so a single 8-chiller sealed result can differ by several points by chance.

## 7. The days-since-last-fault rule in a real plant

It uses only past information (tested), but it needs: a complete log of every fault for that chiller, with the time it became active and the time it cleared; the same definition of "fault" throughout; records entered promptly; and history from before deployment. It is sensitive to late records: average precision 0.77 when known the same day, 0.66 after 3 days, 0.47 after 7, 0.32 after 14. A newly installed chiller has no history. Most important, its strength here comes from simulated faults arriving every 30–70 days; there is no reason to expect that of real equipment. It is reported as a diagnostic, not as an operating method, and the same applies to the hybrid that includes it.

## 8. Limitations

1. Synthetic data from one simulator. Results describe methods on this simulator, not on real chillers.
2. All chillers come from one parameter distribution and do not drift; unseen-chiller and later-time results are therefore nearly identical.
3. Settings were chosen on the same folds that are reported for row-level scores; those are slightly optimistic.
4. Intervals rest on 24 development chillers; the separate fleets have 4 to 8 each.
5. Sealed-set isolation is enforced by code, hashes and logs on one machine under one account, not by physical custody.
6. The choice of a 14-day horizon is a human decision whose justification is not yet written.

## 9. Sealed tests

Not run. They await the project owner's approval after the readiness report.
