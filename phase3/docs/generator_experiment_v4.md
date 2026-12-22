# Experimental generator "precursor_v4": does a more observable precursor help?

Status: **experiment finished, not adopted.** The submission keeps the original datasets (A and B) and the frozen Random Forest + 39 degradation features + 7-day alert expiry. Everything here is a separate, clearly named simulator variant; no original data, label, output or model was changed.

## 1. What the actual generator does (source evidence)

| Question | Answer | Source |
|---|---|---|
| 1. How is degradation initiated? | Each fault is a scheduled event. Its onset is drawn at random, then degradation starts `degradation_days` before it. | `src/generate_fleet.py` `make_events`; `src/generate_data.py` `simulate_fault_episodes` (`start = onset - event["degradation_days"] * STEPS_PER_DAY`) |
| 2. Gradual, sudden, type-dependent? | Gradual power law `d = severity · (k/L)^shape`, shape drawn 0.6–2.5, with 0–2 temporary partial dips and a 4 % AR(1) wobble; then a step to `severity · (1.0–1.15)` at the fault. Shape and timing are **the same for all three fault types**; the type only picks effect coefficients. | `degradation_profile`, `draw_params` (`"shape": [0.6, 2.5]`) |
| 3. Time from degradation onset to fault | One uniform draw per event, 5–35 days, independent of type (`fleet_ranges.json`: "deliberately straddles the 14-day label window"). Shortened when the previous lifecycle leaves no room. Realised: median 20 d; 28 % shorter than 14 d, 4 % shorter than 7 d. | `make_events`; `outputs_v4/data_compare_leads.csv` |
| 4. Channels per type | Six hidden effects (vibration level, vibration variability, efficiency loss, capacity loss, supply temperature, indoor temperature) feed the physics. Mechanical: vibration 0.8–1.5, variability ×(1–2), efficiency 6–12 %. Heat transfer: efficiency 10–20 %, capacity 8–15 %, supply +0.3–0.8 °C. Cooling: capacity 15–25 %, supply +1–2.5 °C, indoor +0.5–1.5 °C. No pressure, flow or current channel exists. | `config/generation_config.json` `fault_effects`; `normal_operation` |
| 5. Shared state or independent? | **Shared**: one hidden scalar `d(t)` per event, `effects[key] += coefficient[key] · d`. Sensor noise is added afterwards, independently per sensor. | `simulate_fault_episodes`, `measure` |
| 6. Measurable precursor 14–30 days out? | Partly. Hidden degradation is at least 5 % of its final size at 30 d in 6 % of events, at 21 d in 35 %, at 14 d in 62 %, at 7 d in 87 %. Observable shifts beyond healthy noise (3-day means, load/weather adjusted): 14 d before the fault mechanical 20 %, heat transfer 16 %, cooling 25 % of events (healthy false rate 9–15 %). | `outputs_v4/data_compare_visibility.csv`; `outputs/precursors/at_lead_rates_A.csv` |
| 7. Features missing patterns, or patterns absent? | Mostly absent: a hidden-health oracle reached only 41–56 % early warning, and the degradation features already capture the signals that exist (earlier diagnosis, `early_warning_diagnosis.md`). | Phase 3 diagnosis |

Conclusion: the generator is one source of the limit. Degradation is **late and convex for a large share of events, and identical in timing for every fault type**, so for about 38 % of events there is nothing to see 14 days out. A change is physically defensible for slow mechanisms (bearing wear, fouling). It is not defensible for everything: real failures also come with little warning.

## 2. What was changed (only new files)

`phase3/src/v4/gen_precursor_v4.py` builds on `src/generate_fleet.py` and `src/generate_data.py` without editing them. It wraps `make_events` and swaps in a copy of `simulate_fault_episodes` in which one line reads the growth shape per event. Differences from the original:

| | Original | precursor_v4 |
|---|---|---|
| Degradation lead | one uniform 5–35 d for every type | mechanical 18–40 d, heat transfer 22–45 d, cooling 10–32 d |
| Abrupt faults | none by design (4 % short by chance) | 15 % of events, any type, lead 3–8 d, shape 1.5–2.5 |
| Growth exponent | 0.6–2.5 | mechanical 0.8–1.8, heat transfer 0.6–1.4, cooling 0.8–2.0, abrupt 1.5–2.5 |
| Unchanged | sensors, noise, bias, missingness, load variants A/B, severities (0.4–1.0), recovery, schedules, false-precursor disturbances, equipment draws, feature code, labels, 14-day horizon | same code |

Fixed before any model saw the data and run once; not tuned. Not added: time-to-fault feature, label or timestamp in any sensor, new sensors (raw files have exactly the original columns, verified for all 88 files), post-fault information, noise reduction. A pressure/flow/current experiment was **not** done: it would need new physics and a separate availability decision, and does not fit the time box.

## 3. Datasets generated

`data/fleet_v4_precursor/` (new folder; `data/fleet_v3` untouched), 18 months, variants A and B, new master seeds 9101/9102/9103 (no chiller seed equals any original seed), chiller IDs V4D/V4R/V4I:

| Set | Role | Chillers | Fault events | Schedule |
|---|---|---|---|---|
| development | training, 4-fold chiller-group validation (the "validation set") | 24 | 247 | uniform 30–70 d |
| holdout_regular | final evaluation, scored once | 12 | 122 | uniform |
| holdout_irregular | final evaluation, scored once | 8 | 62 | irregular |

Original development for comparison: 24 chillers, 245 events. Healthy sensor distributions match the original (indoor 23.68 vs 23.70 °C, supply 14.45 vs 14.46 °C, missing 0.30 % vs 0.30 %; `data_compare_healthy_sensors.csv`).

## 4. Precursor statistics, original vs v4 (development chillers)

| Measure | Original | v4 |
|---|---|---|
| Median degradation lead | 20 d | 25 d |
| Events with lead < 7 d / < 14 d | 4 % / 28 % | 13 % / 21 % |
| Hidden degradation ≥ 5 % of final size at 30 / 21 / 14 / 7 d | 6 / 35 / 62 / 87 % | 18 / 56 / 76 / 84 % |
| …at 14 d, mechanical / heat transfer / cooling | 54 / 65 / 70 % | 83 / 84 / 62 % |
| Observable signature at 14 d (A), mechanical / heat transfer / cooling | 20 / 16 / 25 % | 42 / 30 / 14 % |
| Observable signature at 7 d (A), same order | 55 / 30 / 66 % | 75 / 52 / 61 % |
| Healthy false-signature rate | 9–15 % | 9–16 % |

Mechanical and heat-transfer precursors are clearly more visible at 14 days; cooling got **less** visible (its lead was shortened, median 22 → 19 d) and abrupt faults are more frequent (13 % vs 4 % under 7 d). Files: `phase3/outputs_v4/data_compare_*.csv`, `precursors/`.

## 5. Model results with identical definitions

Same frozen Random Forest (200 trees, depth 10, leaf 200, seed 42), same features, folds, nested alert protocol (budget 0.5 false alerts per chiller-month), same code for both data versions. "Control" = original 53-feature forest; "final" = + 39 degradation features. Early warning means an alert at least 7 days before the fault; with the 14-day label horizon an alert cannot be 14 days early by definition (leads are below 14 d), so the 14-day column is reported as "alert raised 14 or more days before the fault, counted as a false alert under the benchmark definition".

**Development out-of-fold (24 chillers, final model, 7-day alert expiry), A / B**

| | Original data | v4 data | v4 − original (95 % chiller-bootstrap) |
|---|---|---|---|
| Average precision | .694 / .689 | .721 / .717 | different data, not paired |
| Detected | .958 / .882 | .833 / .783 | −.125 [−.19, −.05] / −.099 [−.19, −.01] |
| Warned ≥ 7 d early | .529 / .471 | .517 / .500 | −.013 [−.15, .13] / +.029 [−.11, .17] |
| Warned ≥ 10 d early | .261 / .210 | .250 / .275 | |
| Alert precision | .651 / .641 | .622 / .620 | |
| False alerts / chiller-month | .528 / .490 | .532 / .516 | |
| Control forest AP | .667 / .665 | .629 / .625 | |

(Single-seed re-evaluation with one script for both data versions; it reproduces the benchmark's 14-day numbers, e.g. final A .471 early, .496 false alerts. The 7-day-rule figures in the main report are 5-seed means: .529 / .496.) With the 14-day expiry rule on v4: warned ≥ 7 d .333 / .383 (original .471 / .387), detected .783 / .792.

**By fault type (development OOF, final model, 7-day rule, early ≥ 7 d), A / B**

| Type | Original | v4 |
|---|---|---|
| Mechanical | .41 / .39 | .50 / .50 |
| Heat transfer | .34 / .24 | .48 / .45 |
| Cooling | .82 / .78 | .57 / .55 |

Detection by lead class (v4, A): gradual leads ≥ 14 d .92, 8–14 d .71, abrupt < 8 d .44; none of the abrupt faults is warned a week ahead. Among gradual events the early-warning share is *lower* in v4 (.63 vs .70 A; .61 vs .62 B), because slowly degrading rows more than 14 days before a fault are labelled healthy and look like false alerts, which pushes the threshold up under a fixed false-alert budget.

**Final untouched evaluation, v4 holdout (20 chillers, 181 faults; model fitted on the 24 v4 development chillers, alert rule from development OOF, applied unchanged), A / B**

| | Control, 7-day | Final, 7-day | Final, 14-day |
|---|---|---|---|
| AP | .676 / .673 | .720 / .710 | same |
| Detected | .82 / .80 | .91 / .90 | .89 / .86 |
| Warned ≥ 7 d | .58 / .54 | **.66 / .65** [.62, .70] / – | .43 / .43 |
| Alert precision | .56 / .61 | .59 / .61 | .52 / .55 |
| False alerts / chiller-month | .63 / .51 | **.63 / .58** | .52 / .46 |
| Regular schedule: early, FA | | .67, .59 / .63, .50 | |
| **Irregular schedule: early, FA** | | **.64, .70 / .67, .70** | .49, .60 / .53, .52 |

By type on the holdout (final, 7-day, A): mechanical .73, heat transfer .62, cooling .61.

## 6. Is the improvement credible?

* **Budget-controlled comparison (development OOF): no.** Early warning is unchanged (−.013 and +.029, intervals cover ±.15) and detection is significantly worse (about −.10 to −.13). AP is higher for the final forest (+.03) but is a different dataset and the control forest is lower (.63 vs .67), so it is not an improvement of the model.
* **Holdout: higher early warning (.66 / .65), but not comparable at equal cost.** Its false alerts are .63 / .58 against the 0.5 budget (irregular schedule .70), because the alert setting chosen on development out-of-fold scores transfers poorly to a forest fitted on all chillers. With the 14-day rule (.52 / .46 false alerts) early warning is .43 / .43, which is the same as the original confirmation fleets (.40–.51).
* **Type pattern:** it follows the intervention: precursors lengthened for mechanical and heat transfer → early warning up (mechanical +.09 / +.11, heat transfer +.14 / +.21, A / B); shortened for cooling → down (−.25 / −.23). That is the generator doing what it was told, not a model gain.
* **Cost of the change:** more abrupt faults and long slow ramps lower detection and make the benchmark harder in other ways; the irregular-schedule false-alert problem is not solved (.70).

## 7. Decision

* Do **not** adopt precursor_v4 as the benchmark; do **not** claim the model improved. The original A/B data, the frozen forest (+39 degradation features) and the 7-day alert rule remain the submission.
* Keep the generator and data as a clearly labelled experimental asset (`phase3/src/v4/`, `data/fleet_v4_precursor/`, `phase3/outputs_v4/`). It shows that making slow mechanisms observable earlier raises early warning for those types but, at a fixed false-alert budget, does not raise it overall, because the 14-day label and abrupt faults, not the model, cap it.
* No model adjustment was tried: there was no clear evidence that the new data supports earlier prediction at equal cost.

## 8. Integrity

Not touched: `data/fleet_v3`, `outputs/exp`, `phase3/outputs`, `phase3/models`, registry results of earlier experiments (new entries only). All v4 outputs sit in `phase3/outputs_v4/`, caches included; the path redirect is `phase3/src/v4/env.py`. Sealed sets never read. Checks: no chiller-seed collision with any original set; development and holdout chiller IDs disjoint; raw files have exactly the original 11 columns; event leads within the declared ranges (431 events); benchmark numbers reproduced by the same evaluation script on the original data (control 14-day early .420, final 7-day .529).

Reproduce: `python phase3/src/v4/gen_precursor_v4.py`, then `run_dev.py A|B`, `run_eval.py v4 A|B` (and `original`), `run_holdout.py A|B`, `run_precursors.py A|B`, `data_compare.py`, `report_tables.py`.
