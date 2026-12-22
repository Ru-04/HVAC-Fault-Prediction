# Why early warning is weak: evidence-based diagnosis (final investigation, 2026-12-22)

All numbers are development chillers (24 per variant), out-of-fold, nested alert protocol at about 0.5 false alerts per chiller-month, unless stated. Scripts: `precursor_signatures.py`, `limit_analysis.py`, `p30_horizon.py`, `p16_seeds.py`; tables in `phase3/outputs/precursors`, `p30`, `p16`. Hidden simulator metadata (degradation start, ramp shape, severity) was used to **diagnose** only, never as a model input.

## Short diagnosis

**The main bottleneck is missing information in the simulated data (A). The second is alert management (E), which was worth about +10 points of early warning. Feature engineering (B), horizon/label construction (C) and class imbalance or leaf size (D) are not limiting.**

* 41 % of evaluated faults (49 of 119) had a hidden degradation ramp smaller than 5 % of its final size 14 days before onset. The final model warns only 16 % of those 7 days ahead (detects 94 % / 82 % of them, but late). For the 70 faults whose ramp was at least 5 % at 14 days it warns 69 % (A) and 54 % (B) early. Even a perfect model could warn at most 70 / 119 = 59 % of faults 7 days ahead.
* At 14 days before onset a measurable change in the family's signals appears in only 20 % (mechanical), 16 % (heat transfer) and 25 % (cooling) of faults against false-signature rates of 9 %, 15 % and 12 %; at 7 days 55 %, 30 % and 66 %; at 3 days 81 %, 51 % and 87 % (variant A; B similar).
* Predicting separate horizons does not help (below); added 14- and 30-day features do not help; a smaller leaf does not help. A 7-day alert expiry raises 7-day early warning from 43 % to 53 % (A) and from 39 % to 50 % (B), mean of 5 seeds.

## Part 1: the implementation, question by question

| # | Question | Answer (evidence) |
|---|---|---|
| 1 | How are labels made? | `src/phase2/labels.py`: label(t) = 1 if a **new fault onset** (first row of a `Fault` run) falls in (t, t+H]; rows inside a fault, in gaps, in the first 30 days or with an unknowable future (gap longer than the horizon ahead, or end of data) are not scored. |
| 2 | Which horizon? | H = 14 days for training and for all headline results. Horizons 1, 3, 7 (and now 30) exist only in diagnostic experiments (P14, P30). |
| 3 | Are horizons mixed? | A 14-day positive row includes rows 1–7 days before an onset and rows 7–14 days before it; they are one class. Rows 14+ days before an onset are negatives, even when degradation has begun (about 30 % of false alerts, see the report). No other horizon enters the final model. |
| 4 | Separate information on fault categories? | No. The label is binary and the fault type is unknown at prediction time. Per-family detectors (P08/P12) were rejected (AP below the single forest). |
| 5 | How many fault events? | 245 labelled events on 24 development chillers per variant; 210 with 30 days of history before onset (pattern analysis); 119 evaluated faults after commissioning, purge and scoring rules. Each training fold sees about 180 events, each validation fold about 60. |
| 6 | Measurable change 14 days before? | A 3-day mean ending 14 days before onset exceeds the healthy 95th percentile in at least one signal of the family for 20 % / 16 % / 25 % of mechanical / heat-transfer / cooling faults, against false rates 9 % / 15 % / 12 % (`outputs/precursors/at_lead_rates_*.csv`). Only vibration (mechanical, AUC .63 at 14 days) and indoor temperature (cooling, .73) carry usable information that early. |
| 7 | 7 days before? | 55 % / 30 % / 66 % (variant A), false rates unchanged. Strong signals: vibration .77–.78, indoor temperature .84, capacity drop .83 (A only), efficiency loss .69 (heat transfer). |
| 8 | Are the 39 degradation features sufficient? | They capture the available change: the model detects 96 % / 89 % of faults, and among faults whose hidden ramp was at least 5 % at 14 days it warns 69 % / 54 % early. Adding 14/30-day windows, slopes, change, supply–return dT and a precursor-core set (P22, P30) gave no gain (table below). |
| 9 | Do windows obscure timing? | The Phase 2 set uses windows up to 7 days (24 h, 3 d, 7 d); degradation features use 1-day means with a 7-day share, floor and slow average. Timing inside a week is therefore coarse, but the 14/30-day window and slope tests show no recoverable information. |
| 10 | Does min leaf 200 suppress rare precursor patterns? | No. With the final features, leaf 50 gives AP .695 / .694 (leaf 200: .694 / .689), early warning .445 / .387 (leaf 200: .471 / .387), detection lower in both variants. The 18-configuration audit (leaf 50 / 200 / 500 × depth × class weight) points the same way. |

## Part 2: event-aligned precursors

Daily series are load- and weather-adjusted against the chiller's own first 30 healthy days (`fault_patterns.py`). "Visible N days before" means the 3-day mean ending N days before onset (what a model sees at that moment), compared with healthy 3-day windows (`at_lead_*.csv`). AUC, variant A (B in brackets where different), 69 mechanical, 73 heat-transfer, 68 cooling faults:

| Fault type, signal | 30 d | 21 d | 14 d | 10 d | 7 d | 3 d |
|---|---|---|---|---|---|---|
| mechanical, vibration level | .53 | .57 | .63 | .71 | .77 | .92 |
| mechanical, vibration variability | .47 | .57 | .58 | .67 | .78 | .90 |
| cooling, indoor temperature | .51 | .58 | .73 | .78 | .84 | .95 |
| cooling, supply air temperature | .45 | .54 | .62 | .69 | .74 | .87 |
| cooling, capacity drop | .45 | .56 | .63 | .73 | .83 | .94 (B: ≈ .5) |
| heat transfer, efficiency loss | .46 | .54 | .54 | .58 | .69 | .82 |
| heat transfer, power excess | .48 | .54 | .51 | .54 | .62 (B .71) | .68 (B .83) |

* **Which sensors change first:** vibration level and indoor temperature (cooling) lead; supply temperature follows; efficiency, power and capacity change last. Median time at which a signal's change is established (3-day mean above the healthy 95th percentile on at least 70 % of the days to onset): indoor temperature 8 days (middle half 5–12.5), supply temperature 9 (6–16), vibration level 8 (5–11.5), efficiency loss 6–8, vibration variability 5, capacity drop 6. Only 21–46 % of faults reach that criterion for their main signal (indoor 46 %, vibration level 39 %, supply 24 %, efficiency 21 %), another sign that many have no early signature.
* **Visible at 14 days:** vibration (AUC .63), indoor temperature (.73), supply temperature (.62), capacity drop in A (.63). **Only at 7 days:** efficiency loss, power excess, load-adjusted supply–return dT (.64), vibration in non-mechanical faults.
* **Stronger as the fault nears:** every useful signal, monotonically (table). **Change together:** on average 3–4 of nine signals are elevated together in the last week; the cooling family agrees most.
* **Fault-specific:** vibration ↔ mechanical; indoor / supply temperature ↔ cooling; efficiency / power ↔ heat transfer. Power excess falls (AUC .22) before cooling faults in A, so it is a different, negative pattern.
* **Also in healthy operation:** each rule above fires on 9–15 % of healthy windows (harmless disturbances the simulator designed to look like faults are included on purpose). Raw supply–return dT moves with load (AUC .40–.45 in the last week, i.e. the wrong way), so only its load-adjusted form was used.
* **Faults with no early signature:** at 14 days, 80 % (mechanical), 84 % (heat transfer) and 75 % (cooling) of faults show nothing beyond healthy noise; heat-transfer faults show an excess over healthy noise of 1 point at 14 days and 15 points at 7 days.

## Part 3: features

Tried against the rules fixed before the results (v2), development folds, frozen forest, seed 42 (A / B):

| Feature set | AP | Warned 7+ d early | Time in alert | Verdict |
|---|---|---|---|---|
| original (53) | .667 / .665 | .420 / .303 | .208 / .187 | baseline |
| + degradation (final) | .694 / .689 | .471 / .387 | .243 / .231 | accepted |
| + 14/30-day windows, slopes, instability, dT, agreement (61, P22) | .682 / .672 (with degradation) | .487 / .445 | .291 / .270 | rejected: no AP gain, time-in-alert gate |
| + 22 evidence-selected long-window columns | .690 / .682 | .387 / .395 | .253 / .274 | rejected |
| + 8 precursor-core columns (vibration, indoor, supply 14-day mean, slope, spread; P30) | .691 / .681 | .471 / .471 | .280 / .230 | rejected: A gates fail (time in alert +7 pts, false alerts .57), early warning +8 pts only in B |

Slopes (3, 7, 14 day), change in slope (`d_*_acceleration`), baseline deviation against the chiller's own history (`recent_z`, commissioning residuals), rolling spread and standard deviation, consecutive abnormal hours (`d_*_hours_above2`) and cumulative deviation (`d_*_cusum`) all already exist or were tested; the supported multi-sensor relations are the load-adjusted cooling dT, COP-versus-load and power-versus-load residuals. Pressure, flow and current do not exist in the data.

## Part 4: labels and horizons

Same features (Phase 2 + degradation), frozen forest, seed 42. Band labels drop rows whose nearer horizon is already positive, so no row is both "in 7–14 days" and "within 7 days".

AUC on each target, variant A (B within ±.02); rows = scores from the model trained for the row's target:

| Scores from | within 7 d | 7–14 d band | within 14 d | 14–30 d band | within 30 d |
|---|---|---|---|---|---|
| final model (trained for 14 d) | .871 | **.742** | .822 | .614 | .731 |
| trained for 7 d | .880 | .703 | .803 | .559 | .686 |
| trained for the 7–14 d band | .791 | .723 | .776 | .623 | .720 |
| trained for 30 d | .738 | .710 | .740 | .646 | .723 |
| trained for the 14–30 d band | .412 | .570 | .495 | .633 | .594 |

The model trained for 14 days already ranks the 7–14-day band **better** (.742) than the model trained for that band (.723). Band-specific and 30-day models are worse as alert scores under the unchanged protocol (AP .60 / .56 / .34 for band 7–14, 30 d and band 14–30 against .694; early warning .35 / .33 / .22 against .47 in A; in B the 30-day model warns 40 % early against 39 % but AP is .58 and alert precision .51 against .57). The 14–30 day band is barely separable by any model (best AUC .65, no-skill AP .46). **Conclusion: the 14-day label is not what limits early warning; separate horizon models are not justified** (consistent with P14, where stacked and hazard models for the forest were within noise).

## Part 5: the data limit

* **Is there precursor information at all?** Yes: degradation starts at least 14 days before onset in 72 % of events and at least 7 days before in 96 % (median 17–22 days by type). But the simulated ramp is convex for many faults: the effect at 14 days before onset is below 5 % of its final size in 40 % of faults (51 % of mechanical, 38 % heat transfer, 32 % cooling) and below 5 % at 7 days in 13 %. Sensor noise hides such small effects.
* **Sudden faults?** Not strictly sudden: the ramp always starts at least 5 days before onset, but with a convex ramp the first measurable change comes within about a week.
* **Timestamps accurate?** Onsets are the first `Fault` row and are exact in the data; the hidden ramp start is simulator metadata and not observable.
* **Sampling frequency?** 15-minute sampling is far finer than the days-long ramps; it is not limiting (daily means lose nothing).
* **Which categories cause the missed early warnings?** Of the final model's faults not warned 7 days early: mechanical 41 % / 34 %, heat transfer 37 % / 41 %, cooling 22 % / 25 % (A / B). Cooling is the best case (65 % / 55 % early) because indoor temperature rises early; heat-transfer faults are the weakest (39 % / 21 %).
* **Measured performance versus hidden-health oracle (A / B):** current sensor RF early7 .42 / .30 (final .47 / .39); an oracle given the true hidden health level reaches AP .750, early .454 / .454, recall at 80 % precision .53; given hidden health plus repair history AP .80, early .445; with every hidden variable AP .83–.84, early .555 / .412. So even with information no deployed model can have, 7-day early warning stays at 41–56 %.
* **Does the data support a 14-day target?** Detection within 14 days (96 % / 89 %) is supported; early warning of 7 days for 50 % of all faults is at the edge of what the data contain (ceiling 59 % of faults, 41 % of faults carry almost nothing at 14 days).

## Part 6: the one lever that worked: alert management

An alert already opens after 4 consecutive high readings, closes after 24 hours below and, by the project rule, expires after 14 days (a still-high score notifies again). With a **7-day expiry**, an alert opened too early (more than 14 days before the fault, which counts as false) no longer hides a later alert that would have been a correct 7–14-day warning. Five seeds, nested protocol, 0.5 budget (A / B):

| | early 7 d | detected | alert precision | false alerts per chiller-month | time in alert |
|---|---|---|---|---|---|
| original forest, 14-day expiry | .387 ± .027 / .318 ± .015 | .813 / .748 | .564 / .563 | .47 / .44 | .208 / .196 |
| final forest, 14-day expiry | .434 ± .022 / .390 ± .010 | .966 / .901 | .582 / .594 | .53 / .47 | .259 / .231 |
| final forest, **7-day expiry** | **.529 ± .000 / .496 ± .028** | .958 / .906 | .645 / .648 | .54 / .50 | .254 / .240 |

The early-warning count in A is 63 of 119 for every seed, so the 53 % has no seed spread, but it is a count that saturates at the number of faults with usable information. The rule satisfies the v2 gates (false alerts ≤ .55, time in alert within 5 points of the original, alert precision not lower). It sends more notifications (309 alerts against 254 in A over the development set), so a user who counts every notification should read the false-alert rate, not alert precision, as the cost. Alert settings are chosen on development folds only.

## Experiments run in this investigation (all logged)

P30 (horizon and band models, precursor-core features, leaf 50), P16-seeds (expiry rule over 5 seeds), the precursor and hidden-effect analyses. No sealed data were read.

## Part 7: validation table (development folds, seed 42, 14-day expiry, about 0.5 false alerts per chiller-month)

`band 7–14` columns score each model's output against the 7–14-day band label (no-skill AP .17). Timestamp precision and recall are at the F1-best threshold chosen on the other folds. Full file: `phase3/outputs/report/final_p30_comparison.csv`.

| Variant | Model | AP | band 7–14 AUC / AP | Detected (any warning ≤ 14 d) | Warned 7+ d | Alert precision | False alerts / chiller-month | Time in alert | Timestamp precision / recall |
|---|---|---|---|---|---|---|---|---|---|
| A | original | .667 | .731 / .389 | 81 % | 42 % | 56 % | .47 | 21 % | .57 / .69 |
| A | **final (+ degradation)** | **.694** | **.742 / .407** | 96 % | 47 % | 60 % | .50 | 24 % | .64 / .63 |
| A | + 8 precursor columns | .691 | .739 / .397 | 97 % | 47 % | 55 % | .57 | 28 % | .59 / .69 |
| A | horizon 7 d | .672 | .703 / .327 | 98 % | 40 % | 56 % | .58 | 25 % | .59 / .65 |
| A | band 7–14 d | .596 | .723 / .376 | 68 % | 35 % | 50 % | .53 | 21 % | .50 / .69 |
| A | horizon 30 d | .558 | .710 / .307 | 58 % | 33 % | 44 % | .54 | 22 % | .43 / .85 |
| A | final, leaf 50 | .695 | .740 / .414 | 94 % | 45 % | 58 % | .49 | 27 % | .62 / .64 |
| B | original | .665 | .725 / .381 | 72 % | 30 % | 57 % | .43 | 19 % | .56 / .68 |
| B | **final (+ degradation)** | **.689** | **.739 / .392** | 89 % | 39 % | 57 % | .50 | 23 % | .60 / .67 |
| B | + 8 precursor columns | .681 | .734 / .384 | 92 % | 47 % | 60 % | .45 | 23 % | .58 / .69 |
| B | horizon 7 d | .668 | .705 / .327 | 97 % | 39 % | 58 % | .52 | 26 % | .60 / .63 |
| B | band 7–14 d | .605 | .727 / .377 | 66 % | 35 % | 51 % | .50 | 19 % | .53 / .70 |
| B | horizon 30 d | .584 | .732 / .346 | 66 % | 40 % | 51 % | .46 | 24 % | .46 / .80 |
| B | final, leaf 50 | .694 | .743 / .405 | 86 % | 39 % | 62 % | .43 | 21 % | .60 / .67 |

No variant of the forest beats the final model on average precision, and the changes that raise early warning in one variant (precursor columns in B, 30-day horizon in B) leave it unchanged or lower in the other, or fail the time-in-alert and false-alert gates; they are within experimental noise (seed standard deviation of the early-warning share .01–.03) and are not claimed. **Decision: the final model stays the frozen forest with the 39 degradation features; the alert rule changes to a 7-day expiry.**
