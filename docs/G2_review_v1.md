# Gate G2: dataset review

> **Superseded.** First G2 submission, data version v1. Kept as the record of the original findings. Current review: [G2_review.md](G2_review.md).

**Status:** awaiting approval. No features, models or test evaluation have been started.

## Recommendation

**Suitable for model development after one fix.** Sustained temporary dips must be placed in fault-free periods (issue 1). The other issues can be carried forward as stated limitations.

## 1. Dataset summary

| Item | Value |
|------|-------|
| File | `data/raw/hvac_raw.csv`, seed 42, SHA-256 in `data/metadata/generation_summary.json` |
| Period | 2026-01-01 to 2027-06-30 |
| Rows | 52,216 raw; 52,416 cleaned |
| Faults | 14 episodes: 5 mechanical, 5 heat transfer, 4 cooling; split 8 / 3 / 3 |
| `Fault = 1` | 1,928 rows, 3.68% |
| Disturbances | 60 vibration spikes, 20 high occupancy, 15 sudden demand, 10 sensor bias, 8 efficiency dips, 8 capacity dips, 6 false precursors, 5 heatwaves |
| Scenario subsets (training only) | normal 9,962; mechanical 5,752; heat transfer 6,228; cooling 4,692; temporary 4,854 rows, in `data/scenarios/` |

Data quality: [data_quality_report.md](data_quality_report.md). Figures and observations: [01_data_exploration.ipynb](../notebooks/01_data_exploration.ipynb).

## 2. Verification results

`pytest tests`: **20 passed** (environment 4, generation 8, cleaning 4, alert rules 4).

| Checked | Result |
|---------|--------|
| Same seed reproduces; another seed differs | Pass |
| Schema is the 11 required columns; no metadata columns | Pass |
| 14 independent episodes; `Fault` matches the event metadata | Pass |
| Delivered cooling = min(demand, capacity); power = cooling / COP; load saturates at 100% (115 cleaned rows) | Pass |
| At least 5 healthy days between episodes; every onset has its full 14-day window scored | Pass |
| Future rows do not change earlier cleaned values; parameters fitted on training only | Pass |

Acceptance checks from the specification, training data only:

| Check | Result |
|-------|--------|
| No single raw or 24 h sensor signal above ROC AUC 0.85 | **Pass overall** (best raw sensor 0.74, best ratio 0.81). **Fails for one type:** supply air reaches 0.95 on cooling faults |
| Vibration threshold alone does not catch most faults early | Pass: 3 of 8 at 0.5 false alerts per month |
| Disturbances overlap real degradation | Partly: vibration and COP yes, supply air no |

## 3. Fault events

| ID | Split | Type | Degradation starts | Onset | Fault ends |
|----|-------|------|--------------------|-------|------------|
| E01 | train | mechanical | 2026-01-18 | 2026-02-08 | 2026-02-09 |
| E02 | train | heat transfer | 2026-03-02 | 2026-03-14 | 2026-03-14 |
| E03 | train | cooling | 2026-03-30 | 2026-04-29 | 2026-05-01 |
| E04 | train | mechanical | 2026-05-24 | 2026-05-30 | 2026-05-31 |
| E05 | train | heat transfer | 2026-06-22 | 2026-07-10 | 2026-07-11 |
| E06 | train | mechanical | 2026-07-23 | 2026-08-17 | 2026-08-20 |
| E07 | train | cooling | 2026-09-07 | 2026-09-21 | 2026-09-22 |
| E08 | train | heat transfer | 2026-10-03 | 2026-10-31 | 2026-11-02 |
| E09 | val | mechanical | 2026-12-13 | 2026-12-23 | 2026-12-24 |
| E10 | val | heat transfer | 2027-01-02 | 2027-01-24 | 2027-01-27 |
| E11 | val | cooling | 2027-02-07 | 2027-02-24 | 2027-02-25 |
| E12 | test | mechanical | 2027-03-29 | 2027-04-14 | 2027-04-16 |
| E13 | test | cooling | 2027-05-03 | 2027-05-14 | 2027-05-15 |
| E14 | test | heat transfer | 2027-05-23 | 2027-06-14 | 2027-06-16 |

## 4. Five scenarios

| Scenario | Figure | What it shows |
|----------|--------|---------------|
| Normal | [05](../outputs/figures/05_scenario_normal.png) | Daily cycles; power follows load |
| Mechanical | [06](../outputs/figures/06_scenario_mechanical.png) | Vibration level and spread rise; COP evidence is late |
| Heat transfer | [07](../outputs/figures/07_scenario_heat_transfer.png) | COP declines with partial recoveries |
| Cooling | [08](../outputs/figures/08_scenario_cooling.png) | Supply and indoor temperature rise, very cleanly |
| Temporary | [09](../outputs/figures/09_scenario_temporary.png) | Spikes, false precursors and heatwaves beside real degradation |

Side by side: [10](../outputs/figures/10_scenario_comparison.png). Fault timeline: [04](../outputs/figures/04_fault_timeline.png).

## 5. Realism issues, most serious first

**1. Training has almost no sustained dip without a fault.** All 5 training efficiency dips overlap real fault episodes, and no capacity dip lies fully inside training and clear of one. A model could learn that a dip means a fault. The 3 false precursors are the only sustained harmless examples.
**Fix:** place efficiency and capacity dips only in fault-free periods. Tested in memory: 8 of 8 training dips become clear, and the threshold rules below barely change.

**2. One ratio nearly exposes the hidden capacity.** A single threshold on 24 h output per load (COP × power / load) detects 7 of 8 training faults, 5 at least 7 days early, at 0.37 false alerts per month. It is tuned on the same data, so optimistic. It follows from defining load against available capacity. In memory, more capacity drift or weaker fault effects only reduced "early" from 5 to 4.
**Proposal:** keep it, and make this rule a required baseline that every model must beat.

**3. Supply air is too clean for cooling faults** (AUC 0.95). Almost nothing else moves it. Added setpoint changes gave 0.93; effects cut to about half gave 0.89.
**Proposal:** report results per fault type and claim no model skill from cooling faults.

**4. Faults are tidier than real ones.** Every fault has a smooth lead-up, there are three patterns, and the unit never shuts down.

**5. Smaller points.** Healthy vibration spans 0.49 to 1.20 mm/s, lower than the 0.7 to 1.4 the specification expected. Air temperatures are not energy-balanced with cooling output, as there is no airflow sensor.

## 6. Can the three models learn from this?

- **Rows:** 29,024 scored training rows, 10,752 positive. Enough to fit all three.
- **Events:** only 8 training faults (3 mechanical, 3 heat transfer, 2 cooling). This is the binding limit.
- **Unlearnable positives:** E04 degrades for 6 days, so about 8 of its 14 positive days hold no sensor evidence.
- **LSTM:** a 48 h window cannot see multi-week drift unless long-window features are included. With 8 events it is the most likely to overfit, and may not beat the trees.
- **Threshold choice:** validation spans 3.6 months, so 0.5 false alerts per month means at most 1 false alert. Selection will be coarse.

## 7. Leakage and independence

- The generator's formulas and the full event schedule, including test, are known to us. Features will follow the brief's list, not the simulator's internals.
- Signal plots and ease checks used training only. Label shares, row counts, gap dates and cleaning scores were computed over all periods, as aggregates.
- `row_scenarios.csv` holds the hidden degradation value. It sits in `data/metadata/` and must never be joined to model inputs.
- `Fault` is still in the cleaned file and must be excluded from features in M4.

## 8. Changes made since Gate G1 approval

| Change | Reason |
|--------|--------|
| E11 onset moved to 02-24, E14 to 06-14 (22 days degradation) | 1.2 and 4.5 days of their warning windows would have gone unscored. Positive shares became 46.9% and 46.4% |
| Added 8 temporary capacity dips | Otherwise only faults reduced capacity |
| Seven random streams instead of six | Separate stream for slow process drift |

## 9. Decisions for you

1. Apply the fix for issue 1 and regenerate? (recommended)
2. Accept issues 2 and 3 with the added baseline and per-type reporting, or make the fault signatures weaker?
3. Approve moving to features and targets (M4).
