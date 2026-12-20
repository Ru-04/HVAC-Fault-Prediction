# Gate G2: updated dataset review (data version v2)

**Date:** 2026-12-20. **Status:** awaiting your approval. M4 has not started: no features, models, tuning or test evaluation.

The first submission is kept in [G2_review_v1.md](G2_review_v1.md).

## 1. Recommendation

**Ready for feature engineering, if you accept that version 2 is much harder than version 1.** The data now holds what it was missing: harmless sustained dips in every split. No single-threshold rule is now far above chance. Feature engineering and models may improve on that, but nothing here shows that they will.

I recommend keeping v2 as it is and reporting whatever the models achieve. Section 4 gives the evidence and the alternatives.

## 2. Original findings and what was done

| # | Finding | Action | Outcome |
|---|---------|--------|---------|
| 1 | No training efficiency dip was clear of a real fault | New version v2: dips placed away from every degradation-to-recovery period | Training: 3 efficiency and 5 capacity dips, all outside every 14-day warning window |
| 2 | Output per load nearly exposes hidden capacity | Dependency analysed; kept as baseline; ablation added to scope | It follows from how load is defined (section 5) |
| 3 | Supply air too clean for cooling faults | Added set-point changes; measured overlap; added supply baseline | AUC 0.95 → 0.83 (section 6) |
| 4 | 33 good readings removed by the cleaner | Each one traced; two-tier rules | 33 → 7 (section 7) |
| 5 | Dataset needed re-validation | Checks re-run, tests added | Section 8 |
| 6 | No version control | Local Git repository, no remote | Section 11 |

## 3. Before and after

Fault schedule, `Fault` column and labels are identical in v1 and v2 (tested).

| Item | v1 | v2 |
|------|----|----|
| Raw / cleaned rows | 52,216 / 52,416 | 52,216 / 52,416 |
| Fault episodes (train / validation / test) | 8 / 3 / 3 | 8 / 3 / 3 |
| `Fault = 1` rows | 1,928 (3.68%) | 1,928 (3.68%) |
| Positive share of scored rows | 37.0 / 46.9 / 46.4% | 37.0 / 46.9 / 46.4% |
| Set-point changes | 0 | 14 |
| Training rows: healthy | 9,962 | 6,460 |
| Training rows: temporary disturbance | 4,854 | 8,356 |
| Training rows: degradation / fault / recovery | 14,784 / 1,080 / 808 | 14,784 / 1,080 / 808 |

Dips clear of every fault episode, out of all dips:

| Split | Efficiency v1 | Efficiency v2 | Capacity v1 | Capacity v2 |
|-------|---------------|---------------|-------------|-------------|
| Train | 0 of 5 | 3 of 3 | 1 of 3 | 5 of 5 |
| Validation | 1 of 2 | 2 of 2 | 2 of 4 | 2 of 2 |
| Test | 1 of 1 | 3 of 3 | 1 of 1 | 1 of 1 |

The new dips differ in size, duration (1 to 6 days), build-up time (1 to 36 hours), recovery shape (step, linear, exponential) and effect on other sensors. Settings are in `config/generation_config.json`.

## 4. Difficulty: v2 is much harder

Best single-threshold rule on training data: faults warned at least 7 days early, out of 8 (faults detected in brackets). The threshold is chosen on the same data, so these are optimistic.

| Rule (24 h mean) | v1, 0.5 false alerts/month | v2, 0.5 | v1, 1.0 | v2, 1.0 |
|------------------|----------------------------|---------|---------|---------|
| Vibration high | 3 (4) | 3 (4) | 4 (5) | 4 (5) |
| COP low | 3 (7) | 3 (6) | 4 (8) | 3 (6) |
| Output per load low | 5 (7) | 2 (4) | 6 (8) | 4 (7) |
| Supply air high | 5 (7) | 1 (2) | 5 (7) | 1 (3) |
| **No skill:** alert every N days, sensors ignored | 1.6 (3.1) | 1.6 (3.1) | 3.1 (6.2) | 3.1 (6.2) |

With 8 faults, a difference of one or two is not meaningful. So in v2 no rule is clearly better than chance at early warning.

**Which change did this?** Two variants were built in memory (`src/version_compare.py`):

| Variant | Cooling AUC (supply air) | Output-per-load rule, 0.5 | Supply rule, 0.5 / 1.0 |
|---------|--------------------------|---------------------------|------------------------|
| v1 | 0.95 | 5 (7) | 5 (7) / 5 (7) |
| v1 + set-point changes | 0.93 | 5 (7) | 3 (5) / 4 (7) |
| v2 without set-point changes | 0.89 | 2 (4) | 1 (2) / 3 (5) |
| v2 | 0.83 | 2 (4) | 1 (2) / 1 (3) |

The **dips you asked for** cause most of the change. A harmless capacity dip looks like lost capacity to any one-signal rule, so it raises false alerts and forces the threshold up.

| Option | Effect | My view |
|--------|--------|---------|
| **A. Keep v2** | Honest, hard problem. Models may end up close to the baselines | **Recommended** |
| B. Drop set-point changes | Rules at 0.5 unchanged; supply rule at 1.0 goes from 1 to 3 early; cooling AUC 0.83 → 0.89 | Reasonable if you think set-point resets are unrealistic for this plant |
| C. Weaken or reduce the dips | Easier again, needs a v3 | Not advised: tuning the simulator to reach a difficulty target makes later results mean little |

The size and frequency of dips and set-point changes are my assumptions, not measured plant behaviour.

## 5. Output per load

`Output_per_load = COP x Power_kW / Chiller_Load_%`

In the simulator, `COP x Power` is delivered cooling and `Load = 100 x cooling / available capacity`. So the ratio equals available capacity / 100, **exactly**, whether demand is below or above capacity (checked: error 7e-15). Sensor noise adds 3.5% per reading and 0.5% on a 24 h mean.

| Question | Answer |
|----------|--------|
| Physical or constructed? | The identity is real arithmetic. Its usefulness depends on load meaning a share of **available** capacity, which is a modelling choice |
| If load meant a share of **rated** capacity | The ratio would be constant: AUC 0.53 instead of 0.70 |
| Decision | Keep it, keep the threshold rule as a baseline, and test models with and without it |

Ablation planned for M5 and M6, all on the same timestamps:
1. All features.
2. Without `Output_per_load`, `Cooling_Output_Estimate` and their derivatives.
3. Also without `Chiller_Load_%` and its derivatives, because trees can rebuild the ratio from Load, COP and Power.

Models are not required to beat the rule.

## 6. Cooling separability and the 0.95

**What 0.95 was:** the ROC AUC of one signal, supply air temperature (24 h mean), for telling "cooling fault within 14 days" rows from rows with no fault within 14 days, on v1 training data. It was not a model score or an accuracy.

On v2 training data:

| Measure | 15-minute reading | 24 h mean |
|---------|-------------------|-----------|
| AUC | 0.80 | 0.83 |
| Overlap of the two distributions | 55% | 44% |
| Pre-cooling-fault rows above the 99th percentile of other rows | 14% | 10% |
| Same, 0 to 5 days before onset | 31% | 29% |
| Same, 5 to 10 days | 9% | 0% |
| Same, 10 to 14 days | 1% | 0% |

See [15_cooling_overlap.png](../outputs/figures/15_cooling_overlap.png).

**Small sample:** 2,688 rows, but only **2 independent cooling faults** in training (1 in validation, 1 in test). Before E03, a set-point reduction of about 1 °C starting 3.5 days before onset hides part of the rise. Per-type results will be reported as counts (for example 1 of 1), never as percentages alone.

## 7. Cleaning false positives

The 33 removals on v1 with the old rules:

| Sensor, method | Count | Cause |
|----------------|-------|-------|
| Indoor temperature, frozen | 15 | Natural flat stretches: low noise and 0.1 °C resolution |
| Indoor temperature, spike | 7 | Step edges of simulated sensor bias |
| Return temperature, spike | 8 | Step edges of simulated sensor bias |
| Return temperature, frozen | 1 | Natural flat stretch |
| Load, frozen | 2 | Load held at 100% saturation during a fault |

- **Split:** train 25, validation 5, test 3.
- **Pre-fault window:** 19 of 33 were within 14 days before a fault.
- **What happened to them:** all 33 were replaced by forward fill. None were left missing.
- **Largest error:** 1.5 °C indoor, 1.7 °C return.
- **Effect on degradation:** 24 h pre-fault means moved by at most 0.15 of a sensor standard deviation.

**New rules:** a suspicious reading gets an indicator column; only strong evidence removes it. Saturated load and humidity are never "frozen", and the run length needed to remove is learned per sensor (8 to 11 readings).

| | Old rules, v1 | New rules, v1 | New rules, v2 |
|--|---------------|---------------|---------------|
| Good readings removed | 33 | 14 | 7 |
| Invalid caught (of 30) | 30 | 30 | 30 |
| Outliers removed (of 60) | 59 | 59 | 58 (2 flagged, kept) |
| Frozen removed (of 171) | 130 | 130 | 130 |

The 7 remaining on v2 are all indoor temperature, in training, before a fault: 6 bias step edges and 1 flat stretch. Another 201 good readings are flagged but kept. Per-reading tables: `outputs/metrics/false_positives_*.csv`.

**Read 33 → 7 with care.** I changed the rules after seeing which readings were wrong, and scored them on the same data. That audit covered all periods, including validation and test. The load saturation case that prompted one change is in validation. Thresholds are fitted on training rows only.

## 8. Validation and test results

| Check (v2) | Result |
|------------|--------|
| 15-minute grid is continuous | Pass |
| Rows reconcile: 52,216 − 40 duplicates + 240 restored = 52,416 | Pass |
| 14 episodes; 8 / 3 / 3; `Fault` matches metadata | Pass |
| Label share per split, unchanged from v1 | 37.0 / 46.9 / 46.4% |
| Healthy and degraded rows in training | 6,460 healthy, 14,784 degradation |
| Both dip kinds outside a warning window in every split | Pass |
| Load, capacity, cooling, COP and power consistent | Pass |
| Cleaned output holds no simulator metadata | Pass |
| Version v1 still reproduces byte for byte; no overwrite possible | Pass |
| Training diagnostics unchanged when validation and test sensor values are altered | Pass |

`pytest tests`: **38 passed** (environment 4, generation 7, data versions 10, cleaning 8, diagnostics 4, alert rules 5), one process per test file. Notebook 01 runs top to bottom.

**One earlier run of this final suite did not pass.** It ran alongside three data scripts. Windows Application Control blocked a matplotlib file, which failed 3 environment tests, and four other test processes ended with no output. The next run passed all 38 with no code or setting change. The block is in the Windows Code Integrity log. Found later the same day: Windows logged low virtual memory at 17:26 and 17:27, which is why the four processes wrote nothing. Test files now run at most three at a time.

**Did the test period influence design?** No test sensor values were plotted or analysed for signal strength. I did see test-period information in three places: simulator event and dip counts per split, label shares, and the cleaning audit (section 7).

## 9. Scenarios (training data only)

| Figure | Shows |
|--------|-------|
| [05 normal](../outputs/figures/05_scenario_normal.png) | Daily cycles; power follows load |
| [06 mechanical](../outputs/figures/06_scenario_mechanical.png) | Vibration rises; COP evidence is weak before 2 of 3 |
| [07 heat transfer](../outputs/figures/07_scenario_heat_transfer.png) | COP declines; output per load barely moves before 2 of 3 |
| [08 cooling](../outputs/figures/08_scenario_cooling.png) | Supply and indoor temperature rise |
| [09 temporary](../outputs/figures/09_scenario_temporary.png) | Set-point changes and dips beside real degradation |
| [10 side by side](../outputs/figures/10_scenario_comparison.png) | Disturbances overlap all three fault types |

## 10. Remaining limitations

- Synthetic data: one author for the simulator and the models.
- 8 training faults; 3 each in validation and test. One test fault is 33 points of detection rate.
- Dips are placed using the fault schedule, so a harmless dip never overlaps real degradation. Real plants offer no such guarantee.
- Set-point is not in the required columns, so a set-point change can only be inferred.
- Faults are tidier than real ones, and the unit never shuts down.
- E04 degrades for only 6 days, so it cannot be warned 7 days early from sensors.
- Spike rule: a real sudden step larger than the threshold is treated as a spike for its first few readings.
- For 6 of 9 sensors the flag and remove thresholds coincide. Only supply temperature, return temperature and vibration have a "flag but keep" band for jumps.
- A frozen sensor's first readings cannot be detected causally (41 of 171 cells missed).

## 11. Version control

Local repository, branch `main`, **no remote**. The first submission is tagged `g2-first-submission`; this one `g2-data-v2`.

| Data version | File | Config |
|--------------|------|--------|
| v1 | `data/raw/v1/hvac_raw.csv` | `config/generation_config_v1.json` |
| v2 (current) | `data/raw/v2/hvac_raw.csv` | `config/generation_config.json` |

Checksums are in `data/metadata/<version>/generation_summary.json`. The assignment document is excluded from Git.

## 12. Decisions for you

1. Keep v2 (option A), or choose B or C?
2. Approve G2, so that M4 can start?
