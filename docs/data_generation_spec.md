# Synthetic Data Generation Specification (Stage 1)

**Status:** approved at Gate G1 (2026-12-20), with the amendments in section 15. Where they differ, section 15 and `config/generation_config.json` apply.

## 1. How to read this

Each relationship carries a label:

- **[P] Physical:** a definition or a direction of effect that holds for real chillers.
- **[A] Assumption:** a number, shape or behaviour chosen for this simulation.

A [P] label covers the **direction or definition only**. Every coefficient is [A]. None is a manufacturer specification or an engineering limit.

## 2. Dataset

| Item | Value |
|------|-------|
| Period | 2026-01-01 00:00 to 2027-06-30 23:45 (546 days) |
| Interval | 15 minutes |
| Rows before corruption | 52,416 |
| Rows after corruption | 52,216 (240 removed by gaps, 40 duplicates added) |
| Fault episodes | 14: 5 mechanical, 5 heat transfer, 4 cooling |
| `Fault = 1` rows | 1,928 (3.68%) |
| Columns | The 11 in the assignment, unchanged |
| Seed | 42 |

**Randomness [A].** One seed creates a `SeedSequence`, which spawns one independent generator for each of weather, occupancy, sensors, faults, disturbances and corruption. Changing the corruption plan then leaves the underlying signals unchanged. No function re-seeds.

**The sample rows** are calibration points and are not copied (decision D2). Their fault appears after under 2 hours of drift and would have almost no history.

**Site [A].** A warm, coastal, southern-hemisphere building with mixed use round the clock. This explains 28.5 °C at midnight on 1 January and a load above 60% at that hour.

## 3. Generation order

Each step uses only the steps above it, one time step at a time, so the series is continuous.

```
calendar -> weather -> occupancy -> cooling demand -> capacity -> load
         -> efficiency (COP) -> power -> air temperatures -> vibration
         -> measurement noise -> data corruption
Faults and disturbances act on capacity, efficiency, temperatures and vibration.
```

## 4. Formulas

Notation: `h` hour of day, `doy` day of year, `T` outdoor °C, `H` humidity %, `O` occupancy 0 to 1, `d` hidden degradation 0 to 1, `AR` first-order autoregressive noise, `x = AR(φ, σ)` meaning `x_t = φ·x_(t-1) + e_t` with stationary standard deviation σ.

### 4.1 Weather

```
T = 27 + 4·cos(2π(doy − 15)/365) + 4.5·cos(2π(h − 15)/24) + AR_daily(0.7, 1.2) + AR_fast(0.95, 0.4) + heatwave
H = 65 − 2.5·4.5·cos(2π(h − 15)/24) + AR_daily(0.6, 7) + AR_fast(0.9, 2)      clipped to 25..98
```

- [P] Relative humidity falls as temperature rises when moisture content is similar.
- [A] Mean, amplitudes, peak hour (15:00), peak season (mid-January) and noise levels.

### 4.2 Occupancy [A]

| Time | Weekday | Weekend |
|------|---------|---------|
| 21:00 to 07:00 | 0.6 | 0.6 |
| 07:00 to 09:00 | ramp 0.6 to 1.0 | ramp 0.6 to 0.75 |
| 09:00 to 18:00 | 1.0 | 0.75 |
| 18:00 to 21:00 | ramp down to 0.6 | ramp down to 0.6 |

Plus `AR(0.9, 0.04)`.

### 4.3 Cooling demand, capacity and load

```
q      = 0.35 + 0.022·(T_lag − 24) + 0.22·O + 0.10·(H − 60)/100 + AR(0.9, 0.025)      demand, share of rated
C_eff  = 2600 · (1 − 0.004·max(0, T − 30)) · (1 + AR_slow) · (1 − a_c·d)              kW
Load   = 100 · min(q·2600 / C_eff, 1)                                                 %
Q      = Load/100 · C_eff                                                             kW delivered
```

- `T_lag` is a trailing exponential average of `T` with a time constant near 2 h, for building thermal inertia [P direction, A value].
- `AR_slow` changes over days, σ = 0.03. It stops capacity being constant in healthy operation.
- [P] Demand rises with outdoor temperature, occupancy and moisture. Capacity falls in hotter conditions.
- [A] Rated capacity 2,600 kW and every coefficient.

**Meaning of `Chiller_Load_%` [A].** Load is demand as a share of the capacity **currently available**. When capacity degrades, load rises while delivered cooling stays flat. This reproduces the sample, where load climbs from 62% to 77% at about 1,600 kW of cooling.

### 4.4 Efficiency and power

```
COP   = 5.1 · [1 − 0.35·(PLR − 0.65)²] · [1 − 0.012·(T − 28.5)] · (1 + AR_slow_eff) · (1 − a_e·d)
Power = Q / COP
```

- `PLR = Load/100`. `AR_slow_eff` changes over days, σ = 0.025.
- [P] `COP = cooling output / electrical input`. Efficiency varies with part load and falls as heat rejection gets hotter.
- [A] Curve shapes and coefficients. Outdoor dry-bulb stands in for condensing conditions.
- Measured COP and power get independent noise, so `COP × Power` matches `Q` only approximately, as with real meters.

### 4.5 Air temperatures

```
unmet  = max(0, q·2600 − C_eff) / 2600
T_sup  = 14.4 − 2.0·(q − 0.62) + 6·unmet + a_s·d
T_in   = 23.5 + 0.06·(T_lag − 28) + 0.6·(O − 0.5) + 8·unmet + a_i·d
T_ret  = T_in − 1.85
```

- [P] Unmet demand warms the supply air and the space. Return air follows the space.
- [A] Setpoint, control response and coefficients. The −1.85 °C offset matches the sample, where return reads below indoor. That is unusual and may reflect sensor placement.
- `T_in` is smoothed with a trailing exponential average.

### 4.6 Vibration

```
V = 0.6 + 0.5·PLR + AR_slow_vib + a_v·d + noise(0.08·(1 + k_v·d)) + spikes
```

- [P] Mechanical deterioration tends to raise vibration level and variability.
- [A] Levels and coefficients. No vibration severity standard is used as a limit.

### 4.7 Measurement noise and rounding [A]

| Sensor | Noise σ | Resolution |
|--------|---------|------------|
| Outdoor, indoor, supply, return temperature | 0.2, 0.1, 0.15, 0.15 °C | 0.1 |
| Humidity, load | 1.0, 1.5 points | 1 |
| Power | 1.5% | 1 kW |
| COP | 0.08 | 0.01 |
| Vibration | 0.05 | 0.01 |

The sample shows COP to 1 decimal. Two decimals are used so that rounding does not dominate the signal.

## 5. Calibration and healthy ranges

Computed from the formulas without noise:

| Condition | T / H / O | Load % | Q kW | COP | Power kW |
|-----------|-----------|--------|------|-----|----------|
| Sample row 1 (sample: 62, 5.1, 320) | 28.5 / 58 / 0.79 | 62 | 1,614 | 5.10 | 317 |
| Sample row 8, degraded (sample: 77, 4.5, 355) | 30 / 55 / 0.66, a_c·d = 0.20, a_e·d = 0.09 | 78 | 1,618 | 4.53 | 357 |
| Summer night | 27 / 70 / 0.6 | 56 | 1,451 | 5.18 | 280 |
| Summer afternoon | 35 / 55 / 1.0 | 82 | 2,098 | 4.65 | 451 |
| Heatwave afternoon | 40 / 45 / 1.0 | 94 | 2,358 | 4.26 | 553 |
| Winter night | 19 / 70 / 0.6 | 38 | 993 | 5.54 | 179 |
| Winter afternoon | 27 / 55 / 1.0 | 63 | 1,641 | 5.19 | 316 |

**Expected healthy ranges [A]**, including noise: outdoor 16 to 38 °C (heatwaves to about 42), indoor 22.5 to 25.5 °C, humidity 35 to 95%, load 30 to 95%, supply 13.5 to 15.5 °C, return 20.5 to 23.5 °C, power 150 to 560 kW, COP 4.1 to 5.8, vibration 0.7 to 1.4 mm/s.

A degraded COP of 4.5 is also a normal hot-day value. This overlap is intentional.

## 6. Faults and recovery

### 6.1 Hidden degradation [A]

```
d(t) = s · ((t − t_start) / (t_onset − t_start)) ^ γ        for t_start ≤ t < t_onset
```

- Severity `s` 0.75 to 1.0. Shape `γ` 1.0 to 2.5 (higher means faster near the end).
- Temporary partial recoveries: `d` drops by 30 to 60% for 6 to 48 h, then resumes.
- Small noise on `d`, so the path is not perfectly monotonic.
- `d` is never written to the model inputs.

### 6.2 Effects at d = 1 [A, directions P]

Each episode draws its own values, so no two look alike.

| Effect | Mechanical | Heat transfer | Cooling performance |
|--------|------------|---------------|---------------------|
| Vibration `a_v`, mm/s | 0.8 to 1.5 | 0 to 0.2 | 0 to 0.2 |
| Variability `k_v` | 1.0 to 2.0 | 0 to 0.3 | 0 to 0.3 |
| Efficiency loss `a_e` | 6 to 12% | 10 to 20% | 4 to 10% |
| Capacity loss `a_c` | 0 to 8% | 8 to 15% | 15 to 25% |
| Supply temperature `a_s`, °C | 0 to 0.3 | 0.3 to 0.8 | 1.0 to 2.5 |
| Indoor temperature `a_i`, °C | 0 | 0 to 0.4 | 0.5 to 1.5 |

The simulation does not diagnose a component. The types are signal patterns.

### 6.3 Fault and maintenance

- `Fault = 1` is the **failure period** that begins at onset. The degradation period before it is `Fault = 0`.
- During the fault, `d` stays near `s` with extra variability. The unit keeps running (simplification).
- `Fault` returns to 0 at maintenance. Recovery then takes 12 to 48 h: `d` decays to a residual of 0 to 0.08, with unsettled readings.
- Vibration baseline may shift by ±0.1 mm/s after maintenance.

## 7. Event schedule [A]

Dates are chosen by hand to give coverage and irregular spacing. Sensor noise and effect sizes come from the seed.

| ID | Split | Type | Degradation starts | Onset | Days of degradation | Fault hours |
|----|-------|------|--------------------|-------|---------------------|-------------|
| E01 | train | mechanical | 2026-01-18 | 2026-02-08 14:00 | 21 | 30 |
| E02 | train | heat transfer | 2026-03-02 | 2026-03-14 03:00 | 12 | 18 |
| E03 | train | cooling | 2026-03-30 | 2026-04-29 11:00 | 30 | 48 |
| E04 | train | mechanical | 2026-05-24 | 2026-05-30 19:00 | **6** | 12 |
| E05 | train | heat transfer | 2026-06-22 | 2026-07-10 08:00 | 18 | 36 |
| E06 | train | mechanical | 2026-07-23 | 2026-08-17 16:00 | 25 | 60 |
| E07 | train | cooling | 2026-09-07 | 2026-09-21 01:00 | 14 | 24 |
| E08 | train | heat transfer | 2026-10-03 | 2026-10-31 13:00 | 28 | 42 |
| E09 | val | mechanical | 2026-12-13 | 2026-12-23 10:00 | 10 | 20 |
| E10 | val | heat transfer | 2027-01-02 | 2027-01-24 22:00 | 22 | 54 |
| E11 | val | cooling | 2027-02-12 | 2027-03-01 06:00 | 17 | 30 |
| E12 | test | mechanical | 2027-03-29 | 2027-04-14 15:00 | 16 | 36 |
| E13 | test | cooling | 2027-05-03 | 2027-05-14 09:00 | 11 | 24 |
| E14 | test | heat transfer | 2027-05-25 | 2027-06-21 12:00 | 27 | 48 |

E04 degrades for only 6 days, so sensor evidence cannot support a 7-day warning for it. Real failures can be quick.

## 8. Split boundaries

| Split | Dates | Days | Faults | Scored rows | Positive share |
|-------|-------|------|--------|-------------|----------------|
| Train | 2026-01-01 to 2026-11-24 | 328 | 8 | 29,064 | 37.0% |
| Validation | 2026-11-25 to 2027-03-13 | 109 | 3 | 8,824 | 44.3% |
| Test | 2027-03-14 to 2027-06-30 | 109 | 3 | 8,880 | 40.5% |

"Scored rows" exclude active-fault rows and the last 14 days of each split. Counts are before corruption and cleaning.

The test period (autumn to early winter) has a training counterpart in 2026. Training covers about 11 months.

## 9. Disturbances without faults [A]

Placed at random by the generator, with at least one of each kind in every split. Some overlap degradation periods.

| Disturbance | Count | Duration | Effect |
|-------------|-------|----------|--------|
| Heatwave | 5 | 3 to 6 days | +3 to +6 °C outdoor, ramped |
| High occupancy | 20 | 1 day | Occupancy +0.2 to +0.4 |
| Sudden cooling demand | 15 | 1 to 4 h | Demand +10 to +20% |
| Vibration spikes | 60 | 15 min to 2 h | +0.5 to +1.5 mm/s |
| Sensor bias | 10 | 2 to 12 h | One sensor offset |
| Temporary efficiency dip | 8 | 1 to 5 days | COP −5 to −12% |
| False precursor | 6 (at least 1 per split) | 5 to 15 days | `d` rises to 0.3 to 0.6, then recovers with no fault |

False precursors are the important hard case: they look like early degradation.

## 10. Data corruption [A]

Applied last, to a copy of the clean signals. Every change is written to a log. `Fault` is never altered.

| Issue | Amount |
|-------|--------|
| Missing sensor values | 0.3% of sensor cells, mostly single, a few short blocks |
| Duplicate timestamps | 40 rows, about half exact and half with slightly different values |
| Timestamp gaps | 4: two of 2 h, one of 8 h, one of 2 days (240 rows) |
| Invalid values | 30: negative power, humidity over 100, COP 0 or over 15, negative vibration, −999 |
| Frozen sensor | 6 intervals of 2 to 12 h |
| Statistical outliers | 60 single-sample spikes |

Gaps stay at least 24 h from any onset, so no onset is hidden. This is convenient compared with real data and will be stated as a limitation.

## 11. Outputs of Stage 2

| File | Content |
|------|---------|
| `data/raw/hvac_raw.csv` | The 11 columns, corrupted, never modified afterwards |
| `data/metadata/fault_events.csv` | Event ID, type, degradation start, onset, fault end, recovery end, severity, effects |
| `data/metadata/disturbances.csv` | Kind, start, end, size |
| `data/metadata/row_scenarios.csv` | Scenario class per timestamp |
| `data/metadata/corruption_log.csv` | Timestamp, column, issue, original value |
| `config/generation_config.json` | Every number in this document |

Metadata is used for checking and analysis only, never as a model input.

## 12. Acceptance checks

**At generation:** row count, schema, value ranges, 14 episodes, 3.68% fault rows, degradation and recovery visible, same seed reproduces, different seed differs.

**At Gate G2, on training data only:**
- No single raw or 24 h rolling sensor feature has ROC AUC above 0.85 for the 14-day label.
- A vibration threshold alone does not detect most faults early within the false alert budget.
- False precursors and heatwaves visibly overlap real degradation.

If a check fails, the simulator may be changed **before any model is trained**, and the change is recorded. It is never changed to improve a model's score.

## 13. Limitations

- We write both the data and the model, so results show the method works on this simulator, not on a real chiller.
- Faults are smoother and more consistent than real ones, and there are only three patterns.
- No start/stop cycles, chiller staging, shutdown, seasonal servicing or ageing.
- Air-side temperatures are used; a real chiller study would use chilled and condenser water temperatures and flows.
- The test schedule is visible in this document. It will not be used to design features or choose settings.

## 14. Questions for Gate G1

1. **False alert budget.** A notifier that ignores the sensors and re-alerts every 14 days detects 100% of faults, 50% early, at 1.08 to 1.34 false alerts per month. The approved budget of 1 per month barely excludes it. **Proposed:** tighten to 0.5 per month, and always report this no-skill notifier as a comparator.
2. **Positive share.** 37 to 44% of scored rows are positive, although only 3.7% of rows are faults. **Proposed:** accept it; it follows from 14 faults and a 14-day horizon.
3. **Schedule and split boundaries** in sections 7 and 8: approve or change.

## 15. Amendments from the final review and implementation

- E11 onset is 2027-02-24 06:00. E14 onset is 2027-06-14 12:00 with 22 days of degradation. Every onset now has its full 14-day window inside its split's scored rows.
- Added: 8 temporary capacity dips (1 to 4 days, capacity −5 to −12%).
- **Demand above capacity:** load is held at 100%, delivered cooling equals available capacity, and the shortfall (`unmet`) warms supply and indoor air.
- Seven random streams: weather, occupancy, process drift, sensors, faults, disturbances, corruption.
- Slow vibration drift σ = 0.08. Each episode has 0 to 2 partial recoveries. Recovery follows an exponential or a linear path. The repair residual lasts until the next maintenance.
- The occupancy index is limited to 0 to 1.3.
- Air temperatures are not energy-balanced with cooling output, because no airflow is simulated.


## 16. Version 2 (after the first G2 review)

Version 1 is kept unchanged (`config/generation_config_v1.json`, `data/raw/v1/`). Fault events, fault effects, seed, splits and corruption settings are the same in both. All values below are simulation assumptions.

**Efficiency and capacity dips** (8 of each, replacing the v1 placement)

| | Efficiency dip | Capacity dip |
|--|----------------|--------------|
| Duration | 1 to 6 days | 1 to 5 days |
| Size | efficiency −4 to −14% | capacity −5 to −15% |
| Build-up | 1 to 36 h | 1 to 36 h |
| Recovery | step, linear or exponential over the last 30% | same |
| Side effects | supply air 0 to +0.5 °C, vibration 0 to +0.15 mm/s | supply air +0.2 to +1.0 °C, indoor 0 to +0.5 °C, efficiency 0 to −4% |

Placement: never inside a degradation-to-recovery period (one day margin), and no two dips overlap. The first of each kind in every split also avoids the 14 days before any onset. **Limitation:** placement uses the fault schedule, so a harmless dip never coincides with real degradation.

**Supply set-point changes** (14, new): 2 to 14 days, ±0.3 to ±1.0 °C, ramp 0.5 to 4 h. Each degree higher gives 2% better efficiency, and the reverse. They may coincide with degradation, as operator actions do. Set point is not one of the output columns.

**Versioning:** `data_version` in the config names the output folder. The generator refuses to replace a raw file with different content.
