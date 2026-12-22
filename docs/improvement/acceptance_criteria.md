# Acceptance criteria and verdicts

Criteria fixed in `plan.md` section 9 before the development, stress and test data were generated; thresholds applied with no tolerance. A model has a *meaningful advantage* only if ALL hold on development AND on the sealed primary test.

1. AP lift >= 0.15.
2. 90 % chiller-bootstrap interval of AP(model) - AP(best simple rule) entirely above 0.
3. At <= 0.5 false alerts per chiller-month (scored time), warns >= 7 days early for more faults than the best simple rule and for >= 50 % of faults. A model that raises no alert fails.
4. Beats the best simple rule in >= 3 of 4 development folds and on the pilot replicate.
5. Stress-set lift >= 50 % of the development lift.
6. Leakage tests pass, and calibrated Brier <= constant-prevalence Brier.

**About the benchmark.** The plan says the best simple rule is the one with the highest development AP but does not list which rules count; the days-since-last-fault rule appears in it only as a test of hypothesis H5. Both comparisons are therefore shown in full. Neither replaces the other.
**Sealed tests.** Operating points are frozen from development, so the realised false-alert rate can exceed 0.5; that fails criterion 3. The irregular-schedule set is a secondary robustness test proposed after development results and does not replace the primary test.

## Variant A — Benchmark 1: simple sensor-based rules (this report's reading of the registered criteria)

Rule: Rule: vibration.

### Development

| Model | 1 lift | 2 interval | 3 early warning | 4 folds+pilot | 5 stress | 6 calibration | Fold wins | AP difference [90 % CI] | Early share | FA/chiller-month |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.144 [+0.106, +0.180] | 34% (rule 15%) | 0.48 |
| Random Forest | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.196 [+0.153, +0.238] | 42% (rule 15%) | 0.47 |
| XGBoost | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.169 [+0.130, +0.205] | 29% (rule 15%) | 0.46 |
| LSTM | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.108 [+0.083, +0.135] | 24% (rule 15%) | 0.45 |
| RF + days since last fault | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.362 [+0.322, +0.401] | 45% (rule 15%) | 0.51 |

### Sealed primary test (regular schedule)

Not evaluated: the set is sealed.

### Sealed secondary test (irregular schedule)

Not evaluated: the set is sealed.

## Variant A — Benchmark 2: days-since-last-fault diagnostic (additional benchmark, decided after seeing development results)

Rule: Rule: days since last fault.

### Development

| Model | 1 lift | 2 interval | 3 early warning | 4 folds+pilot | 5 stress | 6 calibration | Fold wins | AP difference [90 % CI] | Early share | FA/chiller-month |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.168 [-0.205, -0.133] | 34% (rule 33%) | 0.48 |
| Random Forest | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.115 [-0.154, -0.077] | 42% (rule 33%) | 0.47 |
| XGBoost | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.144 [-0.182, -0.104] | 29% (rule 33%) | 0.46 |
| LSTM | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.209 [-0.241, -0.174] | 24% (rule 33%) | 0.45 |
| RF + days since last fault | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.050 [+0.031, +0.070] | 45% (rule 33%) | 0.51 |

### Sealed primary test (regular schedule)

Not evaluated: the set is sealed.

### Sealed secondary test (irregular schedule)

Not evaluated: the set is sealed.

## Variant A — stress lift compared with the pilot replicate (reported separately; development is the primary reference)

| Model | Stress lift | Pilot lift | Stress / pilot |
|---|---|---|---|
| Logistic regression | 0.202 | 0.319 | 63% |
| Random Forest | 0.273 | 0.408 | 67% |
| XGBoost | 0.284 | 0.376 | 76% |
| LSTM | 0.158 | 0.303 | 52% |
| RF + days since last fault | 0.527 | 0.536 | 98% |

## Variant B — Benchmark 1: simple sensor-based rules (this report's reading of the registered criteria)

Rule: Rule: vibration.

### Development

| Model | 1 lift | 2 interval | 3 early warning | 4 folds+pilot | 5 stress | 6 calibration | Fold wins | AP difference [90 % CI] | Early share | FA/chiller-month |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.147 [+0.109, +0.183] | 39% (rule 15%) | 0.52 |
| Random Forest | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.190 [+0.149, +0.232] | 30% (rule 15%) | 0.43 |
| XGBoost | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.168 [+0.127, +0.206] | 26% (rule 15%) | 0.46 |
| LSTM | pass | pass | **fail** | pass | **fail** | pass | 4/4 | +0.117 [+0.091, +0.143] | 27% (rule 15%) | 0.52 |
| RF + days since last fault | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.362 [+0.323, +0.401] | 45% (rule 15%) | 0.51 |

### Sealed primary test (regular schedule)

Not evaluated: the set is sealed.

### Sealed secondary test (irregular schedule)

Not evaluated: the set is sealed.

## Variant B — Benchmark 2: days-since-last-fault diagnostic (additional benchmark, decided after seeing development results)

Rule: Rule: days since last fault.

### Development

| Model | 1 lift | 2 interval | 3 early warning | 4 folds+pilot | 5 stress | 6 calibration | Fold wins | AP difference [90 % CI] | Early share | FA/chiller-month |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.165 [-0.202, -0.130] | 39% (rule 33%) | 0.52 |
| Random Forest | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.121 [-0.161, -0.080] | 30% (rule 33%) | 0.43 |
| XGBoost | pass | **fail** | **fail** | **fail** | pass | pass | 0/4 | -0.144 [-0.186, -0.103] | 26% (rule 33%) | 0.46 |
| LSTM | pass | **fail** | **fail** | **fail** | **fail** | pass | 0/4 | -0.200 [-0.232, -0.165] | 27% (rule 33%) | 0.52 |
| RF + days since last fault | pass | pass | **fail** | pass | pass | pass | 4/4 | +0.050 [+0.030, +0.071] | 45% (rule 33%) | 0.51 |

### Sealed primary test (regular schedule)

Not evaluated: the set is sealed.

### Sealed secondary test (irregular schedule)

Not evaluated: the set is sealed.

## Variant B — stress lift compared with the pilot replicate (reported separately; development is the primary reference)

| Model | Stress lift | Pilot lift | Stress / pilot |
|---|---|---|---|
| Logistic regression | 0.208 | 0.319 | 65% |
| Random Forest | 0.275 | 0.403 | 68% |
| XGBoost | 0.249 | 0.382 | 65% |
| LSTM | 0.137 | 0.294 | 47% |
| RF + days since last fault | 0.526 | 0.536 | 98% |

Criterion 6 also requires the leakage tests: see `leakage_audit.md` and the test run recorded in `handover.md`.
