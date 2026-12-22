# V5 — fault-specific degradation simulator: implementation, evaluation and acceptance decision

**Verdict: REJECT V5. The Original submission (original data, frozen Random Forest + 39 degradation features, 7-day alert expiry) stays the submission candidate.**
V5 was implemented, validated and evaluated once on an untouched holdout. On the same 20 holdout chillers the forest trained on V5 data is not better than the submitted forest (early warning +0.022 / +0.005 in A / B, intervals cover zero), detection is not higher, and false alerts exceed the 0.5 budget in A. On its own development data V5 is harder than the Original (detection .795 / .769 against .958 / .882). Details below; every number is generated from files under `phase3/outputs_v5/`.

## A. Implementation summary

### A1. What was built (all new files; nothing existing was edited)

| Part | Path |
|---|---|
| Generator (additive wrapper over `src/generate_fleet.py`, one function replaced) | `phase3/src/v5/gen_v5.py` |
| Data (4 sets × variants A and B, 56 chillers, 18 months each) | `data/fleet_v5/` (`generation_spec.json`: parameters, seeds, generator hash) |
| Path redirect, candidate features | `v5env.py`, `features_v5.py` |
| Development out-of-fold run, alternative model | `run_dev.py`, `run_alt.py` |
| Fit on development, score validation / holdout; freeze | `fit_score.py`, `freeze.py` |
| Evaluation (shared core + V5 wrapper), metric definitions | `evaluate_core.py`, `evaluate_v5.py`, `metrics_core.py` |
| Submitted model on V5 holdout | `cross_original.py` |
| Comparison, report | `compare_v5.py`, `build_v5_report.py` |
| Checks | `data_check.py`, `leakage_checks.py`, `parity_check.py`, `security_check.py`, `protect.py`, `run_tests.py`, `cleanup.py` |
| Tests | `phase3/tests_v5/test_v5_pipeline.py` |

### A2. Why V4 improved some window metrics but lowered event-level detection

From `phase3/docs/generator_experiment_v4.md` and `phase3/outputs_v4/`: V4 changed the *population*, not only the physics. 15 % of its events were abrupt (lead 3–8 d; 13 % of events under 7 d against 4 % in the Original); none of them is warned a week ahead and only 44 % are detected at all, so detection fell from .958 to .833 (A). Cooling faults lost the long visible lead they had (early warning .82 → .57). Slow mechanical and heat-transfer ramps raised early warning for those types (+.09 to +.21) but the long ramps put degraded rows outside the 14-day label window, which at a fixed false-alert budget look like false alerts. On the holdout the alert setting chosen on out-of-fold scores transferred badly to the forest fitted on all chillers (false alerts .63 / .58 against 0.5). V5 therefore has to (1) leave the fault population alone, (2) not shorten the cooling lead, (3) choose the alert setting on a separate validation fleet scored by the forest that will be deployed.

### A3. What changed in the V5 generator, and why

The generator keeps the original event schedule, lead-time distribution (5–35 d), type mix, severities, noise, missing data, disturbances, sensors and the A/B load definitions. It changes only how a degradation unfolds inside an event (`simulate_fault_episodes_v5`):

| Item requested | Decision | Reason |
|---|---|---|
| 1 Fault-specific trajectories | **Implemented**: growth exponent of the hidden health index by type (wear 1.0–2.5, fouling 0.6–1.5, refrigerant loss 0.8–2.0; all inside the original 0.6–2.5) | Wear accelerates, fouling saturates; no trajectory the original could not produce |
| 2 Cooling precursors | **Implemented through item 8; lead unchanged** | The cooling lead is kept at the original 5–35 d. V4's shortened cooling lead is the documented reason for its cooling regression |
| 3 Mechanical degradation | **Implemented**: vibration variability and level lead (exponent 0.6–1.0), efficiency and capacity lag (1.2–2.0) | Bearing wear shows in vibration before efficiency |
| 4 Heat-transfer degradation | **Implemented**: efficiency leads (0.7–1.0), capacity, supply and indoor temperature lag (1.2–2.2) | Fouling lowers efficiency before capacity |
| 5 Sensor-specific responses | **Implemented** as the channel exponents above | One shared scalar drove every channel in the original |
| 6 Temporal feature engineering | **Tested, not adopted**: six cross-channel timing features (`v_`) | Rule fixed before results: adopt only if average precision +.005 in both variants without losing early warning or detection. Result: AP -0.0005 / +0.0012, rule failed |
| 7 Noise and operating-load realism | **Unchanged on purpose** | Healthy noise and load behaviour set the false-alert rate; changing them would change what is being compared. Healthy sensor means match the original (ratio 0.86–1.02; power differs through random equipment size) |
| 8 Severity and progression | **Implemented** as 1, 3, 4, 5; severity ranges unchanged; the state at the fault is identical to the original (no amplification) | A fault is not made easier to see at the failure; only the order in which channels move differs |
| 9 Label and horizon consistency | **Unchanged**: 14-day label, same lead distribution; label recomputed independently from the events table (0 mismatches in 541,960 rows) | |
| 10 Realistic cross-sensor relations | **Unchanged**: power, COP, load, supply and indoor temperature still follow the original physics | No new physics was justified in the time box |

No new signal, no time-to-fault or label information, and no change to the 11 raw columns (all 112 files checked).

### A4. Model and features

Frozen Phase 2 Random Forest (200 trees, depth 10, leaf 200, √features, seed 42), 53 base features + 39 degradation (`d_`) features, refitted on the 24 V5 development chillers. Compared on development data only: the original 53-feature forest, the 39-feature forest, the forest with six `v_` features (rejected by the rule), and one alternative, XGBoost with the frozen Phase 2 settings (rejected: it must beat the forest by +.01 AP; it did not):

| Alternative, development OOF, 7-day rule | AP | F1 | Detection | Early ≥7 d | False alerts |
|---|---:|---:|---:|---:|---:|
| XGBoost, A | 0.666 | 0.505 | 0.786 | 0.462 | 0.530 |
| XGBoost, B | 0.635 | 0.463 | 0.564 | 0.350 | 0.502 |

V5 model = **plus_degradation** (frozen 2026-12-22 13:38:42, before the holdout was scored).

## B. Results

Definitions are those of `phase3/docs/metrics_report.md` and are reproduced by the V5 code to the last digit (parity check: largest difference 0.0e+00 over 12 window rows and 8 alert rows per variant). A true alert is one followed by a fault onset within 14 days; early warning = alert at least 7 days before onset; false alerts are per scored chiller-month; AP of development rows is the mean of the four fold APs (pooled AP for holdout fleets). **Early warning ≥14 days is not defined under a 14-day label**: an alert raised 14 or more days ahead is by definition a false alert. The share of faults with an alert 14–30 days ahead (counted as false) is in the category table.

### B1. Development out-of-fold, final design, 7-day expiry (nested thresholds; different data per row)

| Result | Accuracy | Precision | Recall | F1 | AP | Fault detection | Early warning ≥7 d | Alert precision | False alerts / chiller-month |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original (development out-of-fold), A | 0.799 | 0.737 | 0.484 | 0.584 | 0.694 | 0.958 | 0.529 | 0.651 | 0.528 |
| original (development out-of-fold), B | 0.792 | 0.736 | 0.448 | 0.557 | 0.689 | 0.882 | 0.471 | 0.641 | 0.490 |
| v4 (development out-of-fold), A | 0.805 | 0.727 | 0.526 | 0.611 | 0.721 | 0.833 | 0.517 | 0.622 | 0.532 |
| v4 (development out-of-fold), B | 0.798 | 0.727 | 0.486 | 0.582 | 0.717 | 0.783 | 0.500 | 0.620 | 0.516 |
| v5 (development out-of-fold), A | 0.792 | 0.702 | 0.469 | 0.562 | 0.691 | 0.795 | 0.436 | 0.614 | 0.497 |
| v5 (development out-of-fold), B | 0.788 | 0.718 | 0.420 | 0.530 | 0.673 | 0.769 | 0.419 | 0.595 | 0.530 |

More metrics for the same rows:

| Result | Accuracy | Precision | Recall | Specificity | FPR | FNR | F1 | F2 | AP (pooled) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original (development out-of-fold), A | 0.799 | 0.737 | 0.484 | 0.929 | 0.071 | 0.516 | 0.584 | 0.519 | 0.692 | 0.822 |
| original (development out-of-fold), B | 0.792 | 0.736 | 0.448 | 0.934 | 0.066 | 0.552 | 0.557 | 0.486 | 0.684 | 0.820 |
| v4 (development out-of-fold), A | 0.805 | 0.727 | 0.526 | 0.919 | 0.081 | 0.474 | 0.611 | 0.557 | 0.717 | 0.834 |
| v4 (development out-of-fold), B | 0.798 | 0.727 | 0.486 | 0.926 | 0.074 | 0.514 | 0.582 | 0.520 | 0.711 | 0.828 |
| v5 (development out-of-fold), A | 0.792 | 0.702 | 0.469 | 0.921 | 0.079 | 0.531 | 0.562 | 0.502 | 0.676 | 0.812 |
| v5 (development out-of-fold), B | 0.788 | 0.718 | 0.420 | 0.935 | 0.065 | 0.580 | 0.530 | 0.458 | 0.661 | 0.798 |

Population note: Original, V4 and V5 are three different simulated datasets, so differences between rows are not paired. The only like-for-like comparison is B4.

### B2. 95 % intervals (whole-chiller resampling) for V5 and the submitted model

| Result | Accuracy | Precision | Recall | F1 | Detection | Early ≥7 d | Alert precision | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v5 (development out-of-fold), A | 0.792 [0.773, 0.816] | 0.702 [0.656, 0.751] | 0.469 [0.396, 0.555] | 0.562 [0.504, 0.621] | 0.795 [0.720, 0.874] | 0.436 [0.328, 0.557] | 0.614 [0.564, 0.667] | 0.497 [0.381, 0.611] |
| v5 (development out-of-fold), B | 0.788 [0.769, 0.812] | 0.718 [0.682, 0.754] | 0.420 [0.354, 0.496] | 0.530 [0.472, 0.591] | 0.769 [0.694, 0.857] | 0.419 [0.315, 0.540] | 0.595 [0.552, 0.642] | 0.530 [0.411, 0.654] |
| v5 holdout (rule fitted on the V5 validation fleet), A | 0.826 [0.811, 0.843] | 0.729 [0.696, 0.757] | 0.551 [0.522, 0.580] | 0.628 [0.603, 0.651] | 0.940 [0.910, 0.966] | 0.552 [0.486, 0.624] | 0.613 [0.563, 0.662] | 0.569 [0.478, 0.662] |
| v5 holdout (rule fitted on the V5 validation fleet), B | 0.821 [0.804, 0.840] | 0.733 [0.704, 0.763] | 0.513 [0.473, 0.549] | 0.603 [0.575, 0.630] | 0.907 [0.857, 0.955] | 0.492 [0.439, 0.551] | 0.626 [0.589, 0.665] | 0.502 [0.435, 0.565] |
| v5 holdout (rule from development OOF, like V4), A | 0.824 [0.808, 0.841] | 0.758 [0.728, 0.784] | 0.493 [0.462, 0.522] | 0.598 [0.572, 0.623] | 0.913 [0.875, 0.949] | 0.525 [0.452, 0.601] | 0.618 [0.571, 0.661] | 0.528 [0.458, 0.599] |
| v5 holdout (rule from development OOF, like V4), B | 0.817 [0.800, 0.836] | 0.759 [0.728, 0.790] | 0.456 [0.418, 0.491] | 0.570 [0.537, 0.598] | 0.918 [0.878, 0.956] | 0.508 [0.452, 0.566] | 0.645 [0.608, 0.686] | 0.467 [0.399, 0.530] |
| submitted (Original) model applied unchanged to the V5 holdout, A | 0.827 [0.811, 0.843] | 0.737 [0.705, 0.768] | 0.542 [0.509, 0.572] | 0.625 [0.597, 0.651] | 0.945 [0.920, 0.970] | 0.530 [0.465, 0.597] | 0.624 [0.574, 0.667] | 0.521 [0.455, 0.596] |
| submitted (Original) model applied unchanged to the V5 holdout, B | 0.819 [0.802, 0.836] | 0.730 [0.693, 0.762] | 0.508 [0.469, 0.540] | 0.599 [0.567, 0.625] | 0.940 [0.900, 0.973] | 0.486 [0.428, 0.543] | 0.620 [0.569, 0.668] | 0.508 [0.422, 0.605] |

### B3. Final holdout evaluation (20 chillers; scored once after the freeze)

| Result | Accuracy | Precision | Recall | F1 | AP | Fault detection | Early warning ≥7 d | Alert precision | False alerts / chiller-month |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 holdout (rule from development OOF), A | 0.833 | 0.720 | 0.599 | 0.654 | 0.730 | 0.906 | 0.657 | 0.592 | 0.633 |
| v4 holdout (rule from development OOF), B | 0.826 | 0.707 | 0.584 | 0.639 | 0.722 | 0.901 | 0.646 | 0.609 | 0.582 |
| original confirmation fleets (not independent: used in Phase 2), A | 0.813 | 0.734 | 0.506 | 0.599 | 0.703 | 0.922 | 0.487 | 0.642 | 0.476 |
| original confirmation fleets (not independent: used in Phase 2), B | 0.809 | 0.734 | 0.478 | 0.579 | 0.694 | 0.906 | 0.476 | 0.658 | 0.440 |
| v5 holdout (rule fitted on the V5 validation fleet), A | 0.826 | 0.729 | 0.551 | 0.628 | 0.713 | 0.940 | 0.552 | 0.613 | 0.569 |
| v5 holdout (rule fitted on the V5 validation fleet), B | 0.821 | 0.733 | 0.513 | 0.603 | 0.702 | 0.907 | 0.492 | 0.626 | 0.502 |
| v5 holdout (rule from development OOF, like V4), A | 0.824 | 0.758 | 0.493 | 0.598 | 0.713 | 0.913 | 0.525 | 0.618 | 0.528 |
| v5 holdout (rule from development OOF, like V4), B | 0.817 | 0.759 | 0.456 | 0.570 | 0.702 | 0.918 | 0.508 | 0.645 | 0.467 |
| v5 holdout, control forest (rule fitted on the V5 validation fleet), A | 0.811 | 0.706 | 0.493 | 0.581 | 0.667 | 0.831 | 0.448 | 0.659 | 0.390 |
| v5 holdout, control forest (rule fitted on the V5 validation fleet), B | 0.809 | 0.719 | 0.460 | 0.561 | 0.671 | 0.896 | 0.503 | 0.619 | 0.505 |
| submitted (Original) model applied unchanged to the V5 holdout, A | 0.827 | 0.737 | 0.542 | 0.625 | 0.715 | 0.945 | 0.530 | 0.624 | 0.521 |
| submitted (Original) model applied unchanged to the V5 holdout, B | 0.819 | 0.730 | 0.508 | 0.599 | 0.700 | 0.940 | 0.486 | 0.620 | 0.508 |
| v5 validation fleet (rule fitted on it: optimistic), A | 0.824 | 0.753 | 0.585 | 0.658 | 0.745 | 0.958 | 0.650 | 0.689 | 0.486 |
| v5 validation fleet (rule fitted on it: optimistic), B | 0.812 | 0.744 | 0.534 | 0.622 | 0.732 | 0.900 | 0.558 | 0.667 | 0.486 |

The V5 validation fleet row is where the alert setting was fitted, so it is optimistic and is not independent evidence. The Original confirmation fleets were looked at in Phase 2 and are not independent either. V4's holdout used its own population.

### B4. Same chillers, two models: V5-trained forest against the submitted forest (V5 holdout, 95 % whole-chiller intervals of the difference)

| Variant | Metric | V5 model | Submitted model | Difference [95 % interval] |
|---|---:|---:|---:|---:|
| A | fault_detection | 0.940 | 0.945 | -0.005 [-0.037, +0.027] |
| A | early_warning_ge7d | 0.552 | 0.530 | +0.022 [-0.035, +0.082] |
| A | false_alerts_per_chiller_month | 0.569 | 0.521 | +0.048 [-0.006, +0.099] |
| B | fault_detection | 0.907 | 0.940 | -0.033 [-0.071, +0.006] |
| B | early_warning_ge7d | 0.492 | 0.486 | +0.005 [-0.051, +0.063] |
| B | false_alerts_per_chiller_month | 0.502 | 0.508 | -0.006 [-0.064, +0.051] |

All six intervals include zero: V5 training data gives no measurable gain, and the submitted model already generalises to V5 data (detection .945 / .940, early warning .530 / .486).

### B5. Confusion matrices (final design, alert threshold, 7-day rule; all other matrices in `phase3/outputs_v5/metrics/confusion_matrices.csv`)

| Set | Variant | Chillers | Scored rows | Positive / negative | TP | FP | FN | TN | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | A | 24 | 529,421 | 150,500 / 378,921 (28.4% positive) | 70,573 | 29,929 | 79,927 | 348,992 | 0.409–0.477 |
| dev | B | 24 | 529,421 | 150,500 / 378,921 (28.4% positive) | 63,217 | 24,812 | 87,283 | 354,109 | 0.469–0.495 |
| holdout development oof | A | 20 | 913,828 | 242,596 / 671,232 (26.5% positive) | 119,639 | 38,225 | 122,957 | 633,007 | 0.477–0.477 |
| holdout development oof | B | 20 | 913,828 | 242,596 / 671,232 (26.5% positive) | 110,580 | 35,159 | 132,016 | 636,073 | 0.495–0.495 |
| holdout validation | A | 20 | 913,828 | 242,596 / 671,232 (26.5% positive) | 133,672 | 49,754 | 108,924 | 621,478 | 0.444–0.444 |
| holdout validation | B | 20 | 913,828 | 242,596 / 671,232 (26.5% positive) | 124,338 | 45,260 | 118,258 | 625,972 | 0.464–0.464 |
| validation | A | 12 | 547,056 | 158,153 / 388,903 (28.9% positive) | 92,508 | 30,410 | 65,645 | 358,493 | 0.444–0.444 |
| validation | B | 12 | 547,056 | 158,153 / 388,903 (28.9% positive) | 84,500 | 29,005 | 73,653 | 359,898 | 0.464–0.464 |

Window level: one 15-minute row is a unit; prevalence is the share of rows with a fault onset in the next 14 days. TP + FP + FN + TN equals the scored rows in every one of the 150 matrices.

### B6. Fault categories (detected / warned ≥7 d, 7-day rule, final design)

| Result | Mechanical | Heat transfer | Cooling | All |
|---|---:|---:|---:|---:|
| original development OOF, A | 0.927 / 0.415 (n=41) | 0.974 / 0.342 (n=38) | 0.975 / 0.825 (n=40) | 0.958 / 0.529 (n=119) |
| original development OOF, B | 0.854 / 0.390 (n=41) | 0.789 / 0.237 (n=38) | 1.000 / 0.775 (n=40) | 0.882 / 0.471 (n=119) |
| v4 development OOF, A | 0.824 / 0.500 (n=34) | 0.738 / 0.476 (n=42) | 0.932 / 0.568 (n=44) | 0.833 / 0.517 (n=120) |
| v4 development OOF, B | 0.794 / 0.500 (n=34) | 0.667 / 0.452 (n=42) | 0.886 / 0.545 (n=44) | 0.783 / 0.500 (n=120) |
| v5 development OOF, A | 0.949 / 0.564 (n=39) | 0.649 / 0.324 (n=37) | 0.780 / 0.415 (n=41) | 0.795 / 0.436 (n=117) |
| v5 development OOF, B | 0.923 / 0.590 (n=39) | 0.622 / 0.270 (n=37) | 0.756 / 0.390 (n=41) | 0.769 / 0.419 (n=117) |
| v4 v4 holdout, A | 0.922 / 0.734 (n=64) | 0.833 / 0.617 (n=60) | 0.965 / 0.614 (n=57) | 0.906 / 0.657 (n=181) |
| v4 v4 holdout, B | 0.906 / 0.734 (n=64) | 0.850 / 0.583 (n=60) | 0.947 / 0.614 (n=57) | 0.901 / 0.646 (n=181) |
| v5 holdout (validation rule), A | 1.000 / 0.607 (n=61) | 0.867 / 0.350 (n=60) | 0.952 / 0.694 (n=62) | 0.940 / 0.552 (n=183) |
| v5 holdout (validation rule), B | 0.984 / 0.590 (n=61) | 0.817 / 0.333 (n=60) | 0.919 / 0.548 (n=62) | 0.907 / 0.492 (n=183) |
| submitted model on V5 holdout, A | 0.984 / 0.656 (n=61) | 0.917 / 0.350 (n=60) | 0.935 / 0.581 (n=62) | 0.945 / 0.530 (n=183) |
| submitted model on V5 holdout, B | 0.984 / 0.623 (n=61) | 0.867 / 0.317 (n=60) | 0.968 / 0.516 (n=62) | 0.940 / 0.486 (n=183) |

Row-level metrics by fault category are NOT AVAILABLE: a positive row carries no category (the label is binary). Event-level numbers above are by category.

V5 changes the pattern, not only the level. Mechanical improves (leading vibration channels), heat transfer and cooling fall: their dominant channels (supply and indoor temperature, capacity) now lag, while the leading efficiency channel has a small coefficient (cooling 4–10 %), so little remains above noise early in the ramp.

### B7. Regular and irregular schedules (V5 holdout, validation rule)

| Variant | Schedule | Chillers | Faults | Detection | Early ≥7 d | Alert precision | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | all | 20 | 183 | 0.940 | 0.552 [0.486, 0.624] | 0.613 | 0.569 |
| A | irregular schedule | 8 | 62 | 0.968 | 0.532 [0.411, 0.673] | 0.575 | 0.567 |
| A | regular schedule | 12 | 121 | 0.926 | 0.562 [0.484, 0.636] | 0.635 | 0.571 |
| B | all | 20 | 183 | 0.907 | 0.492 [0.439, 0.551] | 0.626 | 0.502 |
| B | irregular schedule | 8 | 62 | 0.935 | 0.500 [0.397, 0.630] | 0.577 | 0.527 |
| B | regular schedule | 12 | 121 | 0.893 | 0.488 [0.420, 0.556] | 0.655 | 0.485 |

### B8. Targets set for V5 (scorecard; the Original dev-OOF value is the reference for "improved")

| Result | Accuracy > .80 | Precision > .75 | F1 > .60 | Detection (A > .95, B > .85) | Early ≥7 d vs Original | AP vs Original | False alerts ≤ .5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v5 development OOF, A | 0.792 (not met) | 0.702 (not met) | 0.562 (not met) | 0.795 (not met, target > 0.95) | 0.436 vs 0.529 (not improved) | 0.691 vs 0.694 (worse) | 0.497 (met) |
| v5 development OOF, B | 0.788 (not met) | 0.718 (not met) | 0.530 (not met) | 0.769 (not met, target > 0.85) | 0.419 vs 0.471 (not improved) | 0.673 vs 0.689 (worse) | 0.530 (not met) |
| v5 holdout (rule fitted on the V5 validation fleet), A | 0.826 (met) | 0.729 (not met) | 0.628 (met) | 0.940 (not met, target > 0.95) | 0.552 vs 0.529 (improved) | 0.713 vs 0.694 (not worse) | 0.569 (not met) |
| v5 holdout (rule from development OOF, like V4), A | 0.824 (met) | 0.758 (met) | 0.598 (not met) | 0.913 (not met, target > 0.95) | 0.525 vs 0.529 (not improved) | 0.713 vs 0.694 (not worse) | 0.528 (not met) |
| v5 holdout (rule fitted on the V5 validation fleet), B | 0.821 (met) | 0.733 (not met) | 0.603 (met) | 0.907 (met, target > 0.85) | 0.492 vs 0.471 (improved) | 0.702 vs 0.689 (not worse) | 0.502 (not met) |
| v5 holdout (rule from development OOF, like V4), B | 0.817 (met) | 0.759 (met) | 0.570 (not met) | 0.918 (met, target > 0.85) | 0.508 vs 0.471 (improved) | 0.702 vs 0.689 (not worse) | 0.467 (met) |

Holdout rows compare a different population with the Original reference, so "improved" there is not evidence; B4 is. No target is met together with the false-alert budget on the holdout in variant A.

## C. Validation

**Tests** (each suite in its own pytest process, run after the cleanup, nothing deselected):

| Suite | Result | Failed tests |
|---|---:|---:|
| repository tests (Phase 1 and 2) | 1 failed, 104 passed in 39.82s | tests/test_environment.py::test_keras_lstm_fit_save_load |
| Phase 3 tests | 26 passed in 18.18s | none |
| V5 tests | 19 passed in 3.36s | none |
| experiment training smoke scripts (run as scripts) | 3 of 3 scripts ran without error | none |

The failing repository test is the TensorFlow LSTM import, blocked by the machine's Windows Application Control policy (an environment limit, unrelated to the project code; the policy was not changed). Skipped tests are listed in `test_results.json`.

**Leakage and integrity** (`phase3/outputs_v5/leakage_report.json`): causality of the model features under replacement of all later rows: passed; single-feature label proxy: passed (max single-feature AUC 0.928 (h_days_since_repair); `h_days_since_repair` is a repair-history feature the model does not use); label recomputation: passed; split hygiene (chiller sets disjoint, seeds unique, fold groups disjoint, 14-day purge): passed; duplicate rows across chillers and sets: passed; freeze before holdout scoring: passed; sealed data: passed (the 258 sealed files are recorded by name, size and modification time only; their bytes were never read).

**Data integrity** (`phase3/outputs_v5/data_check.json`): 112 raw files, unexpected columns: 0; 56 chillers; seed duplicates 0; collisions with Original or V4 seeds: 0.

**Security** (`phase3/outputs_v5/security_report.json`): credential patterns in 1012 text files: 0 findings (values never printed); environment files: 0; network libraries imported: 0; confidential or secret-looking files tracked by git: 0; review archive entries naming sealed data: 0. 18 calls flagged for review, all in earlier code and none changed: fixed-argument `subprocess` calls (PDF build, seal scripts with `shell=True` and a constant `attrib +R`, process listing), `__import__("json")`, and V4's `exec` of a patched copy of the project's own simulator function. Forests and caches are loaded with `joblib` (45 calls); they are the project's own artefacts, and the V5 holdout stage verifies the forests' SHA-256 against the freeze file before loading. V5 command-line inputs accept only `A`/`B` and fixed stage names (no path is built from other input). Dependencies are pinned (13 direct, 139-line lock file). **Known-vulnerability check of the pinned versions: NOT RUN** (needs an online database; nothing is sent from this machine).

**Protected files** (`phase3/src/v5/protect.py`, inventory taken before the first V5 file): V5 inventory (5,595 files, taken before any V5 file existed): {'protected': 5595, 'changed': 1, 'removed': 45, 'removed_unauthorised': 0, 'new_outside_v5': 0, 'append_only_registries_extended': ['phase3/registry/experiments.jsonl', 'phase3/registry/decisions.jsonl', 'phase3/registry/ai_activity.jsonl']}. The single changed file is phase3/tests/test_phase3_core.py (one test now accepts only the removals listed in the owner-authorised cleanup log); all 45 removed inventoried files are in that log; the three registry files only grew. Phase 3 baseline snapshot: {'changed': 0, 'removed': 27, 'new': 1608} (the 27 removed files are all in the cleanup log). Phase 1 integrity check: verified 162 protected files | changed 0 | removed 0. git: no tracked file differs from the last commit; nothing was committed or pushed.

**Holdout status**: the 20 holdout chillers were scored once, by forests hashed in the freeze file, with alert settings fixed before scoring; nothing was tuned after seeing them and the generator was not regenerated after development results were read (decision D20). The sealed final-test sets were not opened.

**Limits**: all data are simulated by one generator family, so "independent" means independent chillers and seeds, not an independent source of truth; Original and V5 differ in population, so only B4 is like for like; the validation-fleet alert setting was fitted on 12 chillers; AP/AUC intervals use hourly subsampling (150 resamples); no vulnerability database was queried.

## D. Repository cleanup

Removed (58 items, 3.67 GB; full list with sizes and reasons: `phase3/outputs_v5/cleanup/proposed_deletions.csv`, every removed file path: `deleted_files.txt`):

| Path | Kind | MB | Reason |
|---|---:|---:|---:|
| experiments/evaluation/__pycache__/ | directory | 0.1 | Python byte-code cache, rebuilt automatically |
| experiments/registry/__pycache__/ | directory | 0.0 | Python byte-code cache, rebuilt automatically |
| experiments/training/__pycache__/ | directory | 0.0 | Python byte-code cache, rebuilt automatically |
| phase3/src/__pycache__/ | directory | 0.3 | Python byte-code cache, rebuilt automatically |
| phase3/src/v4/__pycache__/ | directory | 0.0 | Python byte-code cache, rebuilt automatically |
| phase3/src/v5/__pycache__/ | directory | 0.1 | Python byte-code cache, rebuilt automatically |
| phase3/tests/__pycache__/ | directory | 0.0 | Python byte-code cache, rebuilt automatically |
| phase3/tests_v5/__pycache__/ | directory | 0.1 | Python byte-code cache, rebuilt automatically |
| src/__pycache__/ | directory | 0.2 | Python byte-code cache, rebuilt automatically |
| src/phase2/__pycache__/ | directory | 0.1 | Python byte-code cache, rebuilt automatically |
| tests/__pycache__/ | directory | 0.3 | Python byte-code cache, rebuilt automatically |
| .pytest_cache/ | directory | 0.0 | pytest cache, rebuilt automatically |
| phase3/outputs/cache/norm_ew_A.joblib | file | 104.1 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_ew_B.joblib | file | 104.3 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_freeze_A.joblib | file | 104.2 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_freeze_B.joblib | file | 104.3 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_lag42_A.joblib | file | 96.6 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_lag42_B.joblib | file | 96.7 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_lag7_A.joblib | file | 103.9 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_lag7_B.joblib | file | 104.0 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_refit_A.joblib | file | 108.7 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_refit_B.joblib | file | 108.8 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w14_A.joblib | file | 105.0 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w14_B.joblib | file | 105.2 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w30_A.joblib | file | 102.3 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w30_B.joblib | file | 102.5 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w7_A.joblib | file | 104.6 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/norm_w7_B.joblib | file | 104.8 | feature cache of the rejected P06b normalisation experiment; only p06b_norm.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/physics_A.joblib | file | 176.6 | feature cache of the rejected P07b physics experiment; only p07b_physics.py writes and reads it, which stays and rebuilds it |
| phase3/outputs/cache/physics_B.joblib | file | 176.5 | feature cache of the rejected P07b physics experiment; only p07b_physics.py writes and reads it, which stays and rebuilds it |
| outputs/exp/cache/clean_development_A_P1.joblib | file | 19.1 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/clean_development_A_P2.joblib | file | 19.1 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/clean_development_A_P3.joblib | file | 19.6 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/clean_development_A_P4.joblib | file | 19.6 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P1_0.joblib | file | 93.0 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P1_1.joblib | file | 100.2 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P1_2.joblib | file | 107.4 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P1_3.joblib | file | 115.1 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P2_0.joblib | file | 93.0 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P2_1.joblib | file | 100.2 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P2_2.joblib | file | 107.4 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P2_3.joblib | file | 115.1 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P3_0.joblib | file | 93.2 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P3_1.joblib | file | 100.5 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P3_2.joblib | file | 107.7 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P3_3.joblib | file | 115.5 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P4_0.joblib | file | 93.2 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P4_1.joblib | file | 100.5 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P4_2.joblib | file | 107.7 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/cache/fold_development_A_P4_3.joblib | file | 115.5 | Phase 2 cache of cleaning methods P1-P4 (the submission uses P0); rebuilt by fleet.load_set when an experiment asks for them |
| outputs/exp/after_models.sh | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/after_s4.sh | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/chain_B.sh | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/chain_B2.sh | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/run_stream.sh | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/check_ap.py | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| outputs/exp/hazard.py | file | 0.0 | one-off Phase 2 run chain or diagnostic in outputs/exp; referenced by no code, test or document |
| phase3/outputs_v4/x/ | directory | 0.0 | empty folder created by an earlier run |

Kept although they look unused or redundant (purpose or dependants not certain, or part of Original / V4 / the audit trail): `dist/hvac_fault_prediction_review.zip` (the distribution package of the Original submission); `outputs/exp/superseded/`, `experiments/registry/superseded/`, `outputs/exp/logs/`, `outputs/exp/rehearsal/` (cited by `docs/improvement/`); `phase3/outputs/queue/`, `phase3/outputs/logs/` (state used by `runqueue.py`); `phase3/src/p01…p32` experiment scripts and `phase3/outputs/oof/` (the registry's evidence); V4 data, code, outputs and caches; the caches of the Original development and confirmation fleets (they make the Original reproduction fast); the original notebooks; `ML_assignement_v2.docx` (confidential, ignored by git). Original, V4 and the P33/P34 registry entries are byte-identical, except that the empty stray folder `phase3/outputs_v4/x/` was removed (registry files only grew by the appended P35 and D20–D22 lines). One baseline test, `phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed`, was updated so that it accepts only removals listed in `outputs_v5/cleanup/deleted_files.txt`.

## E. Reproduction

```
python phase3/src/v5/gen_v5.py                                  # data/fleet_v5 (about 5 minutes)
python phase3/src/v5/data_check.py
python phase3/src/v5/run_dev.py A                               # development out-of-fold, also B
python phase3/src/v5/evaluate_v5.py dev A                       # also B
python phase3/src/v5/run_alt.py A                               # alternative model, also B
python phase3/src/v5/fit_score.py validation A                  # fit on development, score validation, save forests; also B
python phase3/src/v5/evaluate_v5.py fleets validation A        # also B
python phase3/src/v5/freeze.py                                  # decision rule, hashes, alert settings; refuses to run twice
python phase3/src/v5/fit_score.py holdout A                     # only after the freeze; also B
python phase3/src/v5/evaluate_v5.py fleets holdout A            # also B
python phase3/src/v5/cross_original.py A                        # submitted model on the V5 holdout; also B
python phase3/src/v5/parity_check.py
python phase3/src/v5/leakage_checks.py
python phase3/src/v5/security_check.py
python phase3/src/v5/compare_v5.py
python phase3/src/v5/run_tests.py
python phase3/src/v5/build_v5_report.py
```
Run the three pytest groups separately: `python -m pytest tests`, `python -m pytest phase3/tests`, `python -m pytest phase3/tests_v5`.
After deleting the V5 `cache*` folders the same commands rebuild them (slower).

## F. Final verdict

**REJECT V5; retain the Original as the submission candidate.**

* Same chillers, two models (B4): the V5-trained forest gains nothing over the submitted forest. Early warning +0.022 and +0.005, detection -0.005 and -0.033, false alerts +0.048 and -0.006 (A and B), all intervals include zero.
* On its own development data V5 is harder than the Original: detection .795 / .769 (Original .958 / .882), early warning .436 / .419 (.529 / .471), alert precision .614 / .595 (.651 / .641). Mechanical faults improve, heat-transfer and cooling faults get worse; this is a property of the channel ordering, not a modelling failure.
* On the holdout the false-alert budget is exceeded in A under both alert settings (.569 and .528), precision stays below .75 under the V5 protocol, and detection is below .95 in A. The targets accuracy > .80 and F1 > .60 are met on the holdout, but the Original submitted model reaches nearly the same values on the same chillers (accuracy .827 / .819, F1 .625 / .599, against V5 .826 / .821 and .628 / .603), and V5 false alerts in B are .502 (validation rule) and .467 (development rule).
* The extra features and the alternative model failed their pre-declared rules; no model gain exists to adopt.
* Not INCONCLUSIVE: the holdout was scored validly and once. What it cannot show is that the simulator resembles real chillers; nothing here changes that for the Original either.
