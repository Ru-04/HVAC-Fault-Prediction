# Final-test report: frozen Original candidate (SEALED final_test and final_test_irregular)

## Original A

### Results on the final-test fleets (frozen model, frozen alert rule)

| Group | Chillers | Eligible faults | Accuracy | Precision | Recall | F1 | Average precision | PR-AUC (trapezoid) | ROC-AUC | Brier (base-rate guess) |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 16 | 144 | 0.825 [0.809, 0.842] | 0.709 [0.668, 0.750] | 0.554 [0.513, 0.599] | 0.622 [0.587, 0.659] | 0.703 [0.655, 0.740] | 0.703 [0.662, 0.737] | 0.839 [0.814, 0.856] | 0.132 [0.124, 0.140] (0.193) |
| regular schedule | 8 | 80 | 0.829 [0.816, 0.842] | 0.769 [0.724, 0.814] | 0.594 [0.544, 0.646] | 0.670 [0.637, 0.705] | 0.767 [0.734, 0.796] | 0.767 [0.740, 0.792] | 0.872 [0.855, 0.887] | 0.131 [0.126, 0.138] (0.207) |
| irregular schedule | 8 | 64 | 0.820 [0.795, 0.853] | 0.634 [0.599, 0.674] | 0.503 [0.454, 0.565] | 0.561 [0.527, 0.597] | 0.627 [0.596, 0.661] | 0.627 [0.593, 0.666] | 0.798 [0.780, 0.824] | 0.134 [0.116, 0.147] (0.176) |

Positive-label share (no-skill average precision): all 0.260, regular schedule 0.293, irregular schedule 0.228.

| Group | Eligible faults | Detected (n, %) | Warned >= 7 d (n, %) | Mean lead (d) | Median lead (d) | Alert precision (event level) | False alerts / chiller-month | Time in alert |
|---|---|---|---|---|---|---|---|---|
| all | 144 | 133 (92.4 %) [88.8, 95.6] | 79 (54.9 %) [46.5, 63.2] | 7.63 [7.07, 8.19] | 7.84 [7.02, 8.77] | 0.599 [0.557, 0.644] | 0.565 [0.487, 0.650] | 0.262 [0.241, 0.282] |
| regular schedule | 80 | 77 (96.2 %) [92.3, 98.8] | 50 (62.5 %) [52.5, 71.6] | 7.97 [7.30, 8.59] | 8.44 [7.49, 9.59] | 0.653 [0.601, 0.703] | 0.536 [0.424, 0.670] | 0.286 [0.259, 0.311] |
| irregular schedule | 64 | 56 (87.5 %) [83.6, 91.2] | 29 (45.3 %) [36.2, 55.8] | 7.16 [6.45, 8.23] | 7.02 [6.21, 8.42] | 0.534 [0.497, 0.576] | 0.595 [0.502, 0.696] | 0.239 [0.213, 0.258] |

### Distribution of the first warning before onset (non-overlapping intervals; share of all eligible faults)

| Group | Eligible | 0 to 3 d | 3 to 7 d | 7 to 14 d | Not detected | Lead min / Q1 / median / Q3 / max (d) |
|---|---|---|---|---|---|---|
| all | 144 | 17 (11.8 %) | 37 (25.7 %) | 79 (54.9 %) | 11 (7.6 %) | 0.2 / 4.8 / 7.8 / 10.4 / 13.7 |
| regular schedule | 80 | 10 (12.5 %) | 17 (21.2 %) | 50 (62.5 %) | 3 (3.8 %) | 0.2 / 5.6 / 8.4 / 10.9 / 13.7 |
| irregular schedule | 64 | 7 (10.9 %) | 20 (31.2 %) | 29 (45.3 %) | 8 (12.5 %) | 0.3 / 4.3 / 7.0 / 9.8 / 13.5 |

Lead is the time from the first true alert to the onset, so 'warned 7 to 14 days ahead' means a measured lead, not the 14-day label horizon. Day-by-day histogram: `phase3/outputs_submission/sealed/report/lead_histogram_A.csv`; by fault type: `phase3/outputs_submission/sealed/report/by_fault_type_A.csv`.

### Comparison with development and confirmation results (point estimates; development interval in brackets)

**Final test, regular schedule** against development out-of-fold and confirmation: regular schedule.

| Metric | Final test | development out-of-fold | confirmation: regular schedule | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.829 | 0.799 | 0.812 | +0.030 | not worse |
| Precision | 0.769 | 0.737 | 0.756 | +0.032 | not worse |
| Recall | 0.594 | 0.484 | 0.513 | +0.110 | not worse |
| F1 | 0.670 | 0.584 | 0.611 | +0.086 | not worse |
| Average precision | 0.767 | 0.692 | 0.720 | +0.074 | not worse |
| PR-AUC (trapezoid) | 0.767 | 0.692 | 0.720 | +0.074 | not worse |
| ROC-AUC | 0.872 | 0.822 | 0.848 | +0.050 | not worse |
| Brier score | 0.131 | 0.148 | 0.140 | -0.017 | not worse |
| Fault detection | 0.963 | 0.958 | 0.938 | +0.005 | not worse |
| Warned >= 7 d ahead | 0.625 | 0.529 | 0.493 | +0.096 | not worse |
| Alert precision (event level) | 0.653 | 0.651 | 0.672 | +0.002 | not worse |
| False alerts / chiller-month | 0.536 | 0.528 | 0.441 | +0.008 | worse, within the development interval |
| Mean / median lead (d) | 7.97 / 8.44 | 7.05 / 7.47 | 7.08 / 7.20 | | |

**Final test, irregular schedule** against development out-of-fold and confirmation: irregular schedule.

| Metric | Final test | development out-of-fold | confirmation: irregular schedule | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.820 | 0.799 | 0.845 | +0.022 | not worse |
| Precision | 0.634 | 0.737 | 0.623 | -0.104 | WORSE than the development interval |
| Recall | 0.503 | 0.484 | 0.567 | +0.019 | not worse |
| F1 | 0.561 | 0.584 | 0.594 | -0.023 | worse, within the development interval |
| Average precision | 0.627 | 0.692 | 0.657 | -0.066 | WORSE than the development interval |
| PR-AUC (trapezoid) | 0.627 | 0.692 | 0.657 | -0.066 | WORSE than the development interval |
| ROC-AUC | 0.798 | 0.822 | 0.845 | -0.024 | WORSE than the development interval |
| Brier score | 0.134 | 0.148 | 0.117 | -0.014 | not worse |
| Fault detection | 0.875 | 0.958 | 0.947 | -0.083 | WORSE than the development interval |
| Warned >= 7 d ahead | 0.453 | 0.529 | 0.561 | -0.076 | worse, within the development interval |
| Alert precision (event level) | 0.534 | 0.651 | 0.521 | -0.117 | WORSE than the development interval |
| False alerts / chiller-month | 0.595 | 0.528 | 0.645 | +0.066 | worse, within the development interval |
| Mean / median lead (d) | 7.16 / 7.02 | 7.05 / 7.47 | 7.67 / 7.81 | | |

**Final test, both sets pooled** against development out-of-fold and confirmation fleets (all).

| Metric | Final test | development out-of-fold | confirmation fleets (all) | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.825 | 0.799 | 0.813 | +0.026 | not worse |
| Precision | 0.709 | 0.737 | 0.734 | -0.029 | worse, within the development interval |
| Recall | 0.554 | 0.484 | 0.506 | +0.070 | not worse |
| F1 | 0.622 | 0.584 | 0.599 | +0.038 | not worse |
| Average precision | 0.703 | 0.692 | 0.703 | +0.011 | not worse |
| PR-AUC (trapezoid) | 0.703 | 0.692 | 0.703 | +0.011 | not worse |
| ROC-AUC | 0.839 | 0.822 | 0.839 | +0.017 | not worse |
| Brier score | 0.132 | 0.148 | 0.138 | -0.016 | not worse |
| Fault detection | 0.924 | 0.958 | 0.922 | -0.034 | WORSE than the development interval |
| Warned >= 7 d ahead | 0.549 | 0.529 | 0.487 | +0.019 | not worse |
| Alert precision (event level) | 0.599 | 0.651 | 0.642 | -0.052 | WORSE than the development interval |
| False alerts / chiller-month | 0.565 | 0.528 | 0.476 | +0.037 | worse, within the development interval |
| Mean / median lead (d) | 7.63 / 7.84 | 7.05 / 7.47 | 7.09 / 7.16 | | |

## Original B

### Results on the final-test fleets (frozen model, frozen alert rule)

| Group | Chillers | Eligible faults | Accuracy | Precision | Recall | F1 | Average precision | PR-AUC (trapezoid) | ROC-AUC | Brier (base-rate guess) |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 16 | 144 | 0.823 [0.808, 0.839] | 0.715 [0.676, 0.758] | 0.529 [0.486, 0.577] | 0.608 [0.574, 0.644] | 0.695 [0.647, 0.733] | 0.695 [0.648, 0.734] | 0.831 [0.804, 0.850] | 0.135 [0.126, 0.143] (0.193) |
| regular schedule | 8 | 80 | 0.823 [0.809, 0.838] | 0.770 [0.723, 0.822] | 0.565 [0.506, 0.634] | 0.652 [0.611, 0.694] | 0.755 [0.718, 0.782] | 0.755 [0.715, 0.784] | 0.864 [0.848, 0.879] | 0.134 [0.128, 0.141] (0.207) |
| irregular schedule | 8 | 64 | 0.822 [0.797, 0.851] | 0.646 [0.606, 0.690] | 0.483 [0.440, 0.537] | 0.553 [0.528, 0.581] | 0.623 [0.590, 0.652] | 0.623 [0.581, 0.658] | 0.789 [0.772, 0.817] | 0.135 [0.121, 0.148] (0.176) |

Positive-label share (no-skill average precision): all 0.260, regular schedule 0.293, irregular schedule 0.228.

| Group | Eligible faults | Detected (n, %) | Warned >= 7 d (n, %) | Mean lead (d) | Median lead (d) | Alert precision (event level) | False alerts / chiller-month | Time in alert |
|---|---|---|---|---|---|---|---|---|
| all | 144 | 129 (89.6 %) [85.3, 94.2] | 79 (54.9 %) [46.0, 63.8] | 7.75 [7.17, 8.31] | 7.89 [7.06, 8.68] | 0.616 [0.560, 0.676] | 0.510 [0.397, 0.613] | 0.245 [0.222, 0.267] |
| regular schedule | 80 | 74 (92.5 %) [86.4, 97.6] | 52 (65.0 %) [55.7, 72.5] | 8.24 [7.90, 8.62] | 8.59 [7.91, 9.66] | 0.683 [0.623, 0.760] | 0.456 [0.293, 0.607] | 0.268 [0.236, 0.296] |
| irregular schedule | 64 | 55 (85.9 %) [80.3, 92.2] | 27 (42.2 %) [34.2, 54.5] | 7.08 [6.29, 8.20] | 6.88 [5.35, 8.17] | 0.536 [0.482, 0.593] | 0.563 [0.438, 0.691] | 0.222 [0.200, 0.241] |

### Distribution of the first warning before onset (non-overlapping intervals; share of all eligible faults)

| Group | Eligible | 0 to 3 d | 3 to 7 d | 7 to 14 d | Not detected | Lead min / Q1 / median / Q3 / max (d) |
|---|---|---|---|---|---|---|
| all | 144 | 16 (11.1 %) | 34 (23.6 %) | 79 (54.9 %) | 15 (10.4 %) | 0.4 / 4.8 / 7.9 / 11.0 / 13.9 |
| regular schedule | 80 | 8 (10.0 %) | 14 (17.5 %) | 52 (65.0 %) | 6 (7.5 %) | 0.4 / 6.0 / 8.6 / 11.1 / 13.4 |
| irregular schedule | 64 | 8 (12.5 %) | 20 (31.2 %) | 27 (42.2 %) | 9 (14.1 %) | 1.0 / 4.3 / 6.9 / 10.5 / 13.9 |

Lead is the time from the first true alert to the onset, so 'warned 7 to 14 days ahead' means a measured lead, not the 14-day label horizon. Day-by-day histogram: `phase3/outputs_submission/sealed/report/lead_histogram_B.csv`; by fault type: `phase3/outputs_submission/sealed/report/by_fault_type_B.csv`.

### Comparison with development and confirmation results (point estimates; development interval in brackets)

**Final test, regular schedule** against development out-of-fold and confirmation: regular schedule.

| Metric | Final test | development out-of-fold | confirmation: regular schedule | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.823 | 0.792 | 0.805 | +0.032 | not worse |
| Precision | 0.770 | 0.736 | 0.755 | +0.034 | not worse |
| Recall | 0.565 | 0.448 | 0.482 | +0.117 | not worse |
| F1 | 0.652 | 0.557 | 0.588 | +0.095 | not worse |
| Average precision | 0.755 | 0.684 | 0.709 | +0.070 | not worse |
| PR-AUC (trapezoid) | 0.755 | 0.684 | 0.709 | +0.070 | not worse |
| ROC-AUC | 0.864 | 0.820 | 0.840 | +0.044 | not worse |
| Brier score | 0.134 | 0.149 | 0.143 | -0.015 | not worse |
| Fault detection | 0.925 | 0.882 | 0.920 | +0.043 | not worse |
| Warned >= 7 d ahead | 0.650 | 0.471 | 0.482 | +0.179 | not worse |
| Alert precision (event level) | 0.683 | 0.641 | 0.694 | +0.042 | not worse |
| False alerts / chiller-month | 0.456 | 0.490 | 0.397 | -0.034 | not worse |
| Mean / median lead (d) | 8.24 / 8.59 | 6.84 / 7.33 | 7.06 / 7.22 | | |

**Final test, irregular schedule** against development out-of-fold and confirmation: irregular schedule.

| Metric | Final test | development out-of-fold | confirmation: irregular schedule | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.822 | 0.792 | 0.849 | +0.030 | not worse |
| Precision | 0.646 | 0.736 | 0.642 | -0.090 | WORSE than the development interval |
| Recall | 0.483 | 0.448 | 0.548 | +0.035 | not worse |
| F1 | 0.553 | 0.557 | 0.592 | -0.004 | worse, within the development interval |
| Average precision | 0.623 | 0.684 | 0.655 | -0.062 | WORSE than the development interval |
| PR-AUC (trapezoid) | 0.623 | 0.684 | 0.655 | -0.062 | WORSE than the development interval |
| ROC-AUC | 0.789 | 0.820 | 0.842 | -0.031 | WORSE than the development interval |
| Brier score | 0.135 | 0.149 | 0.117 | -0.014 | not worse |
| Fault detection | 0.859 | 0.882 | 0.930 | -0.023 | worse, within the development interval |
| Warned >= 7 d ahead | 0.422 | 0.471 | 0.526 | -0.049 | worse, within the development interval |
| Alert precision (event level) | 0.536 | 0.641 | 0.541 | -0.105 | WORSE than the development interval |
| False alerts / chiller-month | 0.563 | 0.490 | 0.581 | +0.073 | worse, within the development interval |
| Mean / median lead (d) | 7.08 / 6.88 | 6.84 / 7.33 | 7.91 / 8.09 | | |

**Final test, both sets pooled** against development out-of-fold and confirmation fleets (all).

| Metric | Final test | development out-of-fold | confirmation fleets (all) | Change vs development | Reading |
|---|---|---|---|---|---|
| Accuracy | 0.823 | 0.792 | 0.809 | +0.031 | not worse |
| Precision | 0.715 | 0.736 | 0.734 | -0.021 | worse, within the development interval |
| Recall | 0.529 | 0.448 | 0.478 | +0.081 | not worse |
| F1 | 0.608 | 0.557 | 0.579 | +0.051 | not worse |
| Average precision | 0.695 | 0.684 | 0.694 | +0.011 | not worse |
| PR-AUC (trapezoid) | 0.695 | 0.684 | 0.694 | +0.011 | not worse |
| ROC-AUC | 0.831 | 0.820 | 0.833 | +0.011 | not worse |
| Brier score | 0.135 | 0.149 | 0.141 | -0.015 | not worse |
| Fault detection | 0.896 | 0.882 | 0.906 | +0.013 | not worse |
| Warned >= 7 d ahead | 0.549 | 0.471 | 0.476 | +0.078 | not worse |
| Alert precision (event level) | 0.616 | 0.641 | 0.658 | -0.026 | worse, within the development interval |
| False alerts / chiller-month | 0.510 | 0.490 | 0.440 | +0.020 | worse, within the development interval |
| Mean / median lead (d) | 7.75 / 7.89 | 6.84 / 7.33 | 7.07 / 7.27 | | |

## Targets stated by the owner, checked on the final-test results (targets, not acceptance gates)

| Variant | Group | Accuracy > .80 | Precision > .75 | F1 > .60 | Detection (A > .95, B > .85) | False alerts <= .5 / chiller-month | Average precision not below Original development |
|---|---|---|---|---|---|---|---|
| A | all | 0.825 met | 0.709 NOT met | 0.622 met | 0.924 NOT met | 0.565 NOT met | 0.703 vs 0.692 met |
| A | regular schedule | 0.829 met | 0.769 met | 0.670 met | 0.963 met | 0.536 NOT met | 0.767 vs 0.692 met |
| A | irregular schedule | 0.820 met | 0.634 NOT met | 0.561 NOT met | 0.875 NOT met | 0.595 NOT met | 0.627 vs 0.692 NOT met |
| B | all | 0.823 met | 0.715 NOT met | 0.608 met | 0.896 met | 0.510 NOT met | 0.695 vs 0.684 met |
| B | regular schedule | 0.823 met | 0.770 met | 0.652 met | 0.925 met | 0.456 met | 0.755 vs 0.684 met |
| B | irregular schedule | 0.822 met | 0.646 NOT met | 0.553 NOT met | 0.859 met | 0.563 NOT met | 0.623 vs 0.684 NOT met |
