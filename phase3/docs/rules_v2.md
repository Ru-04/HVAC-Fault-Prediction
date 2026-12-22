# Acceptance rules, version 2, and the extended execution plan

**When this was written:** 2026-12-21, after the project owner's extended Phase 3 brief.
**Results seen at that moment:** P01, P02, P03 (variants A and B) and P04 (variant A only).
**Not yet opened:** any output of P05, P06, P07, P07-H, P08, P10–P14, P16 or P17. P05 and P06/P07 were running;
P08, P10, P12 and P16 had code written but had not been run.

Version 1 (rule 2 in `plan.md`) stays in force as a record. Every experiment is reported with **both** verdicts; a version 1
rejection is never rewritten as an acceptance.

## Targets (research objectives, evaluated jointly)

| Objective | Target | How it is measured |
|---|---|---|
| Timestamp precision | ≥ .80 | thresholded score on scored rows |
| Timestamp recall | ≥ .60 at the same operating point | same threshold |
| Alert precision | ≥ .80 | alerts followed by an onset within 14 days |
| Faults warned ≥ 7 days early | ≥ 50 % | of eligible faults |
| False alerts | ≤ .5 per chiller-month | nested operating points |
| Generalization | regular and irregular schedules | irregular fleet reported separately |
| Leakage | none known | tests |

"One operating policy" = one threshold and one alert setting, chosen on three folds and applied to the fourth, read for all five
numbers at once. Whether any setting meets them all **with** the answers visible is reported separately as an optimistic bound.

## Version 2: when a change is kept

Control: the Phase 2 selected feature set and settings of the same model on the same folds. Both load variants.

**Gates (both variants):** realised false alerts at the .5 budget ≤ .55; share of time in alert not more than 5 points above the
control; alert precision not more than 5 points below the control.

**Accepted** if the gates hold and either route holds:
- **Ranking route:** fold-mean AP up by ≥ .01 in both variants, up in ≥ 3 of 4 folds in both, and 7-day-early share not down by
  more than 3 points in both.
- **Operational route:** 7-day-early share at .5 up by ≥ 5 points (about 6 of 119 faults) in both variants; its mean over the
  budgets .25, .5 and 1.0 not down in either; AP not down by more than .01 in either; and for RF/XGB a repeat with model seed 43
  also gains ≥ 3 points (reproducibility).

**Promising** (may enter the combination ablation, is not called accepted): gates hold and 7-day-early share up by ≥ 3 points in
both variants, or ≥ 5 points in one with no loss in the other, or the ranking route holds in one variant only.

**Rejected** otherwise. A paired chiller-bootstrap interval is reported for every accepted or promising change; if it includes
zero the verdict carries "within noise".

With 119 eligible faults, a 5-point difference is about one standard error. Version 2 therefore admits more false positives
than version 1; the combination is re-tested on the confirmation fleets for that reason.

## Stopping rule (replaces the version 1 rule)

Complete all ten priority investigations, each inside its compute budget. An individual experiment stops when its own first
stage shows no movement (all variants within ±.005 AP and ±3 points early warning in variant A).

| # | Investigation | IDs | Budget |
|---|---|---|---|
| 1 | Equipment-specific normalization | P06 | 2 h |
| 2 | Physics-informed and degradation features | P07 | 2 h |
| 3 | LSTM with engineered inputs | P10 | 2 h |
| 4 | Extended LSTM sequences | P11 | 3 h |
| 5 | Event-weighted training | P08 | 1 h |
| 6 | Hard-negative mining | P08 | 1 h |
| 7 | Fault-specific classifiers | P12 | 1 h |
| 8 | Adaptive alert thresholds and calibration | P16, P17 | 1 h |
| 9 | Two-stage prediction | P13 | 1 h |
| 10 | Combination of supported changes | P21 | 2 h |

Also: RF and XGBoost hyper-parameters (bounded random search, ≤ 24 settings each, chosen on the other folds), multi-horizon
and hazard (P14, P15), ensembles, simulator audit, and architectures of P20 only if 3 and 4 show headroom.

## Phases

3A baseline and integrity (done) · 3B features and normalization · 3C RF, XGBoost, LSTM · 3D weighting and hard negatives ·
3E fault-specific and two-stage · 3F alerts and calibration · 3G ensembles and ablation · 3H candidate and robustness ·
3I simulator limits and proposal.

## Selection and confirmation data

Selection uses the 24 development chillers' out-of-fold results only. The fleets `pilot`, `rep1–3`, `irregular_dev`,
`memoryless` and `stress` are **not untouched**: Phase 2 reported on them, and P05 reads `pilot` and `rep1–3`. They are used
after the candidate is fixed, as a robustness check and not as an independent final test. Only the two sealed sets are unseen,
and they stay closed until the project owner approves opening them.
