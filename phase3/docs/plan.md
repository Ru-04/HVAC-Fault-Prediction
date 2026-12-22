# Phase 3 plan and pre-set rules

Written 2026-12-21, after the diagnostics P01–P03 and before any Phase 3 model was trained.
All data are synthetic. Both sealed test sets stay closed.

## What the diagnostics say

| Finding | Status | Evidence |
|---|---|---|
| At 14 days the sensors carry almost no precursor; at 7 days fewer than half of episodes are distinguishable, even against an idealized baseline | Confirmed for single-signal statistics; not an upper bound for multivariate models | P03 |
| The baseline fitted on each chiller's first 30 days drifts with season and hides part of the signal | Confirmed; a causal recent baseline recovers most of it in the single-signal test | P03 |
| Harmless disturbances imitate faults and are a main source of false positives | Confirmed | P02 false-positive composition, P03 |
| About a third of false-positive rows are real degradation more than 14 days ahead, labelled negative by definition | Partially supported (RF average precision .655 → .735 if those rows are ignored; diagnostic only) | P02 |
| The models never see time since the last repair, although a rule using only that scores higher than they do | Confirmed | feature list, P02 |
| Much of that timing value comes from regular fault spacing in the simulator | Confirmed (average precision .24 on the irregular fleet) | Phase 2 tables |
| Threshold choice alone can deliver 80 % precision with 60 % recall from sensor models | Not supported | P02 |

## Experiments, in order

| ID | Hypothesis | Expected benefit | Cost | Main risk |
|---|---|---|---|---|
| P06 | Residuals against the chiller's own recent behaviour separate faults from season and equipment offsets | Highest among sensor-only changes; 7-day information rose from 35 % to 45 % of episodes in the P03 statistic | low (trees/LR, about 20 min) | a slow degradation is partly absorbed by a recent baseline |
| P07 | Accumulation, persistence and trend features raise the signal-to-noise of slow degradation | moderate | low | redundancy with existing windows; overfitting |
| P07-H | Repair history (days since last repair, past fault intervals) adds information | large on regular fleets, none or negative on irregular ones | low | learns the simulator's spacing; reported separately, never as a sensor result |
| P16 | Scores relative to the chiller's own past scores, persistence and hysteresis transfer better than fixed thresholds | better alert precision and transfer to stress conditions | very low (saved scores) | absorbs real degradation into the reference |
| P17 | Calibration on other folds improves probability quality | Brier / calibration error only; does not change ranking | very low | none material |
| P08 | Equal weight per fault episode and extra weight on model-found hard negatives improve detection | small to moderate | low | noisier probabilities |
| P12 | Separate detectors for mechanical, heat-transfer and cooling faults suit their different signals | moderate for mechanical and cooling; unlikely for heat transfer | moderate | three budgets add up to more false alerts |
| P14, P15 | Multi-horizon / discrete-time hazard labels use the timing of onsets better than one 14-day flag | small; also answers how early prediction is possible | low | 14-day objective must remain the headline |
| P09 | The fold design affects conclusions | no accuracy gain; checks robustness | low | none |
| P10, P11 | The LSTM lost because it received 9 raw signals and 24 hours | unknown; engineered inputs may close the gap to trees, longer history may help | high (about 2–3 h) | more parameters, little data |
| P13 | A healthy / temporary / persistent two-stage design rejects disturbances | unknown | moderate | needs stage labels only a simulator has; disclosed if used |
| P20 | Other architectures | low | high | only if the above show headroom |
| P21 | Combine only what helped | — | moderate | selection optimism |
| P18, P19 | A condition-driven simulator / more sensors | changes the problem, not the models | design first | presented for approval before any code |

## Rules fixed now

1. **Selection uses the development folds only** (24 chillers, 4 time cuts × 4 held-out groups, out-of-fold).
2. **A change is kept** only if, in load variant A *and* B, the fold-mean average precision of the same model rises by at least .01 over its control and rises in at least 3 of 4 folds. Event results at 0.5 false alerts per chiller-month (settings chosen on the other folds) are reported beside it; a change that loses more than 3 percentage points of 7-day-early warnings in both variants is not kept.
3. **One change per comparison**, against the Phase 2 selected feature set and settings.
   *Alert-rule changes (P16), added before P16 ran:* kept only if, for the same model, the nested share of faults warned 7 days early at 0.5 false alerts per chiller-month rises by at least 3 percentage points in both variants, with the realised false-alert rate not above .55.
4. **Confirmation stage:** the fleets `pilot`, `rep1–3`, `irregular_dev`, `memoryless` and `stress` are not used to choose anything. They are scored for the combined candidate and its controls only, after it is fixed. (Phase 2 reported on them but did not select on them. P05 is exploratory and reads `pilot` and `rep1–3`; its result is therefore not used to select features for P21 unless the development folds agree.)
5. Negative results are recorded in the registry like positive ones.
6. The 14-day target stays the primary objective. Other horizons are reported as alternatives, never substituted.
7. No new dependencies, no commits, nothing published.

## Stopping rule

Stop the model-side work when two consecutive priority experiments fail rule 2, or when the remaining ones are only architectures (P20). Not reaching 80 % precision is not by itself a reason to continue.
