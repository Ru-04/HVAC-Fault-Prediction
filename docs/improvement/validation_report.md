# Validation design (Phase 2)

## 1. What is predicted
`y(t) = 1` if a new fault **onset** (a `Fault = 1` row with no fault in the previous 24 h) occurs in `(t, t + H]`, with `H` = 3, 7 or 14 days (14 primary).
Rows inside a fault, gap rows and the first 30 days of each chiller are not scored; a window that cannot be observed (gap ≥ 12 h or end of data) is
unknown and is never counted as 0. The definition equals the original `src/dataset.py` (test `test_label_semantics_match_original_dataset_module`).

## 2. Protocol P (all development results)
The 24 development chillers are shuffled once (seed 7) into 4 groups of 6. Fold *k* trains on the other 18 chillers, using rows before the cut
date minus a 14-day purge and minus every fault episode that begins after the cut; it then validates on the 6 held-out chillers **from the cut onwards**.

| Fold | Cut date | Training | Validation |
|---|---|---|---|
| 0 | 2026-06-01 | 18 chillers, before the cut | 6 other chillers, after the cut |
| 1 | 2026-09-01 | same pattern | same pattern |
| 2 | 2026-12-01 | same pattern | same pattern |
| 3 | 2027-03-01 | same pattern | same pattern |

So every validation score is for an **unseen chiller, later time and unseen fault events** at once.

The two effects were then separated (`experiments/diagnostics/generalisation.py`): the same fold model is scored on its own training chillers later in time, on unseen chillers
in the training period, and on unseen chillers later. Lift differs by about 0.03 at most between the three cases, for every model. The simulated chillers come from one
distribution and do not drift, so this is a statement about the simulator, not about real equipment. Changed operating conditions are tested by the stress set.

## 3. Independent sets
| Set | Purpose | Used for selection? |
|---|---|---|
| pilot (6 chillers, 12 months, own seeds) | replicate of the generator run | no |
| stress (4) | noisier sensors, hotter site, shallower faults, double corruption | no |
| memoryless (6) | irregular fault spacing, to test dependence on the schedule | no |
| irregular_dev (8) | irregular spacing on the development side; also the rehearsal set | no |
| rep1–rep3 (8 each) | how much results move between simulated fleets | no |
| final_test (8) | sealed **primary** test; one evaluation after the freeze | no |
| final_test_irregular (8) | sealed **secondary** robustness test, added after development results | no |

The final models are trained on all 24 development chillers and scored on these sets with thresholds, calibrators and reference values frozen from
development data.

## 4. Two kinds of measure, reported separately
* **Row level:** average precision (AP), AP minus the share of positive rows ("lift"), ROC-AUC, precision, recall, F1, confusion matrix, Brier score, calibration error.
* **Event level:** faults detected, warned early (lead ≥ H/2, i.e. ≥ 7 days for H = 14), missed, lead times, false and duplicate alerts, false alerts per chiller-month (30.44 days of scored time).
  An earlier version divided by all rows of the period, which understated the rate by about 8 %; the calendar-time figure is now shown beside the correct one.

Alert operating points: most early-warned faults within 0.5 false alerts per chiller-month (1.0 as sensitivity). *Nested* results choose the operating
point on three folds and apply it to the fourth; *frozen* results (independent sets) use the point chosen on all development folds.

## 5. Uncertainty
Chillers, not rows, are resampled (10,000 bootstrap draws; rows within a chiller are strongly dependent). AP comparisons use every fourth row (hourly).
Fold-to-fold range is reported next to fold means. With 24 development chillers in 4 folds, and 4–8 chillers in the independent sets, intervals are wide.

## 6. Acceptance criteria
Fixed before the development and final data were generated (`plan.md` §9, logged as D-010). Results against them are in `acceptance_criteria.md`.
The plan's "best simple rule" does not list which rules count. After development results, decision D-030 put the calendar-inclusive comparison first. On the project owner's
decision both comparisons are now reported side by side, and the calendar one is labelled as an additional benchmark introduced after seeing development results.

## 7. The sealed evaluation
`experiments/evaluation/final_test.py` runs in two phases. It first scores every frozen candidate and the original models on both sealed sets and saves the scores without
computing any metric; it then computes all metrics from those files and publishes them in one step. A failed attempt can be repeated only if nothing was published, with a
stated reason, and every attempt is logged. `verify_results.py` recomputes headline numbers from the saved scores with separately written code.
