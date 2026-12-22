# Experiment registry

Rendered from `experiments/registry/registry.jsonl` (append-only; later entries with the same id supersede earlier ones). Status values: completed, failed, blocked, skipped, pending.

| ID | Milestone | Status |
|---|---|---|
| X0-A | X0 | completed |
| X1-ROOT | X1 | completed |
| X1-LEAK | X1 | completed |
| X3-PILOT | X3 | completed |
| X4-DATA | X4 | completed |
| X6-H5-FIRST | X6 | completed |
| X6-S1-A | X6 | completed |
| X6-S1-B | X6 | completed |
| X6-S2-A | X6 | completed |
| X6-S2L-A | X6 | completed |
| X6-S3-A | X6 | completed |
| X7-ALERT-A-14 | X7 | completed |
| X7-CALIB-ENS-A | X7 | completed |
| X7-HYBRID-A | X7 | completed |
| X6-RESUME | X6 | completed |
| X7-PILOT-A | X7 | completed |
| X5-PREP | X5 | completed |
| M5-FA | M5 | completed |
| M7-CW | M7 | completed |
| M7-ENS | M7 | completed |
| M2-IRR | M2 | completed |
| M3-CAL | M3 | completed |
| M6-COV | M6 | completed |
| O3-GEN | O3 | completed |
| DIAG-DETECT | X7 | completed |
| O5-BOOT | O5 | completed |
| X5-PREP-F3 | X5 | completed |
| O1-SEEDS | O1 | completed |
| M8-REHEARSAL | M8 | completed |
| M8-PERFREPORT | M8 | completed |

## X0-A (X0, completed)

* **objective**: Calendar rule reproduction (post-hoc diagnostic)
* **dataset**: v2 original, val + test
* **seed**: 42
* **observation**: src/calendar_baseline.py reproduces prior numbers: threshold 16.95 d, k 96; val AP .790, P .72 R .93 F1 .81, 3/3 early; test AP .804 (no-skill .464), P .69 R .92 F1 .79, 3 detected, 2 early, leads 2.2/10.3/12.2 d, FA 0.56/month.
* **conclusion**: Fault spacing of 29-52 days makes 'days since last fault' a strong, sensor-free predictor on the original benchmark.
* **limitations**: Uses the observed Fault column of the same chiller; not deployable; same value at both budgets because the selected point is identical.
* **evidence**: src/calendar_baseline.py; outputs/exp/metrics/calendar_baseline.csv

## X1-ROOT (X1, completed)

* **objective**: Reproduce root-cause evidence on the original benchmark
* **dataset**: v2 original
* **seed**: 42 (+1-4 seed variance)
* **fault_events**: 14 (8/3/3)
* **observation**: In-sample AP .998 RF/.993 XGB vs val .81 vs test .56/.53 (no-skill .464, AUC .62/.61). Leave-one-event-out moves AP by up to .07-.09 (val) and .13-.24 (test). Seeds: RF test .561+-.005, XGB .539+-.009. Label: 7-10% of positives precede any degradation; 20-28% of negatives are degrading. BLOCKED adversarial AUC train-vs-test 0.47, train-vs-val 0.65 (the earlier random-CV 0.67-0.69 was inflated): healthy-row covariate shift is a weak explanation. 30-day horizon labels 81% (train) / 98% (val,test) positive.
* **conclusion**: Supported: too few events + overfitting + label/degradation mismatch + capacity shortcut + regular schedule. Weak/unsupported: environmental shift as a main cause (blocked adversarial AUC ~chance for test).
* **limitations**: Test = previously inspected benchmark; 3 events per split.
* **evidence**: outputs/exp/metrics/x1_*.csv, x1_summary.json

## X1-LEAK (X1, completed)

* **objective**: Mutation-test leakage detectors
* **observation**: 15 of 16 deliberate defects detected, 0 false alarms; undetected = equivalent mutant M03.
* **conclusion**: Coverage far above the earlier audit (14/27 undetected).
* **evidence**: outputs/exp/metrics/x1_leakage_mutations.csv; experiments/diagnostics/leakage_mutations.py

## X3-PILOT (X3, completed)

* **objective**: Generator + pilot realism
* **dataset**: fleet_v3/pilot
* **seed**: master 3001
* **fault_events**: 39 (cooling 13, heat_transfer 12, mechanical 14)
* **observation**: 6 chillers, 208,962 rows per variant, identity error 8.5e-5, 0 lifecycle overlaps, min onset gap 31.6 d, max single-signal 24h AUC 0.82 (no artificial perfect separation). Variant A: Power*COP/Load correlates 0.72 with true capacity (noise-limited), variant B ~0 (constant rated capacity). 29% of degradation rows have efficiency loss inside the range of harmless dips (overlap by design).
* **conclusion**: Generator passes pre-specified realism and integrity checks (tests/test_phase2_fleet.py: 10 passed).
* **limitations**: Realism is plausibility, not validation against real chillers.
* **evidence**: outputs/exp/metrics/x3_pilot_*; outputs/exp/figures/x3_pilot_*; tests/test_phase2_fleet.py

## X4-DATA (X4, completed)

* **objective**: Expanded datasets and sealed final test
* **dataset**: fleet_v3 development/final_test/stress, variants A+B
* **seed**: 4001/5001/6001
* **fault_events**: development 245, final_test 81, stress 42 (counts from manifests)
* **observation**: {'pilot': (6, 208962, 39), 'development': (24, 1253184, 245), 'final_test': (8, 417728, 81), 'stress': (4, 209024, 42)}
* **conclusion**: Final test sealed (129 files, read-only attribute, digest in experiments/registry/final_seal.json); only structural checks were run on it.
* **limitations**: Procedural, not physical, isolation.
* **evidence**: data/fleet_v3/*/manifest.json; experiments/registry/final_seal.json

## X6-H5-FIRST (X6, completed)

* **objective**: H5: calendar rule on randomised schedules
* **dataset**: development A fold0 (6 held-out chillers, from 2026-06-01)
* **observation**: days-since-last-fault rule: AP .784 (no-skill .284), AUC .88 - far above sensor rules (.03-.16 lift) and above RF/XGB/LR (lift .26-.32).
* **conclusion**: H5 REFUTED on fold 0: uniform 30-70 d gaps with a hard minimum gap make the next-onset hazard predictable from time since last fault (zero hazard for the first ~16 days). Schedule predictability is not removed by this randomisation.
* **limitations**: fold 0 only at this point; analysed later across folds.
* **evidence**: outputs/exp/metrics/oof_development_A_P0.csv

## X6-S1-A (X6, completed)

* **objective**: Feature-set comparison (variant A, protocol P, 4 folds, 14 d)
* **dataset**: development A, cleaning P0
* **seed**: 42
* **fault_events**: 245 dev events; validation uses 6 unseen chillers per fold
* **config**: LR C=.1 balanced; RF depth10 leaf200 balanced; XGB depth3 lr.1 mcw20 balanced; stride-4 training rows
* **observation**: Mean AP lift over no-skill by feature set: F0 .346, F6 no-load .345, F3 historical .342, F5 no-ratio .342, F9 .337, F8 enhanced .336, F7 reduced(25) .333, F4 residual .332, F2 physical .284, F1 raw .278.
* **conclusion**: Selection rule (smallest set within 0.01 of best) picks F3_historical (53 features). H3 NOT supported: per-chiller commissioning residuals (F8) did not beat the original 70. Load and capacity-ratio features add nothing measurable on variant A (F5/F6 ~ F0). Raw sensors and instantaneous physical features are clearly worse than features with history.
* **limitations**: Differences among the top 7 sets (<0.02) are within fold-to-fold noise; no chiller-bootstrap on this comparison.
* **evidence**: outputs/exp/metrics/s1_featureset_A.csv; oof_development_A_P0.csv

## X6-S1-B (X6, completed)

* **objective**: Feature-set comparison, load variant B (rated-capacity load), 4 folds, 14 d
* **hypothesis**: H2: capacity shortcut inflates A; ratio features lose value in B
* **dataset**: development B, cleaning P0
* **seed**: 42
* **fault_events**: 245 dev events
* **config**: same defaults as S1-A
* **observation**: Mean AP lift B: F6 no-load .346, F5 .343, F0 .340, F9 .339, F3 .338, F8 .336, F4 .332, F7 .321, F2 .286, F1 .283 (A: F0 .346, F3 .342).
* **conclusion**: H2 NOT supported for ML: removing capacity-ratio/load features changes lift by <0.01 in A and B; variant B scores are within ~0.005 of A. Same selection rule picks F3_historical for B.
* **limitations**: Rules based on power*COP/load do depend on variant (see X3 shortcut check); ML did not rely on them.
* **evidence**: outputs/exp/metrics/s1_featureset_B.csv, oof_development_B_P0.csv

## X6-S2-A (X6, completed)

* **objective**: Bounded hyper-parameter search, variant A, F3_historical
* **hypothesis**: H4
* **dataset**: development A P0
* **seed**: 42
* **config**: LR 5, RF 9, XGB 12 configs, 4 folds each
* **observation**: Best: LR C=.01 no class weight lift .315; RF depth10 leaf200 .366; XGB depth2 lr.1 mcw5 .353. Spread across the whole grid is <=0.012 for RF, 0.03 for XGB.
* **conclusion**: Tuning gives <=0.01 lift over defaults; model kind matters more than hyper-parameters. Selection is by fold-mean lift (ties not an issue).
* **limitations**: Search is bounded; selection uses the same OOF folds it reports (selection optimism, small).
* **evidence**: outputs/exp/metrics/s2_search_A.csv

## X6-S2L-A (X6, completed)

* **objective**: LSTM search (6 configs), variant A, F3_historical hourly sequences
* **hypothesis**: H4
* **dataset**: development A P0
* **seed**: 42
* **config**: windows 24/48/72 h, units 16/32, dropout 0/.3, 12 epochs, lr .003
* **observation**: Best: window 24 h, 16 units, no dropout: lift .290, AUC .744 (RF .366, XGB .353, LR .315).
* **conclusion**: LSTM does not beat tree models; larger/longer configs are not better. Not selected as primary model.
* **limitations**: 12 epochs, hourly resampling, small search.
* **evidence**: outputs/exp/metrics/s2l_search_A.csv

## X6-S3-A (X6, completed)

* **objective**: Secondary horizons 3 d and 7 d with selected configs (variant A)
* **dataset**: development A P0
* **seed**: 42
* **observation**: Lift h3/h7/h14: LR .399/.412/.315; RF .363/.408/.366; XGB .345/.385/.353; LSTM .316/.366/.290; calendar rule .291/.425/.479. Best sensor rule (vibration) lift .179/.208/.178.
* **conclusion**: At 3 d, ML clearly beats the calendar rule (AP .46 vs .35); at 7 d they are close; at 14 d the calendar (time-since-last-fault) rule is stronger (AP .775 vs RF .662).
* **limitations**: Raw AP is not comparable across horizons (prevalence rises with horizon); compare lift only.
* **evidence**: outputs/exp/metrics/horizon_table_A.csv, horizon_perfold_A.csv

## X7-ALERT-A-14 (X7, completed)

* **objective**: Event-level alert evaluation, variant A, h14, pooled and nested operating points
* **hypothesis**: H6
* **dataset**: development A P0 OOF
* **seed**: 42
* **config**: grid k in {4,16,48,96}, close {24,48} h, smoothing none/6h/24h; budget 0.5 and 1.0 FA/chiller-month
* **observation**: Early-warned share (lead>=7 d) at <=0.5 FA/mo, nested: LR .40, RF .38, XGB .34, LSTM .29, calendar .31, sensor rules .16-.28. At 1.0 FA/mo: XGB .56, RF .47, LR .40, calendar .45, rules .29-.46.
* **conclusion**: ML beats sensor-only rules at event level, but at the primary 0.5 FA budget no model reaches the pre-registered 50% early-warned share; the calendar rule is comparable to ML.
* **limitations**: Chiller-bootstrap CIs and fold-wise comparison still to be added.
* **evidence**: outputs/exp/metrics/alerts_A_P0_final14.csv, alert_events_A_P0_final14.csv

## X7-CALIB-ENS-A (X7, completed)

* **objective**: Calibration (sigmoid/isotonic, nested) and ensembles (H7), variant A h14
* **hypothesis**: H7
* **dataset**: development A P0 OOF
* **seed**: 42
* **config**: nested: fitted on other folds' OOF; ensemble weights on simplex grid step .25
* **observation**: Brier (constant .2085): LR raw .162; RF raw .167 -> sigmoid .153; XGB .183 -> .158; LSTM .206 -> .174. ECE RF .114 -> .029. Ensembles mean lift: all4 .375, rf_xgb_lr .372, rf_xgb .365, xgb_lstm .366 vs RF .366, XGB .353: gain >=.02 in 0/4 folds.
* **conclusion**: H7 NOT supported: ensembles add <=.01 lift, not retained. Sigmoid (Platt) calibration fixes the over-confidence of RF/XGB/LSTM and keeps ranking; calibrated Brier < constant Brier (criterion 6 met on dev).
* **limitations**: Calibration measured on dev OOF; final-model scores come from a model trained on more data.
* **evidence**: outputs/exp/metrics/calib_A_*.csv, experiments/registry/ensembles_A_P0.json

## X7-HYBRID-A (X7, completed)

* **objective**: ML + days-since-last-fault hybrid (nested stacking), variant A h14
* **hypothesis**: H5 follow-up: is ML adding information beyond the schedule?
* **dataset**: development A P0 OOF
* **seed**: 42
* **observation**: Hybrid AP per fold .817/.824/.839/.855 vs RF alone .600/.677/.691/.682 and calendar rule alone .775 (mean).
* **conclusion**: On the UNIFORM-gap fleet, ML adds ~+.05..+.08 AP over the schedule rule, but the schedule dominates. This is a generator regularity, not a sensor-based skill; must be re-checked on the memoryless set.
* **limitations**: Diagnostic only; time-since-last-fault would exist in practice only if reliable maintenance records exist, and real fault timing is not known to be this regular.
* **evidence**: experiments/evaluation/hybrid.py; OOF dir ens__hyb_rf_cal

## X6-RESUME (X6, completed)

* **objective**: Variant-B final models and remaining jobs after a session interruption
* **dataset**: development B
* **observation**: Background jobs had stopped (no error trace; session ended). Restarted: 3 missing final models trained; finished models were reused unchanged.
* **conclusion**: No results lost. Earlier, separate MemoryErrors with 3 heavy processes were retried the same way (resumable jobs).
* **evidence**: outputs/exp/logs/train_final_B.log

## X7-PILOT-A (X7, completed)

* **objective**: Independent replicate: frozen variant-A models, thresholds and the original Phase-1 models on the pilot fleet
* **dataset**: pilot A (6 chillers, 12 months, seed 3001), 39 faults
* **seed**: 42
* **observation**: AP h14: hybrid .827, calendar .750, RF .700, XGB .669, LR .611, LSTM .596, vibration rule .526, ORIGINAL RF .525. RF minus vibration rule +.174 [.121,.217]; RF minus calendar -.051 [-.133,.014]; original RF minus vibration -.007 [-.051,.083]. Early share at frozen threshold: RF .54 (FA .59/mo, over budget), calendar .49 (.45), LR .33.
* **conclusion**: Development findings replicate: new models beat sensor rules and the original frozen models on the same chillers; they do not beat the calendar rule. Frozen thresholds do not hold the FA budget exactly.
* **limitations**: 6 chillers; same simulator.
* **evidence**: outputs/exp/metrics/frozen_pilot_A_*.csv

## X5-PREP (X5, completed)

* **objective**: Cleaning methods P0-P4: quality against the corruption log and downstream effect
* **hypothesis**: H8
* **dataset**: development A, 24 chillers
* **seed**: 42
* **config**: quality: all 24 chillers; downstream: XGB default, F0 and F8, 4 folds
* **observation**: Frozen cells missed 977 (P0) vs 664 (P1-P4) of 3,969; spikes missed 30 vs 36; genuine readings altered 283 vs 307 of 11.2M. Mean downstream lift P0 .3463, P1 .3429, P2 .3464, P3 .3446, P4 .3446; sign differs between feature sets.
* **conclusion**: H8 partly supported for cleaning quality (fewer missed stuck-sensor cells, slightly more genuine readings altered); no downstream gain. P0 kept.
* **limitations**: Downstream tested with two feature sets, not the selected F3.
* **evidence**: outputs/exp/metrics/x5_cleaning_quality_development.csv, x5_downstream.csv

## M5-FA (M5, completed)

* **objective**: Correct the false-alert denominator and the acceptance check
* **observation**: Rate had been divided by all rows instead of scored time (about 8 % too low); final criterion 3 did not check the false-alert limit and a missing Brier counted as a pass.
* **conclusion**: Fixed with regression tests; all event results recomputed. Earlier X7 event-level numbers are superseded.
* **evidence**: src/phase2/criteria.py, tests/test_phase2_criteria.py

## M7-CW (M7, completed)

* **objective**: Class weighting for RF and XGBoost (registered but not run)
* **observation**: Unweighted RF .3709/.3686 vs weighted .3663/.3623 (A/B); XGBoost weighted stays better.
* **conclusion**: RF unweighted selected (D-042); negligible size.
* **evidence**: outputs/exp/metrics/s2_search_*.csv

## M7-ENS (M7, completed)

* **objective**: Model plus best sensor rule; model ensembles with the new RF
* **observation**: Gains at most .011 AP; no fold reaches .02 more than once.
* **conclusion**: Not retained (H7).
* **evidence**: outputs/exp/metrics/rule_ensemble_*.csv, model_ensembles.csv

## M2-IRR (M2, completed)

* **objective**: Irregular fault schedule: development set and sealed secondary test
* **dataset**: irregular_dev (seed 7002); final_test_irregular (seed 5002, sealed)
* **observation**: Schedule-only AP lift .48 regular, .13 irregular. On irregular_dev the calendar rule is at chance, sensor RF AP .64.
* **conclusion**: Calendar advantage is produced by the regular schedule.
* **evidence**: irregular_preregistration.json, final_seal_irregular.json, schedule_predictability.csv

## M3-CAL (M3, completed)

* **objective**: Causality and record-delay sensitivity of the days-since-last-fault rule
* **observation**: Causal by test. AP .77 same day, .66 at 3 d, .47 at 7 d, .32 at 14 d delay.
* **conclusion**: Diagnostic only; needs prompt, complete fault records.
* **evidence**: tests/test_phase2_calendar.py, calendar_record_delay.csv

## M6-COV (M6, completed)

* **objective**: Training coverage of XGBoost and LSTM
* **observation**: Lift differences -.018 to +.007.
* **conclusion**: Existing candidates retained.
* **evidence**: coverage_A.csv, coverage_sample_A.csv

## O3-GEN (O3, completed)

* **objective**: Separate new time from new equipment
* **observation**: Lift differs by about .03 at most between known-later, unseen-same-period and unseen-later.
* **conclusion**: Simulated chillers are exchangeable and do not drift.
* **evidence**: generalisation_*.csv

## DIAG-DETECT (X7, completed)

* **objective**: Why half of faults are not warned early
* **observation**: 96 % degrade >=7 d before onset but only 16 % visible in residuals at 7 d (5 % chance); RF score above healthy p95 for 37 %.
* **conclusion**: Early signal is weak; false-alert limit binds.
* **evidence**: detect_A_*.csv

## O5-BOOT (O5, completed)

* **objective**: Bootstrap on every 4th row vs all rows
* **observation**: Interval ends move by less than .001.
* **conclusion**: Shortcut acceptable.
* **evidence**: bootstrap_stride.csv

## X5-PREP-F3 (X5, completed)

* **objective**: Downstream effect of cleaning methods with the selected feature set
* **observation**: P0 .350, P1 .347, P2-P4 .343.
* **conclusion**: P0 kept.
* **evidence**: prep_downstream_xgb_A.csv

## O1-SEEDS (O1, completed)

* **objective**: Seeds 42/43/44 and three independent replicate fleets (frozen models)
* **observation**: Seed range of dev lift: RF .001-.003, XGB .016-.036, LSTM .027-.029. Replicate fleets lift A: RF .371+-.011, XGB .361+-.019, LR .295+-.029, LSTM .259+-.029, vibration .174+-.012.
* **conclusion**: Sensor models vs sensor rules differ by far more than the variation; RF vs XGB do not.
* **evidence**: seeds_model_*.csv, frozen_rep*_summary.csv

## M8-REHEARSAL (M8, completed)

* **objective**: Rehearse the sealed-evaluation pipeline on non-sealed stand-ins (pilot, irregular_dev) with injected failures
* **observation**: Scoring failure and metrics failure exposed nothing; rerun without reason refused; third attempt published 20 files; second run refused; verify_results 2408 values, 0 problems; peak memory 0.96 GB; about 67 min.
* **conclusion**: Pipeline ready for approval; sealed sets not opened.
* **limitations**: Stand-ins are not the sealed data; one metrics step ran about 2.5 times slower than its pair, cause not identified.
* **evidence**: outputs/exp/rehearsal/attempts.jsonl, verification.json

## M8-PERFREPORT (M8, completed)

* **objective**: Consolidated performance report before the sealed tests
* **methodology**: Refit fold models with selected settings (seed 42) for training metrics; rescore frozen candidates on non-sealed fleets; no retuning
* **observation**: Refit reproduces saved validation AP (48 checks per variant); rescoring reproduces saved fleet AP (301) and alert counts (602) per variant. First attempt stopped by an Application Control block on a TensorFlow file; plain retry succeeded.
* **conclusion**: No change to any frozen artifact; no sealed set opened
* **evidence**: docs/improvement/performance_report.md; outputs/exp/perf/
