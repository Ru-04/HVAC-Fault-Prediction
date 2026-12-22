# Phase 3 revised execution plan (written 2026-12-22 04:13, before any new experiment is launched)

Acceptance rules are unchanged (plan.md rules 1-2 and rules_v2.md). Nothing below changes a threshold, a target, a fold or a metric.

## Audit of the first execution
- 17 queued jobs; the 18th counted in the last status report was a random forest search for variant B that I started by hand in parallel. It duplicated the queue's own second step (the queue was made to skip it with a lock file). Both random forest searches have now been stopped (D07).
- Finished: 14 of 17 (p03 tables, p07b detect, lstm_1-4, noise, p06fix, p06b, p07b, p13, p14, p08_p12, audit). Not run: p05_lstm (dropped). Still running: XGBoost search, variant B (about 20 minutes).
- Elapsed 21:14 to 04:12 = 6 h 58 min. Machine: 16 logical cores, about 7 busy with three to four jobs, 4.8-5.2 GB memory free (memory, not processor, limits parallel jobs).
- Measured costs: logistic regression 4 s, XGBoost 7 s, random forest 62 s (25-170 s), LSTM 18 s per fold; scoring one model on one variant against 720 alert settings 34 s.
- Partial results recovered: all inner-validation scores of the random forest candidates for 2 complete folds and 14 partial, saved per candidate.

## Not pursued (reason)
Random forest and XGBoost parameter grids beyond the above, reduced-feature LSTM (the tree-model test already answers the question), seed repeats of XGBoost changes that were not shortlisted (freeze, lag7, indicators, hazard: left as "needs seed 43, not pursued"), stacking and other ensembles, further architectures (P20).

## Pre-registered selection (fixed now, before the seed runs)
Shortlist: RF + degradation features (RF-D); XGBoost + exponential recent-behaviour reference (XGB-E); strongest LSTM; one ensemble = calibrated mean of the three.
- Strongest LSTM = highest mean average precision over variants A and B among L03, EVENT, MR, C48 that meet the gates below; if two are within 0.01, higher 7-day early share.
- Gates (rules_v2): false alerts at 0.5 budget no more than 0.55 per chiller-month; time in alert no more than control + 5 points; alert precision no less than control - 5 points, in both variants.
- Final candidate = among models passing the gates, highest 3-seed mean average precision over both variants; within 0.01, higher 3-seed mean 7-day early share; within 0.03 on that too, the simpler model.
- A difference is only claimed if it exceeds the 3-seed spread or its bootstrap interval excludes zero; otherwise it is reported as within noise.
- Seeds: 42 (done), 43 and 44 for shortlisted models, 45 and 46 added for the final candidate only.

## Steps and estimated time (at most 3 jobs at once)
| Step | Work | Estimated wall time |
|---|---|---|
| 1 | LSTM on variant B (L01, L03, EVENT, MR, C48), then seeds 43-44 of the selected LSTM; RF-D seeds 43-44; XGB-E seeds 43-44 | 45 min |
| 2 | Selection by the rules above; the one ensemble; alert-rule variants (absolute, 7-day expiry, hysteresis, cooldown) on the candidate; false-positive categories | 30 min |
| 3 | Final candidate seeds 45-46; repair-history independence test and irregular-schedule robustness on 7 fleets; bootstrap intervals; joint target check | 45 min |
| 4 | Consolidated table, figures, simulator decision note, two-page report, README with AI-use disclosure, notebook, prediction files, experiment log | 75 min |
| 5 | Integrity, leakage and regression checks (repo tests, Phase 3 tests, snapshot, freeze, integrity) | 20 min |
Total about 3 h 35 min, finishing near 07:50 if started at 04:15. Compute is about 2 h of that.

## Sealed test data
Not opened. A frozen one-command final evaluation script will be prepared; running it needs the project owner's explicit approval.
