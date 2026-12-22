# V5 — walkthrough entry point

V5 is a separate simulator variant (fault-specific degradation trajectories and channel progression) built on top of the Original and V4 experiments, evaluated once on an untouched holdout. **Decision: rejected; the Original submission stays.**

Read first: [docs/v5_report.md](docs/v5_report.md) (results, validation, cleanup, reproduction, verdict).

| Question | Where |
|---|---|
| What does the V5 generator change and why? | `docs/v5_report.md` section A, `src/v5/gen_v5.py` |
| Data | `data/fleet_v5/` (`generation_spec.json`) |
| Original vs V4 vs V5 tables | `outputs_v5/comparison/`, report section B |
| Every V5 metric and confusion matrix | `outputs_v5/metrics/` (`all_window_metrics.csv`, `all_alert_metrics.csv`, `confusion_matrices.csv`) |
| What was frozen before the holdout | `outputs_v5/frozen/frozen_config.json` |
| Leakage, data, security, test, protected-file checks | `outputs_v5/{leakage_report,data_check,security_report,test_results,parity_check}.json`, `outputs_v5/integrity_final.txt` |
| What was deleted | `outputs_v5/cleanup/` |
| Registry | `registry/experiments.jsonl` (P35), `registry/decisions.jsonl` (D20–D22) |
| Original and V4 | unchanged: `data/fleet_v3`, `data/fleet_v4_precursor`, `phase3/outputs`, `phase3/outputs_v4`, `phase3/models` |

Code lives in `src/v5/`; commands are in the report, section E. The V5 tests redirect the pipeline paths, so run them in their own process: `python -m pytest phase3/tests_v5`.
