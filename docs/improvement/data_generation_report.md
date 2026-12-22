# Data generation report (Phase 2)

**Status of the data:** synthetic. All sets come from the *unchanged* project simulator (`src/generate_data.py`) driven by `src/generate_fleet.py`. The parameter ranges (`experiments/configs/fleet_ranges.json`) are **experimental assumptions approved by the project owner, not validated engineering specifications or manufacturer data**. Nothing here shows how a real chiller fleet behaves.

## 1. What the fleet generator does
* One configuration per chiller: a deep copy of the original configuration with per-chiller draws (rated capacity 1,800–3,500 kW, reference COP 4.4–5.8, efficiency offset ±8 %, vibration baseline ±0.15 mm/s, weather offset ±3 °C, one of three occupancy profiles, per-sensor noise and bias factors ×0.7–1.5, severity range inside 0.4–1.0, degradation 5–35 d, shape exponent 0.6–2.5, recovery bounds, residual scale 0.5–1.5).
* Fault schedule: onsets are randomised (gap between consecutive onsets 30–70 d, hard minimum spacing 20 d, the next degradation never starts before the previous recovery has ended + 2 d, so lifecycles never overlap). Fault types are drawn at random. All hard scenarios (weather dips, sensor corruption, short and long degradations) are kept.
* Per-chiller seeds come from `numpy.random.SeedSequence(master_seed).spawn(n)`; the same seeds are used for variant A and B. Regeneration with the same master seed reproduces the data bit for bit (`tests/test_phase2_fleet.py`).
* Load variants: **A** keeps the original definition (load as a share of *available* capacity, so `Power × COP / Load` ≈ the available capacity, which carries information about capacity-loss faults). **B** reports load as a share of *rated* capacity (`100 · cooling_kW / rated_kW`); all other columns are identical. Both are evaluated separately.
* The simulator physics is untouched: `Power × COP` equals the delivered cooling to 8.5 × 10⁻⁵ relative error, delivered cooling never exceeds capacity.

## 2. Datasets
| Set | Chillers | Length | Master seed | Rows per variant | Fault events | Role |
|---|---|---|---|---|---|---|
| pilot | 6 | 12 months | 3001 | 208,962 | 39 (cooling 13, heat-transfer 12, mechanical 14) | realism check, independent replicate (never used to select models) |
| development | 24 | 18 months | 4001 | 1,253,184 | 245 (mechanical 84, cooling 82, heat-transfer 79) | all training, tuning, validation |
| final_test | 8 | 18 months | 5001 | 417,728 | 81 | **sealed**, one evaluation |
| stress | 4 | 18 months | 6001 | 209,024 | 42 | unseen-condition robustness (noise ×1.6–2.2, +3…+6 °C, severity 0.4–0.65, corruption ×2) |
| memoryless | 6 | 18 months | 7001 | 313,296 | 62 | diagnostic: onset gaps = 20 d + Exp(30 d) clipped to 20–120 d (memoryless-like schedule), to test the calendar shortcut |
| irregular_dev | 8 | 18 months | 7002 | 417,728 | 58 | irregular schedule, development side (rehearsal) |
| final_test_irregular | 8 | 18 months | 5002 | 417,728 | 64 | **sealed**, secondary robustness test |
| rep1, rep2, rep3 | 8 each | 18 months | 8001, 8002, 8003 | 417,728 each | 76, 82, 81 | variation between simulated fleets; frozen models only |

Event counts come from the manifests (`data/fleet_v3/<set>/manifest.json`), not estimates. Every chiller directory holds `raw.csv.gz`, `chiller.json` (parameters), `config.json` (full configuration, SHA-256 recorded in the manifest) and ground-truth metadata (fault events, corruption log; **never a model input**).

### The irregular-schedule sets (added after development results)
Approved by the project owner once development showed that the regular spacing alone predicts onsets. Onset gap = 20 d + LogNormal(median 35 d, sigma 1.0), capped at 240 d:
a long tail of healthy periods and no narrow preferred interval. Degradation length (5–35 d), severity, shape, fault types and sensor effects are unchanged, so only the spacing differs
and sensor-based prediction is not made easier. Parameters and seeds were recorded **before** generation (`experiments/registry/irregular_preregistration.json`); no seed, schedule or
chiller was chosen by model performance. The original eight sealed chillers are unchanged and remain the primary test.

Predictability from the schedule alone (no sensor data; simulated gap laws with an analysis seed, `outputs/exp/metrics/schedule_predictability.csv`):

| Schedule | Mean gap (d) | 10th / 50th / 90th percentile | Share of days with an onset within 14 d | AP of "days since last onset" | Lift of the best rule using only that number |
|---|---|---|---|---|---|
| regular, 30–70 d | 50 | 34 / 50 / 66 | 0.28 | 0.77 | 0.48 |
| memoryless-like | 49 | 23 / 41 / 90 | 0.28 | 0.44 | 0.16 |
| irregular | 73 | 30 / 54 / 145 | 0.19 | 0.26 | 0.13 |

So yes: the regular spacing creates predictability that no real plant would offer. The irregular schedule removes most, not all, of it (the 20-day floor after a repair remains).

## 3. Realism and sanity checks (X3, `experiments/diagnostics/pilot_realism.py`; metrics in `outputs/exp/metrics/x3_*`)
| Check | Pilot | Development |
|---|---|---|
| Power × COP identity, max relative error | 8.5e-5 | 8.3e-5 |
| Delivered cooling ≤ capacity (max ratio) | 1.0 | 1.0 |
| Lifecycle overlaps | 0 | 0 |
| Minimum onset-to-onset gap | 31.6 d | 30.3 d |
| Unique chiller seeds | yes | yes |
| Strongest single-signal 24 h AUC for "degrading" | 0.82 (vibration) | 0.82 (COP) |
| Variant A `Power×COP/Load` vs true capacity, correlation | 0.72 | 0.77 |
| Variant B `Power×COP/Load` vs true capacity, correlation | ≈ 0 | ≈ 0 |
| Degradation rows whose efficiency loss lies inside the range of harmless weather dips | 29 % | 29 % |
| Max pairwise correlation of outdoor-temperature anomalies between chillers | 0.23 | 0.29 (mean 0.06) |
| Degradation length (days): mean / min / max | 21.1 / 6 / 34 | 19.8 / 5 / 35 |
| Severity: mean / min / max | 0.75 / 0.52 / 0.94 | 0.74 / 0.47 / 0.96 |

Figures: `outputs/exp/figures/x3_<set>_{fault_lifecycles,fleet_variation,healthy_vs_degraded,shortcut_variants}.png`.

## 4. Known limitations (stated, not hidden)
1. The simulator, not a real plant, defines the physics; fleet diversity is a controlled randomisation of the same model. Results measure how methods behave on this family of simulated chillers.
2. Fault gaps are 30–70 d with a hard 20-day floor, so **time since the last fault carries predictive information** (the calendar baseline remains strong on the uniform fleet; the memoryless set was generated to quantify this). A deployed system on real equipment would not have this regularity.
3. The ranges are assumptions; values outside them (very large plants, other climates, different sensor suites) are untested.
4. Corruption (missing, frozen, spike, duplicate, gap, invalid readings) is injected randomly by the simulator; real data corruption is correlated with equipment and site.
5. The final-test set is isolated by procedure (same machine/user, read-only attribute, code and tests that forbid access), not by physical custody.

## 5. Reproduction
```
.venv/Scripts/python src/generate_fleet.py --set development --n 24 --months 18   # see --help (sets, --schedule uniform|memoryless|irregular, --condition)
.venv/Scripts/python -m pytest tests/test_phase2_fleet.py
```
Seals: `experiments/registry/final_seal.json` (primary, 129 files, digest `2f8cb4fbe5614f1e…`) and `final_seal_irregular.json` (secondary, 129 files, digest `ce283050078ddf3f…`).
The generator refuses to regenerate a sealed set.
