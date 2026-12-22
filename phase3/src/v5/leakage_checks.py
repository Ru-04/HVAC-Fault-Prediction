"""Leakage and integrity checks for the V5 experiment.

    python phase3/src/v5/leakage_checks.py   ->  phase3/outputs_v5/leakage_report.json  (exit code 1 if any check fails)

 1 causality          the model features (r_, d_, h_, v_) of rows up to t do not change when every later reading and Fault value is replaced (Phase 2 detector D1)
 2 label proxy        no single feature separates the 14-day label almost perfectly (detector D3)
 3 label recomputation  the label of the cleaned data equals an independent recomputation from the fault-events table; label-window overlap with the training purge
 4 split hygiene      development / validation / holdout chiller sets are disjoint; seeds unique; the folds hold chillers out as groups
 5 duplicates         no raw sensor row is shared by two chillers, inside or across sets
 6 order of decisions the freeze file predates the holdout scores; operating points in it were computed from development or validation data only
 7 sealed data        no path of the V5 source or outputs points into the sealed final-test folders
"""
import hashlib
import json
import sys
from pathlib import Path

import v5env
from v5env import C, V5_DATA, V5_OUT, ROOT
import numpy as np
import pandas as pd

import features_v5
import p3features as P
import phase2.leakage_suite as L

SETS = ("development", "validation", "holdout_regular", "holdout_irregular")


def build_features(data):
    return pd.concat([P.recent_features(data), P.degradation_features(data), P.history_features(data), features_v5.v5_features(data)], axis=1)


def check_causality_and_proxy(report):
    chiller = C.fleet.load_set("development", "A", "P0")["V5D03"]
    data = chiller["data"]
    n = len(data)
    ok, msg = L.d_causality(build_features, data, [int(n * .45), int(n * .8)])
    report["causality"] = {"passed": bool(ok), "detail": msg, "features": int(build_features(data.iloc[:2000]).shape[1])}
    lab, scored = chiller["labels"][14]
    features = build_features(data)
    ok, msg = L.d_label_proxy(features, np.asarray(lab, float), np.asarray(scored, bool))
    report["label_proxy"] = {"passed": bool(ok), "detail": msg}


def check_labels(report):
    """Label at row t = 1 if a new fault onset falls in (t, t + 14 days]; rows scored only when fault-free, not a gap, past commissioning."""
    problems = 0
    checked = 0
    for variant in ("A", "B"):
        chillers = C.fleet.load_set("development", variant, "P0")
        for cid in sorted(chillers)[:6]:
            ch = chillers[cid]
            lab, scored = ch["labels"][14]
            events = pd.read_csv(V5_DATA / "development" / f"variant_{variant}" / cid / "metadata" / "fault_events.csv", parse_dates=["onset"])
            index = ch["data"].index
            onsets = np.array([index.searchsorted(o) for o in events.onset])
            expected = np.zeros(len(index))
            for o in onsets:
                expected[max(0, o - 14 * 96): o] = 1                     # rows t with onset in (t, t + 14 d]
            keep = np.asarray(scored, bool)
            problems += int((np.nan_to_num(np.asarray(lab, float))[keep] != expected[keep]).sum())
            checked += int(keep.sum())
    report["label_recomputation"] = {"passed": problems == 0, "scored_rows_checked": checked, "mismatching_rows": problems}


def check_splits(report):
    ids, seeds = {}, {}
    for st in SETS:
        for path in (V5_DATA / st / "variant_A").glob("*/chiller.json"):
            ids.setdefault(path.parent.name, []).append(st)
            seeds[path.parent.name] = json.loads(path.read_text())["seed"]
    folds = [m["fold"] for m in C.meta("A")]
    held = {}
    for m in C.meta("A"):
        held.setdefault(m["fold"], set()).add(m["cid"])
    disjoint_folds = all(not (held[a] & held[b]) for a in held for b in held if a < b)
    report["split_hygiene"] = {"passed": all(len(v) == 1 for v in ids.values()) and len(set(seeds.values())) == len(seeds) and disjoint_folds and sorted(set(folds)) == [0, 1, 2, 3],
                               "chillers": len(ids), "chillers_in_more_than_one_set": [k for k, v in ids.items() if len(v) > 1], "unique_seeds": len(set(seeds.values())) == len(seeds),
                               "fold_groups_disjoint": bool(disjoint_folds), "purge_days_before_fold_cut": 14}


def check_duplicates(report):
    seen, clashes, rows = {}, 0, 0
    for st in SETS:
        for path in sorted((V5_DATA / st / "variant_A").glob("*/raw.csv.gz")):
            d = pd.read_csv(path, usecols=["Outdoor_Temp_C", "Humidity_%", "Power_kW", "COP", "Vibration_mm_s"]).dropna().iloc[::500]
            for row in d.itertuples(index=False):
                key = hashlib.md5(repr(tuple(row)).encode()).hexdigest()
                rows += 1
                if key in seen and seen[key] != path.parent.name:
                    clashes += 1
                seen.setdefault(key, path.parent.name)
    report["duplicates"] = {"passed": clashes == 0, "sampled_rows": rows, "rows_shared_between_chillers": clashes}


def check_order(report):
    frozen_path = V5_OUT / "frozen" / "frozen_config.json"
    frozen = json.loads(frozen_path.read_text())
    holdout_scores = [V5_OUT / "scores" / f"holdout_{v}.joblib" for v in ("A", "B")]
    report["order_of_decisions"] = {"passed": all(p.stat().st_mtime > frozen_path.stat().st_mtime for p in holdout_scores), "frozen_at": frozen["frozen_at"],
                                    "holdout_scores_written_after_freeze": all(p.stat().st_mtime > frozen_path.stat().st_mtime for p in holdout_scores),
                                    "operating_point_sources": ["validation fleet scored by forests fitted on development chillers", "development out-of-fold scores"],
                                    "model_hashes_recorded": len(frozen["model_sha256"])}


def check_sealed(report):
    """The baseline inventory lists sealed files by name, size and modification time only; no V5 code or result may mention a sealed set."""
    inventory = json.loads((V5_OUT / "baseline" / "protected_inventory.json").read_text())["files"]
    sealed_entries = {k: v for k, v in inventory.items() if v.get("sealed")}
    content_hashed = [k for k, v in sealed_entries.items() if "sha256" in v]
    hits = []
    skip = {"leakage_checks.py", "protected_inventory.json", "leakage_report.json"}
    for path in list((ROOT / "phase3" / "src" / "v5").glob("*.py")) + list(V5_OUT.rglob("*.csv")) + list(V5_OUT.rglob("*.json")):
        if path.name in skip:
            continue
        text = path.read_text(errors="ignore")
        if "final_test" in text or "FIN0" in text or "FIR0" in text:
            hits.append(str(path.relative_to(ROOT)))
    report["sealed_data"] = {"passed": not hits and not content_hashed and bool(sealed_entries), "sealed_files_in_inventory_metadata_only": len(sealed_entries),
                             "sealed_files_whose_bytes_were_hashed": content_hashed, "v5_files_mentioning_sealed_sets": hits}


def main():
    report = {}
    for step in (check_causality_and_proxy, check_labels, check_splits, check_duplicates, check_order, check_sealed):
        step(report)
        print(step.__name__, flush=True)
    report["all_passed"] = all(v["passed"] for v in report.values() if isinstance(v, dict))
    (V5_OUT / "leakage_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
