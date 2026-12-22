"""The single evaluation of the frozen Original candidate on the two sealed final-test fleets (final_test: regular schedule, final_test_irregular: irregular schedule).

    python phase3/src/submission/sealed_final_eval.py --rehearsal           same code on pilot + irregular_dev (NOT sealed; looked at in Phase 2). Safe to run.
    python phase3/src/submission/sealed_final_eval.py --approved            the real run. Refuses to start unless every precondition below holds.

STATUS: --approved was run ONCE on the sealed sets on 2026-12-22 (19:01-19:08, see sealed/attempts.jsonl), after the owner's written authorisation. It refuses to run again
(precondition 3). The sealed sets must not be scored a second time.

Preconditions checked BEFORE any sealed file is read (any failure stops the run with a message and reads nothing):
  1. phase3/outputs_submission/sealed/OWNER_APPROVAL.txt exists, was written by the owner (not by this project's code), and names both sealed sets.
  2. The frozen candidate is byte-identical to frozen_candidate_manifest.json (forests, alert rules, configuration, feature and alert code, generator, dependencies).
  3. No result of an earlier real run has been published (the evaluation is run once; a failed attempt may be repeated only with --retry "reason", and is logged).
  4. The Phase 2 gate (src/phase2/sealed.py) is opened with the project's own execution lock: it checks experiments/registry/final_freeze.json and that this very
     process holds the lock. The sealed data themselves are then verified against their SHA-256 seals (final_seal.json, final_seal_irregular.json).

What the run does: it LOADS the saved forest and alert rule (nothing is fitted; phase3/src/final_rf.py fit-predict is never called because it would overwrite them),
scores every chiller, writes the prediction file for every timestamp (score, failure probability in percent, alert state), and only then computes the metrics from the
saved scores. Results for variants A and B are kept separate. Nothing is tuned, selected or re-run after the numbers are seen.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# The Random Forest pipeline must not need TensorFlow or Keras: any attempt to import them stops the run with an ImportError (this also keeps the run independent of
# the machine's Smart App Control block on TensorFlow's unsigned files).
sys.modules["tensorflow"] = None
sys.modules["keras"] = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v5"))

import joblib
import numpy as np
import pandas as pd

import frozen_scoring as FS
import evaluate_core as EC
import frozen_manifest
import original_report as OR
import p16_alerts as P16
from phase2 import alerts, sealed

ROOT = FS.ROOT
BASE = ROOT / "phase3" / "outputs_submission" / "sealed"
REAL = {"sets": {"final_test": "regular schedule", "final_test_irregular": "irregular schedule"}, "dir": BASE, "label": "sealed final test (untouched)"}
REHEARSAL = {"sets": {"pilot": "regular schedule", "irregular_dev": "irregular schedule"}, "dir": ROOT / "phase3" / "outputs_submission" / "rehearsal",
             "label": "REHEARSAL on non-sealed fleets (not untouched)"}
APPROVAL = BASE / "OWNER_APPROVAL.txt"
SEALS = {"final_test": "final_seal.json", "final_test_irregular": "final_seal_irregular.json"}
VARIANTS = ("A", "B")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(cfg, **rec):
    cfg["dir"].mkdir(parents=True, exist_ok=True)
    with open(cfg["dir"] / "attempts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now(), "pid": os.getpid(), **rec}) + "\n")


def history(cfg):
    p = cfg["dir"] / "attempts.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def preconditions(cfg, real, retry):
    past = history(cfg)
    if real and any(r.get("event") == "finished" for r in past):
        sys.exit("ABORT: results of an earlier run were published; the evaluation is not repeated")
    if real and past and not retry:
        sys.exit('ABORT: an earlier attempt exists and published nothing; repeat only with --retry "reason"')
    if real:
        if not APPROVAL.exists() or not all(s in APPROVAL.read_text(encoding="utf-8") for s in REAL["sets"]):
            sys.exit(f"ABORT: {APPROVAL.relative_to(ROOT)} is missing or does not name both sealed sets. The owner writes it; no sealed file has been read.")
    for v in VARIANTS:
        FS.verify_frozen(v)
    frozen_manifest_bad = [k for k, h in json.loads(frozen_manifest.MANIFEST.read_text())["files"].items() if frozen_manifest.sha256(ROOT / k) != h]
    if frozen_manifest_bad:
        sys.exit(f"ABORT: frozen candidate changed: {frozen_manifest_bad[:5]}")


def open_gate(cfg):
    """Real run only: open the project's own gate for this process, then check the sealed data against their seals."""
    lock = cfg["dir"] / "lock.json"
    lock.write_text(json.dumps({"status": "scoring", "pid": os.getpid(), "started": now()}))
    sealed.authorize(lock)
    for name, file in SEALS.items():
        bad = sealed.verify_hashes(json.loads((ROOT / "experiments" / "registry" / file).read_text())["file_sha256"])
        if bad:
            sys.exit(f"ABORT: sealed data changed ({name}): {len(bad)} files, first {bad[0]}")


def prediction_frame(variant, containers, rule):
    frames = []
    for c in containers:
        u = alerts.make_unit(0, c["chiller"], c["score"], c["fault"], c["onsets"], c["label"], c["scored"], 14)
        above = np.nan_to_num(u["score"][rule["smoothing"]], nan=-np.inf) >= rule["threshold"]
        starts, state = P16.with_cooldown(above, rule["consecutive_rows"], int(rule["close_hours"] * 4), int(rule["expiry_days"] * 96), 0)
        new = np.zeros(len(above), int)
        new[np.asarray(starts, int)] = 1
        frames.append(pd.DataFrame({"timestamp": c["timestamps"], "set": c["set"], "variant": variant, "chiller": c["chiller"], "label_14d": c["label"].astype(int),
                                    "fault": c["fault"], "scored": c["scored"].astype(int), "score": c["score"], "failure_probability_percent": 100 * c["score"],
                                    "alert_open": np.asarray(state, int), "new_alert": new}))
    return pd.concat(frames, ignore_index=True)


def compute_metrics(cfg, variant, containers):
    """Step 2 for one variant, from saved scores only (no sealed scoring happens here)."""
    rule = FS.frozen_rule(variant)
    events_dir_of = lambda st: ROOT / "data" / "fleet_v3" / st / f"variant_{variant}"
    win, alr, evs, per = EC.fleet_rows({"final": containers}, {"final": {7: rule}}, {"final": OR.SUBMITTED}, cfg["label"], "frozen rule", events_dir_of, expiries=(7,))
    leads = OR.lead_rows(pd.DataFrame(evs), None)
    for name, frame in (("window", win), ("alert", alr), ("events", evs), ("per_chiller", per), ("lead_times", leads)):
        pd.DataFrame(frame).assign(variant=variant).to_csv(cfg["dir"] / f"{name}_{variant}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--approved", action="store_true")
    ap.add_argument("--retry", default=None)
    ap.add_argument("--metrics-only", action="store_true", help="recompute the metric tables from the saved scores; scores nothing, reads no sealed score input")
    args = ap.parse_args()
    real = args.approved
    cfg = REAL if real else REHEARSAL
    if args.metrics_only:
        for v in VARIANTS:
            compute_metrics(cfg, v, joblib.load(cfg["dir"] / f"scored_{v}.joblib"))
        log(cfg, event="metrics_recomputed_from_saved_scores")
        print("metrics recomputed from saved scores ->", cfg["dir"].relative_to(ROOT))
        return
    preconditions(cfg, real, args.retry)
    cfg["dir"].mkdir(parents=True, exist_ok=True)
    log(cfg, event="started", mode="real" if real else "rehearsal", retry=args.retry)
    if real:
        open_gate(cfg)
    try:
        # step 1: score and save; no metric is computed or printed
        scored = {}
        for v in VARIANTS:
            scored[v] = FS.score_sets(v, tuple(cfg["sets"]), cfg["sets"])
            joblib.dump(scored[v], cfg["dir"] / f"scored_{v}.joblib", compress=3)
            pred = prediction_frame(v, scored[v], FS.frozen_rule(v))
            for st, part in pred.groupby("set"):
                part.to_csv(cfg["dir"] / f"predictions_{st}_{v}.csv.gz", index=False)
        log(cfg, event="scores_saved")
    except BaseException as e:
        log(cfg, event="failed", phase="scoring", error=repr(e)[:300])
        raise
    finally:
        if real:
            sealed.revoke()
    try:
        # step 2: metrics from the saved scores, variants separately. A failure here does not make a new scoring run necessary: use --metrics-only.
        for v in VARIANTS:
            compute_metrics(cfg, v, scored[v])
        log(cfg, event="finished")
    except BaseException as e:
        log(cfg, event="failed", phase="metrics", error=repr(e)[:300], note="scores are saved; rerun with --metrics-only, not a new scoring run")
        raise
    print("done:", cfg["label"], "->", cfg["dir"].relative_to(ROOT))


if __name__ == "__main__":
    main()
