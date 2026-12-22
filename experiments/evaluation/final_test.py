"""THE single evaluation on the sealed sets: final_test (primary, regular schedule) and final_test_irregular (secondary robustness).

Two phases, so that a failure can be told apart from an exposure:
  phase 1 "scoring": read the sealed data, apply every frozen candidate and the ORIGINAL frozen models, save scores and labels. NO metric is computed.
  phase 2 "metrics": compute all metrics from the saved files, write everything to a staging folder, then publish it in one step.
Nothing is fitted, tuned or selected. Once results have been published the evaluation can never run again. A failed attempt may be repeated
only if no result was published, only with --retry "reason", and every attempt is logged in experiments/registry/final_attempts.jsonl.

   python experiments/evaluation/final_test.py --rehearsal          # same code on pilot + irregular_dev (no sealed data)
   python experiments/evaluation/final_test.py                      # the real run; needs final_freeze.json
"""
import argparse, hashlib, json, os, shutil, sys, threading, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "experiments/evaluation"): sys.path.insert(0, str(ROOT / _p))
import joblib, pandas as pd
from phase2 import sealed

REG = ROOT / "experiments" / "registry"
SEALS = {"final_test": "final_seal.json", "final_test_irregular": "final_seal_irregular.json"}
REAL = {"sets": ("final_test", "final_test_irregular"), "work": ROOT / "outputs/exp/final", "results": ROOT / "outputs/exp/metrics", "attempts": REG / "final_attempts.jsonl"}
REHEARSAL = {"sets": ("pilot", "irregular_dev"), "work": ROOT / "outputs/exp/rehearsal", "results": ROOT / "outputs/exp/rehearsal/results",
             "attempts": ROOT / "outputs/exp/rehearsal/attempts.jsonl"}
VARIANTS = ("A", "B")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now(): return time.strftime("%Y-%m-%d %H:%M:%S")


def log_attempt(cfg, **rec):
    cfg["attempts"].parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["attempts"], "a", encoding="utf-8") as f: f.write(json.dumps({"time": now(), "pid": os.getpid(), **rec}) + "\n")


def history(cfg):
    p = cfg["attempts"]
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def may_start(lock, past, retry):
    """Returns None if a run may start, otherwise the reason it may not."""
    if any(r.get("metrics_exposed") or r.get("event") == "finished" for r in past) or (lock and (lock.get("metrics_exposed") or lock.get("status") == "finished")):
        return "results of an earlier run were already published: the evaluation is not repeated"
    if (lock or past) and not retry:
        return "an earlier attempt exists; repeat it only with --retry \"reason\" (allowed because no result was published)"
    return None


def verify_freeze():
    path = sealed.FREEZE
    if not path.exists(): sys.exit("ABORT: no freeze (final_freeze.json) - the sealed sets stay closed")
    frozen = json.loads(path.read_text())
    bad = sealed.verify_hashes(frozen["sha256"])
    if bad: sys.exit(f"ABORT: frozen artefacts changed after the freeze: {bad[:5]}")
    return frozen


def verify_seals():
    for name, file in SEALS.items():
        bad = sealed.verify_hashes(json.loads((REG / file).read_text())["file_sha256"])
        if bad: sys.exit(f"ABORT: sealed data changed ({name}): {len(bad)} files, first {bad[0]}")


class PeakMemory(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.peak = 0.0; self.stop = False
    def run(self):
        import psutil
        p = psutil.Process()
        while not self.stop:
            self.peak = max(self.peak, p.memory_info().rss / 1e9); time.sleep(0.5)


def score_one(set_name, variant, path):
    """Phase 1 for one set and variant: scores and labels to disk. No metric."""
    import score_set
    from phase2 import fleet, frozen_eval as FE, original_eval
    t0 = time.perf_counter()
    frozen = json.loads((REG / f"frozen_candidates_{variant}.json").read_text())
    pipe = joblib.load(ROOT / "outputs/exp/models" / variant / "pipeline.joblib")
    chillers = fleet.load_set(set_name, variant, "P0")
    items = fleet.build_items(chillers, pipe["params"])
    models = score_set.load_models(variant, frozen)
    frozen = {**frozen, "candidates": frozen["candidates"] + original_eval.original_candidates(set_name, variant, chillers, items)}
    scored, timing = FE.score_all(items, chillers, models, frozen)
    payload = {"set": set_name, "variant": variant, "items": FE.slim_items(items), "meta": FE.valmeta(items), "scored": scored,
               "events": {c: chillers[c]["events"] for c in chillers}, "frozen": frozen, "timing": timing, "seconds": time.perf_counter() - t0}
    tmp = path.with_suffix(".tmp"); joblib.dump(payload, tmp, compress=3); tmp.replace(path)


def metrics_one(path, staging, boot):
    """Phase 2 for one saved file: everything is written into the staging folder; nothing is printed."""
    import score_set
    from phase2 import frozen_eval as FE
    t0 = time.perf_counter()
    d = joblib.load(path)
    rows, ev, ch = FE.metrics_all(d["items"], d["meta"], d["scored"], d["events"])
    bt = score_set.bootstrap_rows(d["meta"], d["scored"], d["frozen"], d["variant"], boot)
    tag = f"{d['set']}_{d['variant']}"
    for name, data in (("summary", rows), ("events", ev), ("chillers", ch), ("timing", d["timing"]), ("bootstrap", bt)):
        pd.DataFrame(data).to_csv(staging / f"frozen_{tag}_{name}.csv", index=False)
    return time.perf_counter() - t0


def run(cfg, rehearsal, retry=None, boot=10000, fail_at=None):
    work, results = cfg["work"], cfg["results"]
    lock_path = work / "lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else None
    why = may_start(lock, history(cfg), retry)
    if why: sys.exit("ABORT: " + why)
    frozen = verify_freeze() if (not rehearsal or sealed.FREEZE.exists()) else None
    if not rehearsal: verify_seals()
    elif fail_at is None and frozen is None: print("note: rehearsal without a freeze file")
    for d in (work, work / "scores", results): d.mkdir(parents=True, exist_ok=True)
    attempt = 1 + sum(r.get("event") == "started" for r in history(cfg))
    state = {"status": "scoring", "pid": os.getpid(), "attempt": attempt, "started": now(), "metrics_exposed": False,
             "freeze_sha256": sha(sealed.FREEZE) if frozen else None}

    def save(**kw):
        state.update(kw); lock_path.write_text(json.dumps(state, indent=1))

    save()
    log_attempt(cfg, event="started", attempt=attempt, retry_reason=retry, rehearsal=rehearsal, freeze_sha256=state["freeze_sha256"])
    mem = PeakMemory(); mem.start(); phase = "scoring"; seconds = {}
    try:
        if not rehearsal: sealed.authorize(lock_path)
        files = []
        for set_name in cfg["sets"]:
            for v in VARIANTS:
                path = work / "scores" / f"{set_name}_{v}.joblib"
                t = time.perf_counter(); score_one(set_name, v, path); seconds[f"score {set_name} {v}"] = round(time.perf_counter() - t, 1)
                files.append(path); print(f"scored {set_name} {v} in {seconds[f'score {set_name} {v}']} s", flush=True)
                if fail_at == "scoring": raise RuntimeError("deliberate failure (rehearsal)")
        sealed.revoke()
        phase = "metrics"
        save(status="metrics", score_sha256={p.name: sha(p) for p in files})
        staging = work / "staging"
        if staging.exists(): shutil.rmtree(staging)
        staging.mkdir()
        for p in files:
            seconds[f"metrics {p.stem}"] = round(metrics_one(p, staging, boot), 1); print(f"computed {p.stem} in {seconds[f'metrics {p.stem}']} s", flush=True)
            if fail_at == "metrics": raise RuntimeError("deliberate failure (rehearsal)")
        phase = "publishing"
        save(status="publishing", metrics_exposed=True)        # from here on there is no retry
        for p in sorted(staging.glob("*.csv")): p.replace(results / p.name)
        staging.rmdir()
        mem.stop = True
        out = {p.name: sha(p) for p in sorted(results.glob("frozen_*.csv")) if any(p.name.startswith(f"frozen_{s}_{v}_") for s in cfg["sets"] for v in VARIANTS)}
        save(status="finished", finished=now(), seconds=seconds, peak_memory_gb=round(mem.peak, 2), result_sha256=out)
        log_attempt(cfg, event="finished", attempt=attempt, metrics_exposed=True, result_files=len(out))
    except BaseException as e:
        sealed.revoke(); mem.stop = True
        where = traceback.extract_tb(e.__traceback__)[-1]
        note = f"{type(e).__name__} at {Path(where.filename).name}:{where.lineno}"          # no message: it could carry data values
        save(status="failed", failed_phase=phase, error=note)
        log_attempt(cfg, event="failed", attempt=attempt, phase=phase, error=note, metrics_exposed=state["metrics_exposed"])
        print(f"FAILED in phase '{phase}': {note}")
        sys.exit(2)
    print("finished:", len(state["result_sha256"]), "result files; peak memory", state["peak_memory_gb"], "GB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rehearsal", action="store_true"); p.add_argument("--retry"); p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--fail-at", choices=["scoring", "metrics"], help="rehearsal only: inject a failure")
    a = p.parse_args()
    if not a.rehearsal and (a.fail_at or a.boot != 10000): sys.exit("ABORT: --fail-at and --boot are rehearsal options")
    run(REHEARSAL if a.rehearsal else REAL, a.rehearsal, a.retry, a.boot, a.fail_at)


if __name__ == "__main__":
    main()
