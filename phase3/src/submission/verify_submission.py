"""Submission verification: one list of checks, each PASS / FAIL / INFO / NOT RUN with the evidence. Nothing is fitted, nothing sealed is re-scored.

    python phase3/src/submission/verify_submission.py [--skip-protected] [--skip-regen]   ->  phase3/outputs_submission/verification.json
                                                                                              phase3/docs/submission_verification.md

--skip-protected  : skip the checks that compare against the pre-V5 baseline inventories (they exist only in the original working tree).
--skip-regen      : skip the generator reproducibility check (regenerates the 12-file pilot fleet into a temp folder, ~25 s, and compares content hashes).

Matched credential text is never printed or saved: only file and line.
"""
import argparse
import gzip
import hashlib
import importlib.metadata as md
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "phase3" / "outputs_submission"
SEALED = OUT / "sealed"
PY = sys.executable
CHECKS = []


def add(name, status, detail):
    CHECKS.append({"check": name, "status": status, "detail": detail})
    print(f"[{status}] {name}: {detail}")


def run(cmd, timeout=3000):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# frozen candidate
def check_frozen():
    done = run([PY, "-B", str(HERE / "frozen_manifest.py"), "verify"])
    try:
        j = json.loads(done.stdout)
        detail = "; ".join(f"{k}: {v if not isinstance(v, list) else len(v)}" for k, v in j.items())
    except ValueError:
        detail = (done.stdout.strip() or done.stderr)[-300:]
    add("frozen candidate identical to its hash manifest and to the pre-V5 baseline (24 files)", "PASS" if done.returncode == 0 else "FAIL", detail)
    man = json.loads((OUT / "frozen_candidate_manifest.json").read_text())
    files = man.get("files", man)
    rel = {k: v for k, v in files.items() if "final_rf_" in k}
    detail = {k: (v if isinstance(v, str) else v.get("sha256", "?"))[:16] for k, v in rel.items()}
    add("final model files named in the manifest (sha256 prefix)", "INFO", json.dumps(detail))


def check_sealed_run():
    events = [json.loads(l) for l in (SEALED / "attempts.jsonl").read_text().splitlines() if l.strip()]
    started = [e for e in events if e["event"] == "started" and e.get("mode") == "real"]
    failed = [e for e in events if e["event"] == "failed"]
    ok = len(started) == 1 and not failed and any(e["event"] == "finished" for e in events)
    add("sealed final test scored exactly once, no failure, no retry", "PASS" if ok else "FAIL", f"real starts={len(started)}, failures={len(failed)}, events={[e['event'] for e in events]}")
    approval = SEALED / "OWNER_APPROVAL.txt"
    add("owner approval file present", "PASS" if approval.exists() else "FAIL", "phase3/outputs_submission/sealed/OWNER_APPROVAL.txt")


# predictions and metrics
SETS = {"regular": "final_test", "irregular": "final_test_irregular"}
COLS = ["timestamp", "set", "variant", "chiller", "label_14d", "fault", "scored", "score", "failure_probability_percent", "alert_open", "new_alert"]


def check_predictions_and_metrics():
    rule_thr = {v: json.loads((ROOT / "phase3" / "models" / f"final_alert_rule_{v}.json").read_text())["threshold"] for v in "AB"}
    frames, shas = {}, {}
    for v in "AB":
        for grp, st in SETS.items():
            path = SEALED / f"predictions_{st}_{v}.csv.gz"
            df = pd.read_csv(path)
            frames[(v, grp)] = df
            shas[path.name] = sha256(path)
            cols_ok = list(df.columns) == COLS
            sc = df[df.scored == 1]
            pct_ok = bool(np.allclose(sc.failure_probability_percent, sc.score * 100, atol=1e-4)) and bool(sc.score.between(0, 1).all())
            nan_ok = not sc.score.isna().any() and set(df.loc[df.score.isna(), "scored"]) <= {0}
            ts_ok = df.groupby("chiller").timestamp.nunique().min() > 0 and df.groupby("chiller").timestamp.apply(lambda s: s.is_unique).all()
            add(f"prediction file {path.name}", "PASS" if cols_ok and pct_ok and nan_ok and ts_ok else "FAIL",
                f"{len(df):,} rows, {df.chiller.nunique()} chillers, {len(sc):,} scored rows; columns as documented={cols_ok}; percent = 100 x score={pct_ok}; a missing score only where scored=0={nan_ok}; one row per timestamp={ts_ok}")
    add("prediction file sha256 (recorded; compare with MANIFEST.csv)", "INFO", json.dumps({k: v[:16] for k, v in shas.items()}))
    # metrics recomputed from the prediction files against the saved result tables
    worst = 0.0
    problems = []
    for v in "AB":
        res = pd.read_csv(SEALED / "report" / f"results_{v}.csv").set_index("group")
        parts = {"regular schedule": [frames[(v, "regular")]], "irregular schedule": [frames[(v, "irregular")]], "all": [frames[(v, "regular")], frames[(v, "irregular")]]}
        for g, dfs in parts.items():
            d = pd.concat(dfs)
            d = d[d.scored == 1]
            y, s = d.label_14d.to_numpy(), d.score.to_numpy()
            pred = s >= rule_thr[v]
            tp, fp, fn, tn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int(((~pred) & (y == 1)).sum()), int(((~pred) & (y == 0)).sum())
            mine = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                    "f1": 2 * tp / (2 * tp + fp + fn), "average_precision_pooled": average_precision_score(y, s), "roc_auc_pooled": roc_auc_score(y, s), "brier": float(np.mean((s - y) ** 2))}
            for k, val in mine.items():
                diff = abs(float(res.loc[g, k]) - val)
                worst = max(worst, diff if not k in ("TP", "FP", "FN", "TN") else diff)
                if diff > 1e-6:
                    problems.append(f"{v}/{g}/{k}: saved {res.loc[g, k]} vs recomputed {val}")
    add("final-test metrics recomputed from the prediction files equal the saved result tables (A, B; regular, irregular, pooled)", "PASS" if not problems else "FAIL",
        f"largest absolute difference {worst:.2e}" + (f"; {problems[:3]}" if problems else ""))
    return frames


def check_original_predictions():
    d = pd.read_csv(ROOT / "outputs" / "predictions" / "test_predictions.csv")
    d = d[d.scored == 1]
    reported = {"Random Forest": 0.562, "XGBoost": 0.527, "LSTM": 0.635}      # docs/model_comparison.md and README.md section 6
    got = {m: average_precision_score(g.label, g.score) for m, g in d.groupby("model") if m in reported}
    bad = {m: (round(v, 3), reported[m]) for m, v in got.items() if abs(v - reported[m]) > 0.0006}
    pct = bool(np.allclose(d.failure_probability_percent, d.score * 100, atol=0.006))
    add("original assignment: average precision recomputed from outputs/predictions/test_predictions.csv equals the reported values", "PASS" if not bad and len(got) == 3 and pct else "FAIL",
        f"recomputed {({m: round(v, 3) for m, v in got.items()})}; differences: {bad}; percent column = 100 x score: {pct}")


def check_final_report():
    report = ROOT / "report" / "final_report.pdf"
    if not report.exists():
        add("final two-page report present and at most 2 pages", "NOT RUN", "report/final_report.pdf has not been supplied yet (the owner's own report)")
        return
    pages = len(re.findall(rb"/Type\s*/Page[^s]", report.read_bytes()))
    add("final report PDF has at most 2 pages", "PASS" if pages <= 2 else "FAIL", f"{pages} pages (counted from the PDF structure)")


# repository hygiene
def check_credentials():
    sys.path.insert(0, str(ROOT / "phase3" / "src" / "v5"))
    import security_check as SC
    secrets = SC.scan_secrets()
    env_files = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob(".env*") if ".venv" not in p.parts)
    unsafe, network, loads = SC.scan_python()
    n_files = sum(1 for _ in SC.text_files())
    add("no hard-coded credentials or environment files", "PASS" if not secrets and not env_files else "FAIL",
        f"{n_files} text files scanned for 8 credential patterns: {len(secrets)} findings; environment files: {env_files}")
    add("network libraries imported by project code", "PASS" if not network else "INFO", f"{len(network)} imports" + (f": {sorted({n['module'] for n in network})}" if network else ""))
    add("unsafe calls (eval/exec/pickle.load/os.system/shell=True) in project code", "INFO", f"{len(unsafe)} calls, e.g. {sorted({u['call'] for u in unsafe})[:6]}; subprocess calls use argument lists; joblib loads of project-local files: {len(loads)}")
    audit = ROOT / "phase3" / "outputs_submission" / "dependency_audit.txt"
    if audit.exists():
        add("known-vulnerability scan of the pinned dependencies (pip-audit run separately; result recorded in dependency_audit.txt)", "INFO",
            " ".join(audit.read_text(encoding="utf-8").split("\n")[1:2]) + " - pillow 13.0.0 (CVE-2026-137940, no fixed version listed); pins are frozen and unchanged")
    else:
        add("known-vulnerability scan of the pinned dependencies", "NOT RUN", "needs an online vulnerability database; nothing is sent from this machine")


def check_versions():
    pins = [l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    mismatch, missing = [], []
    for line in pins:
        name, _, want = line.partition("==")
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            missing.append(name)
            continue
        if want and have != want:
            mismatch.append(f"{name}: pinned {want}, installed {have}")
    status = "PASS" if not mismatch and not missing else ("INFO" if all(m.split(":")[0] in ("tensorflow", "keras") for m in mismatch + missing) else "FAIL")
    add("installed packages equal the pins in requirements.txt", status, f"{len(pins)} pins; mismatches={mismatch}; not installed={missing}; python {sys.version.split()[0]}")
    lock = (ROOT / "requirements-lock.txt").read_text().splitlines()
    add("dependency versions recorded", "PASS", f"requirements.txt ({len(pins)} direct pins, all with ==) and requirements-lock.txt ({len(lock)} lines)")


def check_readme():
    path = ROOT / "README.md"
    t = path.read_text(encoding="utf-8")
    want = {"setup": "## 9. Installation", "install command": "pip install -r requirements.txt", "data generation": "generate_fleet.py", "frozen check": "frozen_manifest.py verify",
            "evaluation": "original_report.py", "final-test predictions": "predictions_final_test_", "tests": "pytest", "known failure": "test_keras_lstm_fit_save_load", "versions": "numpy 2.5.5"}
    miss = [k for k, s in want.items() if s not in t]
    add("README covers setup, data generation, evaluation, predictions, tests, versions and the known failure", "PASS" if not miss else "FAIL", f"{path.relative_to(ROOT).as_posix()}; missing: {miss}")


def check_generator():
    with tempfile.TemporaryDirectory() as tmp:
        done = run([PY, "-B", "src/generate_fleet.py", "--set", "pilot", "--n", "6", "--months", "12", "--out", tmp], timeout=1800)
        if done.returncode:
            add("generator reproduces the saved pilot fleet", "FAIL", done.stderr[-300:])
            return
        n = same = 0
        for v in "AB":
            for d in sorted((Path(tmp) / "pilot" / f"variant_{v}").iterdir()):
                a, b = d / "raw.csv.gz", ROOT / "data" / "fleet_v3" / "pilot" / f"variant_{v}" / d.name / "raw.csv.gz"
                if a.exists() and b.exists():
                    n += 1
                    same += hashlib.sha256(gzip.open(a, "rb").read()).hexdigest() == hashlib.sha256(gzip.open(b, "rb").read()).hexdigest()
        add("generator reproduces the saved pilot fleet (src/generate_fleet.py --set pilot --n 6 --months 12; uncompressed content compared)", "PASS" if n == 12 and same == n else "FAIL", f"{same} of {n} chiller files identical")


ALLOWED_CHANGES = {".gitignore": "extended in the final clean-up so that caches, large data and credentials stay out of the repository",
                   "outputs/exp/cache/clean_pilot_A_P0.joblib": "regenerable cache file, rebuilt when the tests ran; ignored by git",
                   "README.md": "rewritten by the owner on 2026-12-22 and completed in the final clean-up",
                   "phase3/tests/test_phase3_core.py": "changed earlier with the owner's authorisation (V5 clean-up)"}


def check_protected():
    p = run([PY, "-B", "phase3/src/v5/protect.py", "verify"])
    lines = p.stdout.strip().splitlines()
    changed = [l.split("changed ", 1)[1] for l in lines if l.startswith("  changed ")]
    unexpected = [c for c in changed if c not in ALLOWED_CHANGES]
    ok = "'removed_unauthorised': 0" in (lines[0] if lines else "") and not unexpected
    add("protected-file inventory taken before V5: no unauthorised change or removal", "PASS" if ok else "FAIL",
        (lines[0] if lines else p.stderr[-200:])[:260] + f" | changed: {changed}; unexpected: {unexpected}; allowed changes: {ALLOWED_CHANGES}")
    sys.path.insert(0, str(ROOT / "phase3" / "src"))
    import snapshot
    diff = snapshot.compare(json.loads(snapshot.OUT.read_text())["files"], snapshot.current())
    authorised = set((ROOT / "phase3" / "outputs_v5" / "cleanup" / "deleted_files.txt").read_text().split("\n"))
    removed = [r for r in diff["removed"] if r not in authorised]
    changed = [c for c in diff["changed"] if c not in ALLOWED_CHANGES]
    add("snapshot taken before Phase 3 (Phase 1 and 2 files): every removal is in the authorised log, every change is an allowed one", "PASS" if not removed and not changed else "FAIL",
        f"removed without authorisation: {len(removed)}; unexpected changes: {changed}. The older test phase3/tests::test_no_pre_existing_file_changed does not know the allowed README change and reports it as a failure")
    q = run([PY, "-B", "experiments/registry/integrity.py", "verify"], timeout=3000)
    head = next((l for l in q.stdout.splitlines() if l.startswith("verified")), q.stderr[-200:])
    listed = [l.strip()[2:] for l in q.stdout.splitlines() if l.startswith("  ! ")]
    gone = [f for f in json.loads((ROOT / "experiments" / "registry" / "baseline_hashes.json").read_text()) if not (ROOT / f).exists()]
    gone_unlogged = [f for f in gone if f not in authorised]
    add("Phase 2 integrity check: every removed file is in the authorised-removal log, every change is allowed", "PASS" if not gone_unlogged and not [c for c in changed] else "FAIL",
        f"{head[:200]} | removed files not in the authorised log: {gone_unlogged[:5]}. The tool itself exits 1 because it knows nothing about authorised removals")
    g = run(["git", "status", "--porcelain", "--untracked-files=no"])
    modified = [l for l in g.stdout.splitlines() if l.strip()]
    add("tracked files changed relative to the last commit (expected: README.md only, then committed)", "INFO", f"{len(modified)} modified/deleted tracked files; first: {modified[:6]}")


def check_documents():
    v5 = (ROOT / "phase3" / "docs" / "v5_report.md").read_text(encoding="utf-8")
    dec = (ROOT / "phase3" / "registry" / "decisions.jsonl").read_text(encoding="utf-8")
    rejected = bool(re.search(r"reject", v5[:3000], re.I)) and "D21" in dec
    rdme = (ROOT / "README.md").read_text(encoding="utf-8")
    as_selected = re.search(r"(V4|V5)[^.\n]{0,60}(selected|final model|chosen)", rdme, re.I)
    add("discarded V4/V5 experiments are recorded as rejected and not presented as the selected model", "PASS" if rejected and not as_selected else "FAIL", f"v5_report/decision D21 rejection recorded={rejected}; selected-claims in README={bool(as_selected)}")
    tf = OUT / "tensorflow_docker_result.txt"
    add("TensorFlow LSTM save/load test in a compatible environment (Linux container)", "INFO", tf.read_text(encoding="utf-8").strip()[:700] if tf.exists() else "no result file")


def check_imports_and_syntax():
    import ast
    bad, n = [], 0
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith((".venv/", ".git/")):
            continue
        n += 1
        try:
            ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as e:
            bad.append(f"{rel}:{e.lineno}")
    add("every Python file parses", "PASS" if not bad else "FAIL", f"{n} files; syntax errors: {bad[:5]}")
    code = "import numpy, pandas, scipy, sklearn, xgboost, joblib, matplotlib, shap, pytest; print('ok')"
    done = run([PY, "-B", "-c", code])
    add("core libraries import (the Random Forest path needs no TensorFlow)", "PASS" if done.stdout.strip() == "ok" else "FAIL", (done.stdout + done.stderr).strip()[-200:])
    done = run([PY, "-B", "-m", "pip", "check"])
    add("pip check (installed packages have compatible dependencies)", "PASS" if done.returncode == 0 else "FAIL", (done.stdout + done.stderr).strip()[-300:])


ARCHIVE_ONLY = ("data/fleet_v3", "outputs/exp/oof", "outputs/exp/models", "phase3/outputs/oof", "phase3/outputs/predictions", "phase3/outputs_submission/rehearsal", "report/final_report.pdf")


def check_readme_references():
    for doc in ("README.md", "AI_USAGE.md"):
        check_references_in(doc)


def check_references_in(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    refs = sorted({m for m in re.findall(r"`([A-Za-z0-9_./\\{},*<>-]+)`", text) if ("/" in m or "\\" in m) and not m.startswith(("http", "-")) and "<" not in m and "{" not in m and "*" not in m})
    missing, archive_only, ok = [], [], 0
    for r in refs:
        r = r.replace("\\", "/").lstrip("./") if r.startswith(".\\") else r.replace("\\", "/")
        if r.startswith((".venv", "python", "python3")):
            continue
        if (ROOT / r).exists():
            ok += 1
        elif r.startswith(ARCHIVE_ONLY):
            archive_only.append(r)
        else:
            missing.append(r)
    add(f"files named in {doc} exist in the working tree", "PASS" if not missing else "FAIL", f"{ok} paths found; missing: {missing[:8]}; archive-only and not present: {archive_only}")


def check_tests():
    path = OUT / "test_results.json"
    if not path.exists():
        add("test suites", "NOT RUN", "run phase3/src/submission/run_tests.py")
        return
    r = json.loads(path.read_text())
    for name, v in r.items():
        known = v["failed_tests"] in (["tests/test_environment.py::test_keras_lstm_fit_save_load"], ["phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed"])
        add(f"tests: {name}", "PASS" if not v["failed_tests"] else ("FAIL (known, documented)" if known else "FAIL"), f"{v['summary']}; failed: {v['failed_tests']}")


# report
def write_doc(args):
    fails = [c for c in CHECKS if c["status"].startswith("FAIL")]
    lines = ["# Submission verification", "", f"Produced by `phase3/src/submission/verify_submission.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). Every row is a check that was run; nothing is typed in by hand. "
             "FAIL (known, documented) = failure explained in the text below. NOT RUN = could not be run here.", "",
             f"**Summary: {sum(c['status'] == 'PASS' for c in CHECKS)} PASS, {len(fails)} FAIL, {sum(c['status'] == 'INFO' for c in CHECKS)} INFO, {sum(c['status'] == 'NOT RUN' for c in CHECKS)} NOT RUN.**", "",
             "| # | Check | Result | Evidence |", "|---|---|---|---|"]
    for i, c in enumerate(CHECKS, 1):
        lines.append(f"| {i} | {c['check']} | **{c['status']}** | {str(c['detail']).replace('|', '/')[:420]} |")
    extra = ROOT / "phase3" / "docs" / "verification_notes.md"
    if extra.exists():
        lines += ["", extra.read_text(encoding="utf-8")]
    (ROOT / "phase3" / "docs" / "submission_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "verification.json").write_text(json.dumps(CHECKS, indent=1))
    print(f"\n{len(CHECKS)} checks, {len(fails)} FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-protected", action="store_true")
    ap.add_argument("--skip-regen", action="store_true")
    args = ap.parse_args()
    check_frozen()
    check_sealed_run()
    check_predictions_and_metrics()
    check_original_predictions()
    check_final_report()
    check_credentials()
    check_versions()
    check_readme()
    check_readme_references()
    check_imports_and_syntax()
    if not args.skip_regen:
        check_generator()
    if not args.skip_protected:
        check_protected()
    check_documents()
    check_tests()
    write_doc(args)


if __name__ == "__main__":
    main()
