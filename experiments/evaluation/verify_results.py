"""Independent recomputation of published results from the saved scores. Deliberately does NOT use phase2.alerts, evaluation.alert_state
or sklearn's AP: the alert rule, event matching, false-alert denominator and average precision are written again here.
   python experiments/evaluation/verify_results.py --rehearsal     (or without the flag, after the real run)"""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))     # only needed to unpickle the saved files
import joblib, numpy as np, pandas as pd

DAY, MONTH = 96, 30.44


def smooth(score, name):
    span = {"none": None, "ewma6h": 24, "ewma24h": 96}[name]
    return score if span is None else pd.Series(score).ffill().ewm(span=span, adjust=False).mean().to_numpy()


def alert_starts(above, k, close_after, expire_after):
    starts, open_, start, hi, lo = [], False, 0, 0, 0
    for i, a in enumerate(above.tolist()):
        hi, lo = (hi + 1, 0) if a else (0, lo + 1)
        if open_ and (i - start >= expire_after or (i > start and lo >= close_after)): open_ = False
        if not open_ and hi >= k:
            open_, start = True, i; starts.append(i)
    return starts


def events_of(score, m, h, op):
    x = smooth(score, op["smoothing"]); above = np.nan_to_num(x, nan=-np.inf) >= op["threshold"]
    H = h * DAY; starts = alert_starts(above, op["k"], op["close_h"] * 4, H)
    fault, onsets, n = m["fault"], m["onsets"][h], len(m["fault"])
    detected = early = 0; used = set()
    for o in onsets:
        hits = [s for s in starts if 0 < o - s <= H]; used.update(hits)
        if hits:
            detected += 1; early += (o - min(hits)) / DAY >= h / 2
    false = sum(1 for s in starts if fault[s] != 1 and s not in used and s + H <= n)
    return np.array([len(onsets), detected, early, false, len(starts), int(np.sum(m["scored"][h]))])


def average_precision(y, s):
    order = np.argsort(-s, kind="mergesort"); y, s = y[order], s[order]
    tp, seen, prev_recall, ap, total = 0.0, 0, 0.0, 0.0, y.sum()
    i, n = 0, len(y)
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), n - 1]
    cum = np.cumsum(y)
    for e in ends:
        recall = cum[e] / total; ap += (recall - prev_recall) * cum[e] / (e + 1); prev_recall = recall
    return float(ap)


def check(name, a, b, problems, tol=1e-6):
    if not (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol) and not (np.isnan(a) and np.isnan(b)):
        problems.append(f"{name}: recomputed {a} published {b}")


def main(rehearsal):
    work = ROOT / ("outputs/exp/rehearsal" if rehearsal else "outputs/exp/final")
    results = work / "results" if rehearsal else ROOT / "outputs/exp/metrics"
    lock = json.loads((work / "lock.json").read_text())
    problems, checked = [], 0
    if lock["status"] != "finished": problems.append(f"lock status is {lock['status']}")
    for name, h in lock.get("result_sha256", {}).items():
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != h: problems.append(f"result file changed: {name}")
    for name, h in lock.get("score_sha256", {}).items():
        if hashlib.sha256((work / "scores" / name).read_bytes()).hexdigest() != h: problems.append(f"score file changed: {name}")
    for name in lock.get("score_sha256", {}):
        d = joblib.load(work / "scores" / name)
        table = pd.read_csv(results / f"frozen_{d['set']}_{d['variant']}_summary.csv")
        for cname, (cand, scores) in d["scored"].items():
            h = cand["h"]
            ys, ss = [], []
            for m, s in zip(d["meta"], scores):
                ok = m["scored"][h] & ~np.isnan(s); ys.append(m["label"][h][ok]); ss.append(s[ok])
            y, s = np.concatenate(ys).astype(float), np.concatenate(ss).astype(float)
            row = table[(table.candidate == cname) & table.budget.isna()].iloc[0]
            check(f"{name} {cname} AP", average_precision(y, s), row.ap, problems); check(f"{name} {cname} prevalence", y.mean(), row.prevalence, problems); checked += 2
            for budget, op in cand["alert"].items():
                tot = sum(events_of(s_, m, h, op) for m, s_ in zip(d["meta"], scores))
                row = table[(table.candidate == cname) & (table.budget == float(budget))].iloc[0]
                faults, detected, early, false, alerts, scored_rows = tot
                for label, mine, theirs in (("events", faults, row.events), ("detected", detected, row.detected), ("early", early, row.early),
                                            ("false alerts", false, row.false_alerts), ("alerts", alerts, row.alerts),
                                            ("FA per chiller-month", false / (scored_rows / DAY / MONTH), row.fa_per_chiller_month)):
                    check(f"{name} {cname} budget {budget} {label}", float(mine), float(theirs), problems); checked += 1
        print("verified", name, flush=True)
    out = {"checked_values": checked, "problems": problems[:50], "problem_count": len(problems)}
    (work / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "problems" else v[:5]) for k, v in out.items()}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--rehearsal", action="store_true")
    main(p.parse_args().rehearsal)
