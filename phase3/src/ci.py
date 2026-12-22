"""Bootstrap intervals over chillers for the systems that matter in the report (brief section 21).
   python phase3/src/ci.py [source:name ...]  ->  phase3/outputs/report/intervals.csv
Without arguments: the saved Phase 2 models, the calendar rule and hybrid, and every change the rules did not reject.
The 24 development chillers are resampled 2000 times. Operating points are the nested ones and stay fixed, so the intervals
show equipment-to-equipment variation only, not the variation of choosing the threshold or of training. AP uses 2000 score
bins. Differences are paired (same resampled chillers) against the control of the same model kind."""
import sys
import numpy as np, pandas as pd
import p3common as C
import p3run
from phase2 import alerts

B, BINS = 2000, 2000
SAVED = ("rf", "xgb", "lr", "lstm", "hybrid", "calendar")


def scores_of(variant, source, name):
    if name in SAVED:
        return C.scores(variant, name)
    if name.startswith("control__"):
        return C.scores(variant, name.split("__")[1])
    if name.startswith("specific_"):
        import p08_p12
        head, kind = name.split("__")
        return p08_p12.combine(variant, kind, head.split("_")[1])
    return p3run.load(variant, name)


def per_unit(variant, sc):
    """AP histograms [unit, bin] and nested alert statistics [budget][unit, stat]."""
    rs = C.rows(variant, sc)
    edges = np.unique(np.quantile(np.concatenate([r[1] for r in rs]), np.linspace(0, 1, BINS + 1)[1:-1]))
    pos = np.zeros((len(rs), len(edges) + 1)); neg = np.zeros_like(pos)
    for i, (y, s) in enumerate(rs):
        code = np.searchsorted(edges, s, side="right")
        pos[i] = np.bincount(code[y == 1], minlength=len(edges) + 1); neg[i] = np.bincount(code[y == 0], minlength=len(edges) + 1)
    folds = np.array([m["fold"] for m in C.meta(variant)])
    us = C.units(variant, sc)
    cl, stats, f1 = C.alert_stats(us)
    tots = {b: C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, b))[0] for b in p3run.BUDGETS}
    return pos, neg, tots


def ap_from(pos, neg):
    """pos, neg: [resample, bin] counts, bins in increasing score."""
    tp = np.cumsum(pos[:, ::-1], axis=1); fp = np.cumsum(neg[:, ::-1], axis=1)
    precision = tp / np.maximum(tp + fp, 1)
    return (precision * pos[:, ::-1]).sum(axis=1) / tp[:, -1]


def samples(unit, weight):
    pos, neg, tots = unit
    out = {"ap": ap_from(weight @ pos, weight @ neg)}
    for b, t in tots.items():
        s = weight @ t
        g = lambda n: s[:, C.col(n)]
        true = g("detected") + g("duplicate")
        out[b] = {"early_share": g("early") / np.maximum(g("faults"), 1), "detected_share": g("detected") / np.maximum(g("faults"), 1),
                  "alert_precision": true / np.maximum(true + g("false"), 1), "fa": g("false") / np.maximum(g("scored_rows") / 96 / alerts.DAYS_PER_MONTH, 1e-9)}
    return out


def interval(x):
    return float(np.quantile(x, .025)), float(np.quantile(x, .975))


def default_items():
    items = [("p06", f"control__{k}") for k in ("rf", "xgb", "lr")] + [("p10", "control__lstm")] + [("p04", n) for n in SAVED]
    vp = C.OUT / "verdicts.csv"
    if vp.exists():
        v = pd.read_csv(vp)
        items += [(r.source, r.name) for r in v[v.rule_v2 != "rejected"].itertuples() if r.source != "ensembles"]
    return items


def main(args):
    items = [tuple(a.split(":", 1)) for a in args] if args else default_items()
    out = C.out_dir("report") / "intervals.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    have = {(r["source"], r["name"], r["variant"]) for r in rows}
    rng = np.random.default_rng(7)
    weight = np.stack([np.bincount(rng.integers(0, 24, 24), minlength=24) for _ in range(B)]).astype(float)
    for variant in "AB":
        cache = {}

        def get(source, name):
            key = name if name in SAVED or name.startswith("control__") else (source, name)
            key = name.split("__")[1] if name.startswith("control__") else key
            if key not in cache:
                cache[key] = samples(per_unit(variant, scores_of(variant, source, name)), weight)
            return cache[key]

        for source, name in items:
            if (source, name, variant) in have:
                continue
            try:
                s = get(source, name)
            except FileNotFoundError:
                continue
            kind = name.split("__")[1] if "__" in name else None
            base = get("p06", f"control__{kind}") if kind in ("rf", "xgb", "lr", "lstm") and not name.startswith("control__") else None
            for b in p3run.BUDGETS:
                r = {"source": source, "name": name, "variant": variant, "budget": b}
                r["ap_lo"], r["ap_hi"] = interval(s["ap"])
                for m, v in s[b].items():
                    r[f"{m}_lo"], r[f"{m}_hi"] = interval(v)
                if base is not None:
                    r["ap_diff_lo"], r["ap_diff_hi"] = interval(s["ap"] - base["ap"])
                    r["early_diff_lo"], r["early_diff_hi"] = interval(s[b]["early_share"] - base[b]["early_share"])
                rows.append(r)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(variant, source, name, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
