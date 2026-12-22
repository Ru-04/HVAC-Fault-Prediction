"""Score the FROZEN candidates of one variant on an independent dev-side chiller set (pilot / stress / memoryless / irregular_dev / replicates).
   python experiments/evaluation/score_set.py --set pilot --variant A [--boot 10000]
The same library code (src/phase2/frozen_eval.py) is used by experiments/evaluation/final_test.py for the sealed set.
Reads: outputs/exp/models/<variant>/ (models trained on ALL development chillers), experiments/registry/frozen_candidates_<variant>.json.
This script refuses to run on the sealed sets."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import joblib, numpy as np, pandas as pd
from phase2 import fleet, models as M, frozen_eval as FE, sealed

MET = ROOT / "outputs/exp/metrics"

def references(variant, h):
    d = pd.read_csv(MET / f"horizon_perfold_{variant}.csv"); d = d[(d.kind == "rule") & (d.h == h)]
    g = d.groupby("name").ap.mean().sort_values(ascending=False)
    sensor = g[[n for n in g.index if n != "calendar"]].index[0]
    return {"strict": f"rule_{g.index[0]}_h{h}", "sensor_only": f"rule_{sensor}_h{h}"}

def load_models(variant, frozen):
    keys = {f"{c['model']}_h{c['h']}" for c in frozen["candidates"] if c["kind"] in ("model", "hybrid")}
    return {k: M.load_fitted(ROOT / "outputs/exp/models" / variant / k) for k in sorted(keys)}

def bootstrap_rows(meta, scored, frozen, variant, boot):
    out = []
    for h in (14, 7, 3):
        refs = references(variant, h)
        for cand in frozen["candidates"]:
            if cand["h"] != h or cand["name"] not in scored or cand["kind"] == "rule": continue
            for rk, rname in refs.items():
                if rname in scored: out.append({"ref_kind": rk, **FE.paired_bootstrap(meta, scored, cand["name"], rname, h, n=boot)})
    return out

def run(set_name, variant, boot=10000, method="P0", tag=None, only=None, original=True):
    """Development-side sets only: sealed sets are refused here and by the loaders."""
    if sealed.is_sealed_set(set_name): raise sealed.SealedAccessError(f"refusing: '{set_name}' is scored only by experiments/evaluation/final_test.py")
    frozen = json.loads((ROOT / f"experiments/registry/frozen_candidates_{variant}.json").read_text())
    pipe = joblib.load(ROOT / "outputs/exp/models" / variant / "pipeline.joblib")
    chillers = fleet.load_set(set_name, variant, method)
    items = fleet.build_items(chillers, pipe["params"])
    mods = load_models(variant, frozen)
    if original:       # ORIGINAL frozen approaches on the same population (no refit)
        from phase2 import original_eval
        frozen = {**frozen, "candidates": frozen["candidates"] + original_eval.original_candidates(set_name, variant, chillers, items)}
    ev_types = {c: chillers[c]["events"] for c in chillers}
    rows, ev, ch, timing, scored, meta = FE.evaluate(items, chillers, mods, frozen, event_types=ev_types, only=only)
    tag = tag or f"{set_name}_{variant}"      # point results are written BEFORE the bootstrap so a later failure cannot lose them
    for name, data in (("summary", rows), ("events", ev), ("chillers", ch), ("timing", timing)):
        pd.DataFrame(data).to_csv(MET / f"frozen_{tag}_{name}.csv", index=False)
    bt = bootstrap_rows(meta, scored, frozen, variant, boot) if boot else []
    pd.DataFrame(bt).to_csv(MET / f"frozen_{tag}_bootstrap.csv", index=False)
    return rows, bt

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--variant", required=True); p.add_argument("--boot", type=int, default=10000)
    a = p.parse_args()
    if sealed.is_sealed_set(a.set): sys.exit("refusing: the sealed sets are evaluated only by experiments/evaluation/final_test.py")
    rows, bt = run(a.set, a.variant, a.boot)
    d = pd.DataFrame(rows); pd.set_option("display.width", 250)
    print(d[d.budget.isna()][["candidate", "h", "rows", "prevalence", "ap", "lift", "auc"]].round(3).to_string(index=False))
    o = d[d.budget == 0.5][["candidate", "h", "events", "early", "detected", "early_share", "fa_per_chiller_month"]].round(2); print(o.to_string(index=False))
