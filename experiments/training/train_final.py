"""Train the FROZEN-candidate models on ALL development chillers (no final-test data is read here) and save artifacts.
   python experiments/training/train_final.py --variant A --method P0 [--only xgb:14,lstm:14]
selection.json[variant]["final_fit"] = ["rf:14", "xgb:14", ...] lists the (kind:horizon) models to train."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import joblib
from phase2 import fleet, feats, models

def main():
    p = argparse.ArgumentParser(); p.add_argument("--variant", required=True); p.add_argument("--method", default="P0"); p.add_argument("--only", default="")
    p.add_argument("--jobs", type=int, default=2); a = p.parse_args()
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[a.variant]
    dev = fleet.load_set("development", a.variant, a.method)
    out = ROOT / "outputs/exp/models" / a.variant; out.mkdir(parents=True, exist_ok=True)
    pipe_path = out / "pipeline.joblib"
    full = fleet.build_final(dev, {})
    sets = feats.feature_sets(full["dictionary"]); cols = sets[sel["featureset"]]
    joblib.dump({"params": full["params"], "dictionary": full["dictionary"], "featureset": sel["featureset"], "cols": cols, "method": a.method,
                 "lstm_featureset": sel["lstm_featureset"], "lstm_cols": sets[sel["lstm_featureset"]]}, pipe_path)
    todo = [x for x in (a.only.split(",") if a.only else sel["final_fit"]) if x]
    log = {}
    for item in todo:
        kind, h = item.split(":"); h = int(h)
        if (out / f"{kind}_h{h}.joblib").exists() or (out / f"{kind}_h{h}.keras").exists():
            print("exists", item); continue
        t = time.time(); c = sets[sel["lstm_featureset"]] if kind == "lstm" else cols
        cfg = sel["best"][kind]
        f, info = models.fit_model(kind, cfg, full, c, h=h, seed=42, n_jobs=a.jobs)
        f.save(out / f"{kind}_h{h}"); info.update({"cfg": cfg, "h": h, "kind": kind, "n_features": len(f.cols), "wall_s": time.time() - t}); log[item] = info
        print("trained", item, round(info["wall_s"]), "s", flush=True)
        (out / f"train_log_{kind}_h{h}.json").write_text(json.dumps(info, default=str))

if __name__ == "__main__":
    main()
