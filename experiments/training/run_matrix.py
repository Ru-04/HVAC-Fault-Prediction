"""Run model jobs on one protocol-P fold and store out-of-fold scores. Resumable (skips finished jobs).
   python experiments/training/run_matrix.py --variant A --method P0 --fold 0 --stage S1
"""
import argparse, json, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments" / "training"))
import joblib, numpy as np
from phase2 import fleet, feats, models
import matrix

OOF = ROOT / "outputs" / "exp" / "oof"

def valmeta(fold):
    return [{"cid": it["cid"], "label": {h: it["label"][h][it["offset"]:] for h in fleet.HORIZONS}, "scored": {h: it["scored"][h][it["offset"]:] for h in fleet.HORIZONS},
             "onsets": it["onsets"], "fault": it["fault_seg"], "n": it["seg_len"], "times": it["times"][it["offset"]:]} for it in fold["val"]]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="development"); p.add_argument("--variant", default="A"); p.add_argument("--method", default="P0")
    p.add_argument("--fold", type=int, required=True); p.add_argument("--stage", required=True); p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--timeout", type=int, default=2700)
    a = p.parse_args()
    root = OOF / a.set / a.variant / a.method; root.mkdir(parents=True, exist_ok=True)
    jobs = matrix.stage_jobs(a.stage, a.variant)
    todo = [j for j in jobs if not (root / j["id"] / f"fold{a.fold}.npz").exists()]
    print(f"[{a.stage} {a.variant} {a.method} fold{a.fold}] {len(todo)}/{len(jobs)} jobs to run", flush=True)
    if not todo: return
    fold = fleet.get_fold(a.set, a.variant, a.method, a.fold)
    meta_path = root / f"valmeta_fold{a.fold}.joblib"
    if not meta_path.exists(): joblib.dump(valmeta(fold), meta_path)
    sets = feats.feature_sets(fold["dictionary"]); sets.update(matrix.extra_sets(fold, sets, a.fold))
    for j in todo:
        out = root / j["id"]; out.mkdir(exist_ok=True)
        cols = sets[j["fs"]]
        t = time.time()
        try:
            scores, info = models.fit_predict(j["kind"], j["cfg"], fold, cols, h=j["h"], seed=42, n_jobs=a.jobs)
        except Exception as e:
            (out / f"fold{a.fold}.error.txt").write_text(traceback.format_exc()); print("FAILED", j["id"], e, flush=True); continue
        info.update({"job": j, "n_features": len(cols), "wall_s": time.time() - t, "lengths": [len(s) for s in scores]})
        np.savez_compressed(out / f"fold{a.fold}.npz", scores=np.concatenate(scores).astype("float32"), info=json.dumps(info, default=str))
        print(f"  done {j['id']} {info['wall_s']:.0f}s", flush=True)

if __name__ == "__main__":
    main()
