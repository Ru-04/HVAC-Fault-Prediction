"""Write the development out-of-fold predictions of the original and final Random Forest (each chiller scored by a model that never saw it).
   python phase3/src/export_oof.py  ->  phase3/outputs/predictions/predictions_dev_oof_{A,B}.csv.gz"""
import numpy as np, pandas as pd
import p3common as C, p3run

OUT = C.ROOT / "phase3" / "outputs" / "predictions"; OUT.mkdir(parents=True, exist_ok=True)
for v in "AB":
    orig, final = C.scores(v, "rf"), p3run.load(v, "plus_degradation__rf")
    frames = []
    for m, a, b in zip(C.meta(v), orig, final):
        n = len(m["times"])
        frames.append(pd.DataFrame({"timestamp": m["times"], "chiller": m["cid"], "fold": m["fold"], "label_14d": np.nan_to_num(m["label"][14]).astype(int),
                                    "scored": np.asarray(m["scored"][14]).astype(int), "score_original_rf": np.asarray(a, float)[:n], "score_final_rf": np.asarray(b, float)[:n]}))
    d = pd.concat(frames, ignore_index=True); d.to_csv(OUT / f"predictions_dev_oof_{v}.csv.gz", index=False)
    print(v, d.shape, int(d.score_final_rf.isna().sum()), "empty scores")
