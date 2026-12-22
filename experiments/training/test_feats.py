import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from phase2 import fleetio as fio, prep, feats, labels
d = fio.chiller_dirs("pilot", "A")[0]; raw = fio.load_raw(d)
data, flags, _ = prep.clean(raw, "P0")
lab, sc, on = labels.label_table(data["Fault"], data["is_gap"], 14)
t = time.time()
s = feats.F.physical_signals(data)
hm = feats.healthy_mask(data, lab, sc, np.arange(len(data)) < 20000)
params = feats.fit_reference([s], [hm])
X, dic = feats.build(data, params)
print("build", round(time.time() - t, 1), "s", X.shape, "healthy", params["healthy_rows"], "onsets", len(on), "scored", int(sc.sum()), "pos share", np.nanmean(lab[sc]))
fs = feats.feature_sets(dic); print({k: len(v) for k, v in fs.items()})
print(X.isna().mean().sort_values().tail(3).round(3).to_dict())
