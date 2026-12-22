import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from phase2 import fleetio as fio, prep
d = fio.chiller_dirs("pilot", "A")[0]; raw = fio.load_raw(d); log = fio.meta(d, "corruption_log.csv")
for m in ["P0", "P1", "P2", "P3", "P4"]:
    t = time.time(); data, flags, _ = prep.clean(raw, m)
    rep = prep.cleaning_report(raw, log, data, flags)
    print(m, round(time.time() - t, 1), "s", {k: v for k, v in rep.items()}, "nan left", int(data[prep.SENSORS].isna().sum().sum()), "cols", len(data.columns))
