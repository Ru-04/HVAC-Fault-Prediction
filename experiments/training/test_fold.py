import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from phase2 import fleet
t = time.time()
def main():
    t = time.time(); ch = fleet.load_set("pilot", "A", "P0"); print("clean", round(time.time() - t, 1))
    # pilot has 6 chillers / 12 months: smoke-test the fold builder with an early cut
    fleet.CUTS[:] = ["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"]
    t = time.time(); f = fleet.build_fold(ch, 1); print("fold", round(time.time() - t, 1), f["held"], f["train"].shape, [(v["cid"], v["X"].shape, int(v["scored"][14].sum()), len(v["onsets"][14])) for v in f["val"]])
    print(f["train"][["_y3", "_y7", "_y14"]].mean().round(3).to_dict(), f["train"]["_y14"].notna().sum())
    
if __name__ == "__main__":
    main()
