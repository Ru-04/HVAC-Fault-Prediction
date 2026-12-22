"""Decision D06: re-run the P06 XGBoost rows with 2 threads. The 3-thread scores and tables are renamed, not deleted.
   python phase3/src/p06_rerun_xgb.py   (after the first P06 run has written its decisions)"""
import shutil
import p3common as C
import p06_features as P

out = C.out_dir("p06")
assert (out / "decisions.csv").exists(), "the first P06 run has not finished"
marker = out / "rerun_started"
if not marker.exists():
    for v in "AB":
        for d in (C.OUT / "oof" / v).glob("*__xgb"):
            if d.name.split("__")[0] in P.SETS:
                d.rename(d.with_name(d.name + "_threads3"))
        for stem in ("results", "control_check"):
            shutil.copy(out / f"{stem}_{v}.csv", out / f"{stem}_{v}_threads3.csv")
    shutil.copy(out / "decisions.csv", out / "decisions_threads3.csv")
    marker.write_text("renamed")
for v in "AB":
    P.main(v)
P.decide()
