"""Exercises the code that will report the sealed results, using development-side results copied under the sealed names into a TEMPORARY folder.
Reads no chiller data and writes nothing into the project's result or document folders.
   python experiments/diagnostics/report_rehearsal.py <results folder> <output folder>"""
import shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "experiments/evaluation"))
import make_reports as R, make_figures as F

src, out = Path(sys.argv[1]), Path(sys.argv[2])
met = out / "metrics"; met.mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
for p in R.MET.glob("*.csv"): shutil.copy(p, met / p.name)
for stand_in, sealed_name in (("pilot", "final_test"), ("irregular_dev", "final_test_irregular")):
    files = list(src.glob(f"frozen_{stand_in}_[AB]_*.csv")); assert len(files) == 10, (stand_in, len(files))
    for p in files: shutil.copy(p, met / p.name.replace(f"frozen_{stand_in}_", f"frozen_{sealed_name}_"))
R.MET, R.DOC, F.MET, F.FIG = met, out, met, out / "figures"
R.main()
F.original_vs_new(); F.final_confusion()
text = (out / "acceptance_criteria.md").read_text(encoding="utf-8")
assert "Not evaluated" not in text, "a sealed-result section was not filled"
assert "meaningful advantage" in text
print("report path ok:", text.count("no demonstrated meaningful advantage"), "verdict rows")
