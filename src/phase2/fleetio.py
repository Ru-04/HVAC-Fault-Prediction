"""Loading helpers for the Phase-2 fleet datasets (data/fleet_v3/<set>/variant_<A|B>/<CHILLER>/...)."""
import json
from pathlib import Path
import pandas as pd
from preprocessing import load_raw as _load_raw
from phase2 import sealed

ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "data" / "fleet_v3"

def chiller_dirs(set_name, variant="A"):
    sealed.check_set(set_name)
    return sorted(p for p in (FLEET / set_name / f"variant_{variant}").iterdir() if p.is_dir())

def load_raw(folder):
    sealed.check_path(folder)
    return _load_raw(Path(folder) / "raw.csv.gz")

def info(folder):
    sealed.check_path(folder)
    return json.loads((Path(folder) / "chiller.json").read_text())

def meta(folder, name):
    sealed.check_path(folder)
    p = Path(folder) / "metadata" / name
    if name.endswith(".csv.gz") or name.endswith(".csv"):
        df = pd.read_csv(p)
        for c in ("Timestamp", "start", "end", "degradation_start", "onset", "fault_end", "recovery_end"):
            if c in df.columns: df[c] = pd.to_datetime(df[c])
        return df
    raise ValueError(name)
