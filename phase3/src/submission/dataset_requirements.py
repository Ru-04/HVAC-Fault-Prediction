"""Check the data of the Original candidate against the dataset requirements of the assignment (section 3). Development fleet and confirmation fleets only: the sealed
final-test fleets are NOT opened (their name and size are the only things recorded elsewhere).

    python phase3/src/submission/dataset_requirements.py   ->  phase3/outputs_submission/dataset_requirements.{csv,json}

Assignment requirements checked per chiller and variant:
  columns   Timestamp, Outdoor_Temp_C, Indoor_Temp_C, Humidity_%, Chiller_Load_%, Supply_Air_Temp_C, Return_Air_Temp_C, Power_kW, COP, Vibration_mm_s, Fault
  length    at least 6 months and about 17,000 rows at 15-minute spacing
  faults    at least 5 separate fault events; Fault = 1 in about 1-5 % of rows
  realism   some missing values, some duplicated or irregular timestamps / gaps, outliers (taken from the generator's own corruption log, not guessed)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "data" / "fleet_v3"
OUT = ROOT / "phase3" / "outputs_submission"
SETS = ("development", "pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")      # never final_test*
COLUMNS = ["Timestamp", "Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C", "Return_Air_Temp_C", "Power_kW", "COP", "Vibration_mm_s", "Fault"]


def check(chiller_dir):
    raw = pd.read_csv(chiller_dir / "raw.csv.gz")
    ts = pd.to_datetime(raw["Timestamp"], errors="coerce")
    step = ts.diff().dropna()
    fault = raw["Fault"].fillna(0).astype(int)
    onsets = int(((fault == 1) & (fault.shift(1, fill_value=0) == 0)).sum())
    sensors = [c for c in COLUMNS if c not in ("Timestamp", "Fault")]
    log = pd.read_csv(chiller_dir / "metadata" / "corruption_log.csv")
    kinds = log.iloc[:, 0:3].astype(str).agg(" ".join, axis=1).str.lower() if len(log) else pd.Series(dtype=str)
    return {"columns_match": list(raw.columns) == COLUMNS, "rows": len(raw), "days": round((ts.max() - ts.min()).days + 1), "fault_rows_share": float(fault.mean()),
            "fault_episodes": onsets, "missing_cells_share": float(raw[sensors].isna().mean().mean()), "duplicate_timestamps": int(ts.duplicated().sum()),
            "irregular_steps": int((step != pd.Timedelta(minutes=15)).sum()), "longest_gap_hours": float(step.max() / pd.Timedelta(hours=1)),
            "corruption_log_entries": len(log), "corruption_log_mentions_outlier": bool(kinds.str.contains("outlier|spike").any()), "corruption_log_columns": list(log.columns)}


def main():
    rows = []
    for st in SETS:
        for variant in ("A", "B"):
            for d in sorted((FLEET / st / f"variant_{variant}").iterdir()):
                if d.is_dir():
                    rows.append({"set": st, "variant": variant, "chiller": d.name, **{k: v for k, v in check(d).items() if k != "corruption_log_columns"}})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dataset_requirements.csv", index=False)
    summary = {}
    for variant, g in table.groupby("variant"):
        summary[variant] = {"chillers": len(g), "columns_match_all": bool(g.columns_match.all()), "rows_min": int(g.rows.min()), "days_min": int(g.days.min()),
                            "fault_episodes_min": int(g.fault_episodes.min()), "fault_episodes_median": float(g.fault_episodes.median()),
                            "fault_rows_share_min": float(g.fault_rows_share.min()), "fault_rows_share_max": float(g.fault_rows_share.max()),
                            "chillers_with_fault_share_in_1_to_5_percent": int(g.fault_rows_share.between(.01, .05).sum()),
                            "missing_cells_share_mean": float(g.missing_cells_share.mean()), "chillers_with_duplicate_timestamps": int((g.duplicate_timestamps > 0).sum()),
                            "chillers_with_gap_over_1h": int((g.longest_gap_hours > 1).sum()), "chillers_with_missing_values": int((g.missing_cells_share > 0).sum()),
                            "chillers_with_outlier_entries": int(g.corruption_log_mentions_outlier.sum())}
    (OUT / "dataset_requirements.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
