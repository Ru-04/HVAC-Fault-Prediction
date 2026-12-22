"""Writes docs/improvement/feature_inventory.md from the real feature dictionary of fold 0 (variant A) plus redundancy measured on the
training sample of that fold. Run: python experiments/evaluation/make_feature_inventory.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from phase2 import fleet, feats

fold = fleet.get_fold("development", "A", "P0", 0)
dic = fold["dictionary"].copy(); tr = fold["train"]
cols = list(dic["feature"]); X = tr[cols].astype(float)
corr = X.sample(min(len(X), 30000), random_state=0).corr().abs()
corr = corr.mask(np.eye(len(corr), dtype=bool), 0.0)
dic["max_abs_corr"] = [float(corr.loc[f].max()) for f in cols]
dic["most_correlated_with"] = [corr.loc[f].idxmax() for f in cols]
sets = feats.feature_sets(dic)
member = {f: [s.split("_")[0] for s, v in sets.items() if f in v] for f in cols}
tags = dic["tags"].fillna("")

def avail(r):
    t = r.tags.split()
    base = "uses the load column" if "load" in t else "sensors only"
    if "capacity_ratio" in t: base = "uses power x COP / load (equals available capacity in variant A, rated-capacity constant in variant B)"
    if r.origin == "enh": base += "; needs a 30-day commissioning window per chiller"
    return base

def leak(r):
    if r.origin == "enh": return "low: trailing windows; reference fitted on the chiller's own first 30 days (commissioning rows are never scored)"
    if r.group == "calendar": return "none by design: no date/season feature; hour and weekday only"
    if r.group == "quality": return "low: data-quality flags derived causally from the past; injected at random"
    return "low: trailing windows only; pooled healthy reference fitted on training chillers/period (D5 fit-boundary test)"

dic["availability"] = [avail(r) for r in dic.itertuples()]
dic["leakage_risk"] = [leak(r) for r in dic.itertuples()]
dic["in_sets"] = [", ".join(member[f]) for f in dic["feature"]]
lines = ["# Feature inventory (Phase 2)", "",
         f"Generated from the real feature dictionary of development fold 0, variant A (training sample {len(tr):,} rows, {len(cols)} features: "
         f"{(dic.origin=='F0').sum()} original + {(dic.origin=='enh').sum()} enhanced). `max |r|` is the largest absolute Pearson correlation with any other "
         "feature on that training sample (30,000-row subsample). Windows are always trailing (the row's own time and the past).", "",
         "## Feature sets", "", "| Set | Features | Description |", "|---|---|---|"]
desc = {"F0_original70": "the original 70 features, healthy reference pooled over TRAINING chillers", "F1_raw": "raw sensors only", "F2_physical": "sensors + physical differentials + residuals + calendar",
        "F3_historical": "sensors + lags + rolling + change + trend + short/long + sustained (no ratio/residual-current/quality)", "F4_residual": "residual / abnormality features only",
        "F5_no_capacity_ratio": "F0 without power x COP and power x COP / load", "F6_no_load": "F5 without every load-derived feature", "F8_enhanced": "F0 + enhanced per-chiller commissioning features",
        "F9_enhanced_no_load": "F8 without capacity-ratio and load-derived features"}
for k, v in sets.items(): lines.append(f"| {k} | {len(v)} | {desc.get(k, '')} |")
lines += ["| F7_reduced | 25 (nested) | chosen per fold from training data only (importance + |r|>0.95 clustering); not stored here |", "",
          "## Features", "", "| Feature | Origin | Group | Calculation | Meaning | Window | Expected contribution | Limitation | Max abs r (with) | Availability | Leakage risk | Sets |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in dic.itertuples():
    esc = lambda s: str(s).replace("|", "/")
    lines.append(f"| {r.feature} | {r.origin} | {r.group} | {esc(r.calculation)} | {esc(r.meaning)} | {r.window} | {esc(r.expected_contribution)} | {esc(r.limitation)} | {r.max_abs_corr:.2f} ({r.most_correlated_with}) | {esc(r.availability)} | {esc(r.leakage_risk)} | {r.in_sets} |")
hi = dic[dic.max_abs_corr > 0.95]
lines += ["", f"## Redundancy summary", "", f"{len(hi)} of {len(dic)} features have |r| > 0.95 with another feature; the reduced set F7 removes such clusters inside each training fold. "
          "Feature importances and ablations are in `model_comparison.md`."]
(ROOT / "docs" / "improvement" / "feature_inventory.md").write_text("\n".join(lines), encoding="utf-8")
print("written", len(dic), "features;", len(hi), "highly redundant")
