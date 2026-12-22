"""Cleaned-fleet cache and protocol-P folds (4 chronological cuts x 4 held-out chiller groups, lifecycle-aware purge)."""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib, numpy as np, pandas as pd
from evaluation import STEPS_PER_DAY
from phase2 import fleetio as fio, prep, feats, labels, sealed

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "exp" / "cache"
HORIZONS = (3, 7, 14)
CUTS = ["2026-06-01", "2026-09-01", "2026-12-01", "2027-03-01"]
PURGE = 14 * STEPS_PER_DAY
STRIDE = 4

def _prepare(args):
    folder, method = args
    folder = Path(folder)
    raw = fio.load_raw(folder)
    data, flags, _ = prep.clean(raw, method)
    out = {"cid": folder.name, "data": data, "events": fio.meta(folder, "fault_events.csv"), "labels": {}, "onsets": {}}
    for h in HORIZONS:
        lab, sc, on = labels.label_table(data["Fault"], data["is_gap"], h)
        out["labels"][h] = (lab.astype("float32"), sc); out["onsets"][h] = on
    out["fault"] = np.nan_to_num(data["Fault"].to_numpy(dtype=float)).astype(int)
    out["seq_ok"] = labels.sequence_ok(data["is_gap"], 72 * 4)
    return out

def load_set(set_name, variant, method="P0", workers=1):
    """dict cid -> prepared chiller; cached on disk (never for sealed sets)."""
    sealed.check_set(set_name)
    path = CACHE / f"clean_{set_name}_{variant}_{method}.joblib"
    if path.exists():
        return joblib.load(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(str(d), method) for d in fio.chiller_dirs(set_name, variant)]
    res = [_prepare(j) for j in jobs]
    out = {r["cid"]: r for r in res}
    if not sealed.is_sealed_set(set_name): joblib.dump(out, path, compress=3)
    return out

def groups(cids):
    rng = np.random.default_rng(7)
    order = [cids[i] for i in rng.permutation(len(cids))]
    n = len(order) // 4
    return [sorted(order[i * n:(i + 1) * n if i < 3 else len(order)]) for i in range(4)]

def _assemble(chillers, train_c, val_c, params, train_ok, val_start, hist_ok):
    """Shared by folds and the final fit. train_ok(ch, d) -> bool mask of allowed training rows; val_start(ch, d) -> first segment row."""
    train_parts, val_items, dic = [], [], None
    for c in sorted(train_c) + sorted(val_c):
        ch = chillers[c]; d = ch["data"]
        X, dic = feats.build(d, params)
        pos = np.arange(len(d))
        if c in train_c:
            ok = train_ok(ch, d)
            keep = ok & (pos % STRIDE == 0)
            lab_any = np.zeros(len(d), bool)
            for h in HORIZONS: lab_any |= ch["labels"][h][1]
            keep &= lab_any
            part = X[keep].copy(); part["_chiller"] = c
            for h in HORIZONS:
                part[f"_y{h}"] = np.where(ch["labels"][h][1][keep], ch["labels"][h][0][keep], np.nan)
            part["_pos"] = pos[keep]
            hmask = (pos % STRIDE == 0) & hist_ok(ch, d)   # contiguous hourly history (a prefix) for sequence models
            hourly = X[hmask]
            train_parts.append((part, c, hourly, ch["seq_ok"][hmask], pos[hmask]))
        else:
            start = int(val_start(ch, d))
            lo = max(0, start - 3 * STEPS_PER_DAY)
            item = {"cid": c, "X": X.iloc[lo:].copy(), "offset": start - lo, "start_pos": start,
                    "fault": ch["fault"][lo:], "times": d.index[lo:], "is_gap": d["is_gap"].to_numpy()[lo:],
                    "seq_ok": ch["seq_ok"][lo:], "label": {}, "scored": {}, "onsets": {}}
            for h in HORIZONS:
                lab, sc = ch["labels"][h]
                item["label"][h] = lab[lo:]; item["scored"][h] = sc[lo:] & (np.arange(lo, len(d)) >= start)
                item["onsets"][h] = np.array([o - start for o in ch["onsets"][h] if o >= start], dtype=int)   # relative to segment start
            item["fault_seg"] = ch["fault"][start:]; item["seg_len"] = len(d) - start
            val_items.append(item)
    train = pd.concat([p[0] for p in train_parts]) if train_parts else None
    return {"params": params, "dictionary": dic, "train": train, "train_chillers": sorted(train_c),
            "train_hourly": {p[1]: (p[2], p[3]) for p in train_parts}, "val": val_items}

def build_fold(chillers, k):
    """Features for fold k. Reference parameters are fitted on TRAINING chillers and time only."""
    cids = sorted(chillers)
    held = groups(cids)[k]; train_c = [c for c in cids if c not in held]
    cut = pd.Timestamp(CUTS[k])
    sigs, masks = [], []
    for c in train_c:
        ch = chillers[c]; d = ch["data"]; lab, sc = ch["labels"][14]
        masks.append(feats.healthy_mask(d, lab, sc, d.index < cut - pd.Timedelta(days=14))); sigs.append(feats.F.physical_signals(d))
    params = feats.fit_reference(sigs, masks)
    def train_ok(ch, d):
        ok = d.index < cut - pd.Timedelta(days=14)
        for e in ch["events"].itertuples():           # lifecycle purge: events that begin at/after the cut belong to validation
            if e.onset >= cut: ok &= ~((d.index >= e.degradation_start) & (d.index < cut))
        return ok
    out = _assemble(chillers, train_c, held, params, train_ok, lambda ch, d: np.searchsorted(d.index, cut), lambda ch, d: d.index < cut - pd.Timedelta(days=14))
    out.update({"k": k, "cut": cut, "held": held}); return out

def build_final(dev, test):
    """Final model: reference and training rows from ALL development chillers; evaluation items = test chillers after commissioning."""
    sigs, masks = [], []
    for c in sorted(dev):
        d = dev[c]["data"]; lab, sc = dev[c]["labels"][14]
        masks.append(feats.healthy_mask(d, lab, sc, np.ones(len(d), bool))); sigs.append(feats.F.physical_signals(d))
    params = feats.fit_reference(sigs, masks)
    merged = {**dev, **test}
    out = _assemble(merged, sorted(dev), sorted(test), params, lambda ch, d: np.ones(len(d), bool), lambda ch, d: labels.COMMISSIONING_DAYS * STEPS_PER_DAY, lambda ch, d: np.ones(len(d), bool))
    out.update({"k": -1, "cut": None, "held": sorted(test)}); return out

def fold_path(set_name, variant, method, k):
    return CACHE / f"fold_{set_name}_{variant}_{method}_{k}.joblib"

def get_fold(set_name, variant, method, k):
    sealed.check_set(set_name)
    if sealed.is_sealed_set(set_name):
        raise sealed.SealedAccessError("folds are a development tool; they are never built on a sealed set")
    p = fold_path(set_name, variant, method, k)
    if p.exists():
        return joblib.load(p)
    f = build_fold(load_set(set_name, variant, method), k)
    joblib.dump(f, p, compress=1)
    return f

def build_items(chillers, params, start_days=None):
    """Evaluation items for chillers scored with FROZEN reference parameters (no training rows are built). Scored region starts after commissioning."""
    off = (labels.COMMISSIONING_DAYS if start_days is None else start_days) * STEPS_PER_DAY
    out = _assemble(chillers, [], sorted(chillers), params, lambda ch, d: np.zeros(len(d), bool), lambda ch, d: off, lambda ch, d: np.zeros(len(d), bool))
    return out["val"]
