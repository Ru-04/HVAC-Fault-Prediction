"""Row-level metrics, calibration and chiller-level bootstrap."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

def pooled(items, scores, h, stride=1):
    ys, ss, cs = [], [], []
    for it, s in zip(items, scores):
        m = it["scored"][h] & ~np.isnan(s)
        idx = np.flatnonzero(m)[::stride]
        ys.append(it["label"][h][idx]); ss.append(s[idx]); cs.append(np.full(len(idx), it["cid"]))
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(cs)

def row_summary(y, s):
    p = float(np.mean(y))
    if len(np.unique(y)) < 2: return {"ap": np.nan, "no_skill": p, "lift": np.nan, "auc": np.nan}
    ap = float(average_precision_score(y, s))
    return {"ap": ap, "no_skill": p, "lift": ap - p, "auc": float(roc_auc_score(y, s))}

def ece(y, s, bins=10):
    b = np.clip((s * bins).astype(int), 0, bins - 1); e = 0.0
    for i in range(bins):
        m = b == i
        if m.any(): e += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(e)

def calibration(y, s, prevalence):
    return {"brier": float(brier_score_loss(y, s)), "brier_constant": float(brier_score_loss(y, np.full(len(y), prevalence))), "ece": ece(y, s)}

def chiller_bootstrap(y, s, c, fn, n=300, seed=0):
    """Resample chillers with replacement; fn(y, s) -> float. Returns (point, lo5, hi95, draws)."""
    rng = np.random.default_rng(seed); ids = np.unique(c); idx = {i: np.flatnonzero(c == i) for i in ids}
    point = fn(y, s); draws = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids)); sel = np.concatenate([idx[i] for i in pick])
        try: draws.append(fn(y[sel], s[sel]))
        except Exception: pass
    d = np.array([x for x in draws if np.isfinite(x)])
    return point, float(np.percentile(d, 5)), float(np.percentile(d, 95)), d
