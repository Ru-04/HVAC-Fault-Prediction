"""Report figures, built from saved results only (development folds).
   python phase3/src/figures.py [candidate=source:name]   ->  phase3/outputs/report/figures/*.png
A figure whose inputs do not exist yet is skipped and named in the output. Colours follow the system, not its rank:
grey = original Phase 1 features, blue = Phase 2 sensor random forest, orange = the Phase 3 candidate, aqua = hybrid with
maintenance history, yellow = calendar rule."""
import json, sys, traceback
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3common as C
import p3run
import ci
from phase2 import alerts

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GREY, BLUE, ORANGE, AQUA, YELLOW = "#9a9a9a", "#257de0", "#f47230", "#00b894", "#f2a600"
VIOLET = "#6a4ce2"
MODEL_COLOR = {"rf": BLUE, "xgb": ORANGE, "lr": AQUA, "lstm": YELLOW}
FAMILIES = ("mechanical", "heat_transfer", "cooling")
FAMILY_LABEL = {"mechanical": "Mechanical", "heat_transfer": "Heat transfer", "cooling": "Cooling"}
CANDIDATE = None                                     # (source, name)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})

OUT = C.out_dir("report") / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def systems():
    """(label, colour, source, name) of the systems compared in the figures."""
    out = [("Original features, RF", GREY, "p04", "original_rf"), ("Phase 2 sensor RF", BLUE, "p04", "rf")]
    if CANDIDATE:
        out.append(("Phase 3 candidate", ORANGE, *CANDIDATE))
    out += [("Calendar rule", YELLOW, "p04", "calendar"), ("RF + calendar hybrid", AQUA, "p04", "hybrid")]
    return out


def scores(variant, source, name):
    if name.startswith("original_"):
        import p04_matched
        return p04_matched.original_scores(variant)[name]["scores"]
    return ci.scores_of(variant, source, name)


_runs = {}


def run(variant, source, name, budget=.5):
    """Scores, nested operating point and the lead (or None) of every evaluated fault."""
    key = (variant, source, name, budget)
    if key not in _runs:
        sc = scores(variant, source, name)
        folds = np.array([m["fold"] for m in C.meta(variant)])
        us = C.units(variant, sc)
        cl, stats, f1 = C.alert_stats(us)
        _, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, budget))
        chillers = C.fleet.load_set("development", variant, "P0")
        rows = []
        for u, m, k in zip(us, C.meta(variant), folds):
            c = chosen[int(k)]
            leads = [None] * len(u["onsets"]) if c is None else alerts.evaluate_unit(u, c[1], c[2], c[3], c[0], want_leads=True)[1]
            times = m["times"]; ev = chillers[m["cid"]]["events"]
            for o, lead in zip(u["onsets"], leads):
                t = times[int(o)]
                near = ev.iloc[int(np.argmin(np.abs((ev.onset - t).dt.total_seconds().to_numpy())))]
                rows.append({"cid": m["cid"], "type": near["type"], "lead": np.nan if lead is None else lead})
        _runs[key] = (sc, pd.DataFrame(rows))
    return _runs[key]


def pr_curves():
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, v in zip(axes, "AB"):
        lines = [(f"{k.upper()}", MODEL_COLOR[k], C.scores(v, k)) for k in ("rf", "xgb", "lr", "lstm")]
        for label, color, sc in lines:
            rs = C.rows(v, sc)
            y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
            p, r, _ = precision_recall_curve(y, s)
            keep = r >= .005                      # the first few alarms make a spike with no meaning
            ax.plot(r[keep], p[keep], color=color, lw=2, label=f"{label} ({average_precision_score(y, s):.2f})")
        ax.axhline(y.mean(), color=MUTED, lw=1, ls=":"); ax.text(.62, y.mean() - .045, "no skill (share of positive rows)", ha="center", color=MUTED, fontsize=8)
        ax.add_patch(plt.Rectangle((.6, .8), .4, .2, color="#000000", alpha=.06, lw=0))
        ax.text(.8, .9, "target region", ha="center", va="center", color=MUTED, fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Timestamp recall"); ax.set_title(f"Load variant {v}")
        ax.legend(loc="lower left", title="average precision", fontsize=7, title_fontsize=7, labelspacing=.3, borderaxespad=.2)
    axes[0].set_ylabel("Timestamp precision")
    save(fig, "01_precision_recall")


def systems_compared():
    metrics = (("early7_share", "Faults warned 7+ days early", .5), ("detected_share", "Faults detected", None), ("alert_precision", "Alerts that are correct", .8))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    items = systems()
    for ax, (m, title, target) in zip(axes, metrics):
        for i, (label, color, source, name) in enumerate(items):
            vals = []
            for v in "AB":
                _, ev = run(v, source, name)
                if m == "early7_share":
                    vals.append(float((ev.lead >= 7).mean()))
                elif m == "detected_share":
                    vals.append(float(ev.lead.notna().mean()))
                else:
                    sc = scores(v, source, name)
                    folds = np.array([x["fold"] for x in C.meta(v)])
                    us = C.units(v, sc); cl, stats, f1 = C.alert_stats(us)
                    tot, _ = C.nested(cl, stats, folds, lambda st, mk: alerts.select(st, cl, f1, mk, .5))
                    vals.append(C.describe(tot)["alert_precision"])
            val = float(np.mean(vals))
            ax.barh(i, val, height=.62, color=color)
            ax.text(val + .015, i, f"{val:.0%}", va="center", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": .6})
        if target:
            ax.axvline(target, color=INK, lw=1, ls="--"); ax.text(target, -.75, f"target {target:.0%}", ha="center", fontsize=8, color=MUTED)
        ax.set_xlim(0, 1.12); ax.set_title(title); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(items)), [i[0] for i in items]); axes[0].set_ylim(len(items) - .5, -1.1)
    fig.suptitle("At about 0.5 false alerts per chiller-month, threshold chosen on other chillers (mean of the two load variants)", x=.01, ha="left", fontsize=9, color=MUTED)
    save(fig, "02_systems_compared")


def by_fault_family():
    items = systems()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = .8 / len(items)
    for i, (label, color, source, name) in enumerate(items):
        ev = pd.concat([run(v, source, name)[1] for v in "AB"])
        for j, fam in enumerate(FAMILIES):
            val = float((ev[ev["type"] == fam].lead >= 7).mean())
            x = j + (i - (len(items) - 1) / 2) * w
            ax.bar(x, val, width=w * .9, color=color, label=label if j == 0 else None)
            ax.text(x, val + .01, f"{val:.0%}", ha="center", fontsize=7)
    ax.axhline(.5, color=INK, lw=1, ls="--")
    ax.set_xticks(range(3), [FAMILY_LABEL[f] for f in FAMILIES]); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel("Faults warned 7+ days early"); ax.grid(axis="x", visible=False); ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.1))
    save(fig, "03_fault_families")


def lead_times():
    items = systems()
    bins = [0, 1, 3, 5, 7, 10, 14.01]
    names = ["under 1", "1-3", "3-5", "5-7", "7-10", "10-14", "missed"]
    fig, axes = plt.subplots(len(items), 1, figsize=(7.5, 1.25 * len(items)), sharex=True, sharey=True)
    for ax, (label, color, source, name) in zip(axes, items):
        ev = pd.concat([run(v, source, name)[1] for v in "AB"])
        hist = np.histogram(ev.lead.dropna(), bins=bins)[0] / len(ev)
        vals = list(hist) + [float(ev.lead.isna().mean())]
        ax.bar(range(7), vals, width=.8, color=[color] * 6 + ["#d0d0d0"])
        for x, val in enumerate(vals):
            ax.text(x, val + .02, f"{val:.0%}", ha="center", fontsize=7)
        ax.set_title(label, fontsize=9); ax.set_ylim(0, .75); ax.grid(axis="x", visible=False); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[-1].set_xticks(range(7), names); axes[-1].set_xlabel("Warning lead time in days (share of all faults)")
    fig.tight_layout()
    save(fig, "04_lead_times")


def false_positives():
    p = C.OUT / "fp" / "categories.csv"
    t = pd.read_csv(p)
    t = t[t.scores == "rf"].groupby("cause", sort=False)[["share_of_false_positive_rows", "share_of_all_negative_rows"]].mean()
    t = t.sort_values("share_of_false_positive_rows", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(t))
    ax.barh(y - .19, t.share_of_false_positive_rows, height=.36, color=BLUE, label="share of false positives")
    ax.barh(y + .19, t.share_of_all_negative_rows, height=.36, color="#c9c9c9", label="share of all negative rows")
    for i, (a, b) in enumerate(t.to_numpy()):
        ax.text(a + .004, i - .19, f"{a:.0%}", va="center", fontsize=7); ax.text(b + .004, i + .19, f"{b:.0%}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(y, t.index); ax.invert_yaxis(); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(axis="y", visible=False); ax.legend(fontsize=8)
    ax.set_title("What the random forest's false positives coincide with")
    save(fig, "05_false_positives")


def importance():
    files = list((C.OUT / "p07b").glob("importance_*_fold*.csv"))
    if not files:
        raise FileNotFoundError("p07b importance")
    t = pd.concat([pd.read_csv(p).assign(file=p.stem) for p in files])
    m = t.groupby("feature").importance.sum() / len(files)
    m = m.sort_values(ascending=False).head(20)
    group = lambda f: ("own recent past", ORANGE) if f.startswith("r_") else ("physics", AQUA) if f.startswith("p_") else ("change indicator", YELLOW) if f.startswith("i_") else ("Phase 2 set", BLUE)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(m))
    ax.barh(y, m.values, color=[group(f)[1] for f in m.index], height=.7)
    ax.set_yticks(y, m.index, fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    seen = {group(f) for f in m.index}
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=n) for n, c in sorted(seen)], fontsize=8, loc="lower right")
    ax.set_xlabel("Mean random forest importance (folds and variants)"); ax.set_title("Twenty most used of the 60 selected features")
    save(fig, "06_feature_importance")


def degradation_before_onset():
    """Raw sensors, relative to each chiller's first 30 days, averaged over faults of each family, by days before onset."""
    DAY = 96
    shown = {"mechanical": ("Vibration_mm_s", "Vibration, mm/s (change)"), "heat_transfer": ("COP", "Efficiency, COP (change)"), "cooling": ("Supply_Air_Temp_C", "Supply air temperature, °C (change)")}
    days = np.arange(-28, 1)
    chillers = C.fleet.load_set("development", "A", "P0")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, fam in zip(axes, FAMILIES):
        col, label = shown[fam]
        curves = []
        for ch in chillers.values():
            data = ch["data"]
            daily = data[col].resample("1D").mean()
            base = daily.iloc[:30].median()
            for e in ch["events"].itertuples():
                if e.type != fam or e.onset - pd.Timedelta(days=28) < daily.index[30]:
                    continue
                d = e.onset.normalize()
                curves.append([daily.get(d + pd.Timedelta(days=int(k) - 1), np.nan) - base for k in days])
        A = np.array(curves, float)
        med, lo, hi = np.nanmedian(A, axis=0), np.nanquantile(A, .25, axis=0), np.nanquantile(A, .75, axis=0)
        ax.fill_between(days, lo, hi, color=BLUE, alpha=.15, lw=0); ax.plot(days, med, color=BLUE, lw=2)
        for x in (-14, -7):
            ax.axvline(x, color=MUTED, lw=.8, ls=":")
        ax.set_title(f"{FAMILY_LABEL[fam]} faults ({len(A)})", fontsize=9); ax.set_xlabel("Days before fault onset"); ax.set_ylabel(label, fontsize=8)
    fig.tight_layout()
    save(fig, "07_degradation_before_onset")


def learning_curves():
    infos = {}
    for v in "AB":
        for d in (C.OUT / "oof" / v).glob("*__lstm"):
            for p in d.glob("info*.json"):
                i = json.loads(p.read_text()); infos.setdefault((i["config"], v), []).append(i)
    names = [n for n in ("L01", "L03", "C48", "D72", "E7d", "MR") if (n, "A") in infos]
    if not names:
        raise FileNotFoundError("LSTM info files")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, n in zip(axes.ravel(), names):
        ax.set_visible(True)
        for i in infos[(n, "A")]:
            e = np.arange(1, i["epochs"] + 1)
            ax.plot(e, i["train_loss"], color=BLUE, lw=1.2, alpha=.8); ax.plot(e, i["val_loss"], color=ORANGE, lw=1.2, alpha=.8)
        ax.set_title(n, fontsize=9); ax.set_xlabel("Epoch")
    axes[0, 0].plot([], [], color=BLUE, label="training chillers"); axes[0, 0].plot([], [], color=ORANGE, label="held-out training chillers"); axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_ylabel("Loss"); axes[1, 0].set_ylabel("Loss")
    fig.tight_layout()
    save(fig, "08_lstm_learning_curves")


def calibration():
    t = pd.read_csv(C.OUT / "p16" / "reliability_A.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, m in zip(axes, ("rf", "xgb", "lr", "lstm")):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
        for cal, color, label in (("raw", GREY, "as trained"), ("sigmoid", BLUE, "sigmoid"), ("isotonic", ORANGE, "isotonic")):
            s = t[(t.model == m) & (t.calibration == cal) & (t.rows > 500)]
            ax.plot(s.predicted, s.observed, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_title(m.upper(), fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted probability")
    axes[0].set_ylabel("Observed share with a fault within 14 days"); axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "09_calibration")


def by_chiller():
    from sklearn.metrics import average_precision_score
    items = [("Phase 2 sensor RF", BLUE, "p04", "rf")] + ([("Phase 3 candidate", ORANGE, *CANDIDATE)] if CANDIDATE else [])
    ap = {}
    for label, color, source, name in items:
        per = []
        for v in "AB":
            rs = C.rows(v, scores(v, source, name))
            per.append([average_precision_score(y, s) if y.sum() else np.nan for y, s in rs])
        ap[label] = np.nanmean(per, axis=0)
    ids = [m["cid"] for m in C.meta("A")]
    order = np.argsort(ap["Phase 2 sensor RF"])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(24)
    if CANDIDATE:
        ax.vlines(x, ap["Phase 2 sensor RF"][order], ap["Phase 3 candidate"][order], color=GRID, lw=2)
    for label, color, *_ in items:
        ax.plot(x, ap[label][order], "o", ms=7, color=color, mec="white", mew=1, label=label)
    ax.set_xticks(x, [ids[i] for i in order], rotation=90, fontsize=7); ax.set_ylim(0, 1); ax.set_ylabel("Average precision"); ax.legend(fontsize=8); ax.grid(axis="x", visible=False)
    ax.set_title("Average precision by chiller (mean of the two load variants)")
    save(fig, "10_by_chiller")


def effects():
    v = pd.read_csv(C.OUT / "verdicts.csv")
    v = v[(v.model == "rf") | ((v.source == "p10")) ].copy()
    v["label"] = v.source + " " + v.change
    v["mean"] = (v.d_early_A + v.d_early_B) / 2
    v = v.sort_values("mean")
    fig, axes = plt.subplots(1, 2, figsize=(10, .24 * len(v) + 1), sharey=True)
    y = np.arange(len(v))
    for ax, col, title in zip(axes, ("d_early", "d_ap"), ("Change in faults warned 7+ days early", "Change in average precision")):
        ax.hlines(y, v[[f"{col}_A", f"{col}_B"]].min(axis=1), v[[f"{col}_A", f"{col}_B"]].max(axis=1), color=GRID, lw=2)
        ax.plot(v[f"{col}_A"], y, "o", color=BLUE, ms=5, label="variant A"); ax.plot(v[f"{col}_B"], y, "o", color=ORANGE, ms=5, label="variant B")
        ax.axvline(0, color=INK, lw=1); ax.set_title(title, fontsize=9)
    axes[0].set_yticks(y, v.label, fontsize=7); axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "11_effect_of_each_change")


FIGURES = (pr_curves, systems_compared, by_fault_family, lead_times, false_positives, importance, degradation_before_onset, learning_curves, calibration, by_chiller, effects)

if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a.startswith("candidate="):
            CANDIDATE = tuple(a.split("=", 1)[1].split(":", 1))
    only = [a for a in sys.argv[1:] if "=" not in a]
    for f in FIGURES:
        if only and f.__name__ not in only:
            continue
        try:
            f(); print("drawn", f.__name__, flush=True)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "- missing", e, flush=True)
        except Exception:
            print("FAILED", f.__name__); traceback.print_exc()
