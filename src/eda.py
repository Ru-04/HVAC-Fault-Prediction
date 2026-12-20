"""Exploratory figures for milestone M3.

Sensor analysis uses the TRAINING period only; validation and test stay unexplored.

    python src/eda.py     # writes outputs/figures and data/scenarios
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from dataset_checks import ROOT, label_summary, load_all, read_metadata, training_frame
from generate_data import load_config
from preprocessing import SENSORS, TRAIN_END, load_raw

INK, MUTED, GRID, CONTEXT = "#191919", "#666666", "#e7e7e7", "#b4b4b4"
# Fixed colour per scenario, in every figure.
COLORS = {"normal": "#257de0", "mechanical": "#f47230", "heat_transfer": "#00b894",
          "cooling": "#f2a600", "temporary_abnormality": "#ee7fac"}
NAMES = {"normal": "Normal", "mechanical": "Mechanical", "heat_transfer": "Heat transfer",
         "cooling": "Cooling perf.", "temporary_abnormality": "Temporary"}
SHORT = {"Outdoor_Temp_C": "Outdoor °C", "Indoor_Temp_C": "Indoor °C", "Humidity_%": "Humidity %",
         "Chiller_Load_%": "Load %", "Supply_Air_Temp_C": "Supply air °C", "Return_Air_Temp_C": "Return air °C",
         "Power_kW": "Power kW", "COP": "COP", "Vibration_mm_s": "Vibration mm/s"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})


def context():
    """Everything the figures need, restricted to the training period."""
    clean, events, scenarios = load_all()
    train = clean[clean.index < TRAIN_END].copy()
    train["Output_per_load"] = train["COP"] * train["Power_kW"] / train["Chiller_Load_%"]
    scen = scenarios.loc[train.index]
    events = events[events["onset"] < TRAIN_END].reset_index(drop=True)
    return {"clean": clean, "train": train, "scen": scen, "events": events}


def daily(frame):
    return frame.resample("1D").mean(numeric_only=True)


def healthy_vs_degraded(c):
    train, phase, spec = c["train"], c["scen"]["phase"], load_config()["sensors"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5))
    for ax, sensor in zip(axes.flat, SENSORS):
        low, high = train[sensor].quantile(0.001), train[sensor].quantile(0.999)
        step = 10.0 ** -spec[sensor]["decimals"]                 # sensor resolution
        width = step * max(1, np.ceil((high - low) / 35 / step))  # whole steps, so no comb pattern
        bins = np.arange(low - step / 2, high + width, width)
        for label, mask, color in [("Healthy", phase == "healthy", COLORS["normal"]),
                                   ("Degrading (pre-fault)", phase == "degradation", COLORS["mechanical"])]:
            ax.hist(train.loc[mask, sensor].dropna(), bins=bins, density=True, histtype="step", lw=1.6, color=color, label=label)
        ax.set_title(SHORT[sensor])
        ax.set_yticks([])
    fig.suptitle("Sensor distributions, healthy versus degrading (training)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def correlation(c):
    healthy = c["train"].loc[c["scen"]["phase"] == "healthy", SENSORS]
    matrix = healthy.corr()
    cmap = LinearSegmentedColormap.from_list("diverging", ["#257de0", "#efefef", "#ec4647"])
    fig, ax = plt.subplots(figsize=(7.2, 6))
    image = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    labels = [SHORT[s] for s in SENSORS]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(image, shrink=0.8, label="Pearson correlation")
    ax.set_title("Correlation between sensors, healthy training rows")
    return fig


def daily_and_seasonal(c):
    healthy = c["train"][c["scen"]["phase"] == "healthy"]
    seasons = [("Jan–Mar (warm)", [1, 2, 3], COLORS["mechanical"]), ("Jun–Aug (cool)", [6, 7, 8], COLORS["normal"])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, sensor in zip(axes, ["Outdoor_Temp_C", "Chiller_Load_%", "Power_kW", "COP"]):
        for label, months, color in seasons:
            part = healthy[healthy.index.month.isin(months)]
            ax.plot(part.groupby(part.index.hour)[sensor].mean(), color=color, label=label)
        ax.set_title(SHORT[sensor])
        ax.set_xlabel("hour of day")
        ax.set_xticks(range(0, 25, 6))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    return fig


def fault_timeline(c):
    days, events = daily(c["train"]), c["events"]
    panels = ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Output_per_load"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    for ax, column in zip(axes, panels):
        ax.plot(days[column], color=INK, lw=1)
        ax.set_ylabel(SHORT.get(column, "Output per load"))
        for e in events.itertuples():
            ax.axvspan(e.degradation_start, e.onset, color=COLORS[e.type], alpha=0.22, lw=0)
            ax.axvspan(e.onset, e.fault_end, color=INK, alpha=0.8, lw=0)
    for e in events.itertuples():
        axes[0].annotate(e.event_id, (e.onset, 1.02), xycoords=("data", "axes fraction"), ha="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k], alpha=0.35) for k in ["mechanical", "heat_transfer", "cooling"]]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=INK))
    fig.legend(handles, ["Mechanical degradation", "Heat transfer degradation", "Cooling degradation", "Fault = 1"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.995))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Daily means and fault episodes (training)", y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def normal_operation(c):
    week = c["train"].loc["2026-04-06":"2026-04-12"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 7), sharex=True)
    for ax, sensor in zip(axes, ["Outdoor_Temp_C", "Chiller_Load_%", "Power_kW", "COP"]):
        ax.plot(week[sensor], color=COLORS["normal"], lw=1.2)
        ax.set_ylabel(SHORT[sensor])
    axes[0].set_title("Scenario 1, normal operation: one week in April 2026 (Monday to Sunday)")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    return fig


def fault_trajectories(c, fault_type, columns, title):
    """Scenarios 2 to 4: every training fault of one type, aligned on its onset."""
    train, events = c["train"], c["events"][c["events"]["type"] == fault_type]
    fig, axes = plt.subplots(len(columns), len(events), figsize=(4 * len(events), 2.5 * len(columns)),
                             sharey="row", sharex="col", squeeze=False)
    for col, e in enumerate(events.itertuples()):
        window = train.loc[e.degradation_start - pd.Timedelta(days=7) : e.recovery_end + pd.Timedelta(days=5)]
        x = (window.index - e.onset) / pd.Timedelta(days=1)
        for row, column in enumerate(columns):
            ax = axes[row, col]
            ax.plot(x, window[column], color=CONTEXT, lw=0.5, label="15-minute reading")
            ax.plot(x, window[column].rolling(96, min_periods=48).mean(), color=COLORS[fault_type], label="trailing 24 h mean")
            ax.axvline((e.degradation_start - e.onset) / pd.Timedelta(days=1), color=MUTED, ls=":", lw=1)
            ax.axvspan(0, (e.fault_end - e.onset) / pd.Timedelta(days=1), color=INK, alpha=0.15, lw=0)
            if col == 0:
                ax.set_ylabel(SHORT.get(column, "Output per load"))
        axes[0, col].set_title(f"{e.event_id}: onset {e.onset:%d %b %Y}")
        axes[-1, col].set_xlabel("days from fault onset")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title + "  (dotted: degradation starts; shaded: Fault = 1; right of shading: maintenance)", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def mechanical(c):
    return fault_trajectories(c, "mechanical", ["Vibration_mm_s", "COP"], "Scenario 2, mechanical degradation")


def heat_transfer(c):
    return fault_trajectories(c, "heat_transfer", ["COP", "Output_per_load"], "Scenario 3, heat transfer degradation")


def cooling(c):
    return fault_trajectories(c, "cooling", ["Supply_Air_Temp_C", "Indoor_Temp_C"], "Scenario 4, cooling degradation")


def temporary_versus_sustained(c):
    """Scenario 5: look-alikes that do not end in a fault, on the same scale as real degradation."""
    train, events = c["train"], c["events"]
    table = read_metadata("disturbances", parse_dates=["start", "end"])
    margin = pd.Timedelta(days=5)

    def isolated(kind):
        """First training disturbance of this kind that does not touch a real fault episode."""
        for d in table[table["kind"] == kind].itertuples():
            clear = all(d.end < e.degradation_start or d.start > e.recovery_end for e in events.itertuples())
            if kind not in ("false_precursor", "setpoint_change"):   # keep it out of false precursor windows
                others = table[table["kind"] == "false_precursor"]
                clear = clear and all(d.end + margin < o.start or d.start - margin > o.end for o in others.itertuples())
            if clear and d.start >= train.index[0] and d.end < train.index[-1]:
                return d
        raise ValueError(f"no isolated {kind} in training")

    def show(ax, start, column, color, title):
        # The window is trimmed so that no neighbouring real episode appears in it.
        first = max([start - margin] + [e.recovery_end for e in events.itertuples() if e.recovery_end <= start])
        last = min([start + 3 * margin] + [e.degradation_start for e in events.itertuples() if e.degradation_start > start])
        if title.startswith("Real"):
            first, last = start - margin, start + 3 * margin
        data = train.loc[first:last]
        x = (data.index - start) / pd.Timedelta(days=1)
        ax.plot(x, data[column], color=CONTEXT, lw=0.5)
        ax.plot(x, data[column].rolling(96, min_periods=24).mean(), color=color)
        ax.set_title(title)

    fig, axes = plt.subplots(3, 3, figsize=(13, 8.4), sharey="row")
    rows = [
        ("Vibration_mm_s", "mechanical", [("vibration_spike", "Vibration spike"), ("false_precursor", "False precursor")]),
        ("COP", "heat_transfer", [("efficiency_dip", "Efficiency dip"), ("false_precursor", "False precursor")]),
        ("Supply_Air_Temp_C", "cooling", [("setpoint_change", "Set-point change"), ("capacity_dip", "Capacity dip")]),
    ]
    for row, (column, fault_type, pair) in enumerate(rows):
        for col, (name, title) in enumerate(pair):
            d = isolated(name)
            show(axes[row, col], d.start, column, COLORS["temporary_abnormality"], f"{title}, {d.start:%b %Y} (no fault)")
            axes[row, col].axvspan(0, (d.end - d.start) / pd.Timedelta(days=1), color=COLORS["temporary_abnormality"],
                                   alpha=0.12, lw=0)
        event = events[events["type"] == fault_type].iloc[0]
        show(axes[row, 2], event.onset - 3 * margin, column, COLORS[fault_type],
             f"Real degradation before {event.event_id} (onset at day 15)")
        axes[row, 0].set_ylabel(SHORT[column])
    for ax in axes[-1]:
        ax.set_xlabel("days (shaded: disturbance active)")
    fig.suptitle("Scenario 5, temporary abnormalities versus sustained deterioration (grey: reading; colour: 24 h mean)")
    fig.tight_layout()
    return fig


def scenario_comparison(c):
    train, scen = c["train"], c["scen"]
    usable = scen["phase"] != "recovery"
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    columns = ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Output_per_load"]
    for ax, column in zip(axes, columns):
        for i, kind in enumerate(COLORS):
            rows = usable & (scen["scenario"] == kind) & (scen["phase"] != "fault")
            box = ax.boxplot(train.loc[rows, column].dropna(), positions=[i], widths=0.6, showfliers=False,
                             whis=(2, 98), patch_artist=True)
            box["boxes"][0].set(facecolor=COLORS[kind], alpha=0.6)
            box["medians"][0].set(color=INK)
        ax.set_xticks(range(len(COLORS)), [NAMES[k] for k in COLORS], rotation=45, ha="right")
        ax.set_title(SHORT.get(column, "Output per load"))
    fig.suptitle("Five scenarios compared, pre-fault rows only (box: quartiles; whiskers: 2nd to 98th percentile)")
    fig.tight_layout()
    return fig


def cooling_overlap(c):
    """How far supply air temperature separates cooling degradation from everything else."""
    train, _, _, label, scored = training_frame(c["clean"], c["events"])
    events = c["events"]
    value = train["Supply_Air_Temp_C"].rolling(96, min_periods=48).mean()
    cooling = events[(events["type"] == "cooling") & (events["onset"] <= train.index[-1])]
    not_near = scored & (label == 0)        # same rows as the separability numbers; includes recovery
    bins = np.arange(13.6, 17.01, 0.1)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.hist(value[not_near].dropna(), bins=bins, density=True, color=CONTEXT, alpha=0.7, label="No fault within 14 days")
    for low, high, color, label in [(5, 14, "#84b9f3", "Cooling fault in 5 to 14 days"), (0, 5, "#0f4a96", "Cooling fault within 5 days")]:
        rows = np.zeros(len(train), dtype=bool)
        for onset in cooling["onset"]:
            rows |= (train.index >= onset - pd.Timedelta(days=high)) & (train.index < onset - pd.Timedelta(days=low))
        ax.hist(value[rows].dropna(), bins=bins, density=True, histtype="step", lw=1.8, color=color, label=label)
    ax.axvline(value[not_near].quantile(0.99), color=INK, ls=":", lw=1)
    ax.set_xlabel("supply air temperature, trailing 24 h mean, °C (dotted: 99th percentile without a fault)")
    ax.set_yticks([])
    ax.set_title(f"Cooling degradation against all other behaviour (training, {len(cooling)} cooling faults)")
    ax.legend()
    return fig


def power_versus_load(c):
    train, scen = c["train"], c["scen"]
    usable = train[["Chiller_Load_%", "Power_kW"]].notna().all(axis=1) & ~scen["phase"].isin(["fault", "recovery"])
    bins = np.arange(35, 91, 5)
    medians = {}
    for kind in COLORS:
        part = train[usable & (scen["scenario"] == kind)]
        grouped = part.groupby(pd.cut(part["Chiller_Load_%"], bins), observed=False)["Power_kW"]
        medians[kind] = grouped.median().where(grouped.size() >= 50)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    everything = train[usable]
    left.scatter(everything["Chiller_Load_%"], everything["Power_kW"], s=3, color=CONTEXT, alpha=0.3, lw=0)
    left.set_title("Power against load, all pre-fault training rows")
    left.set_xlabel("Load %")
    left.set_ylabel("Power kW")
    centres = bins[:-1] + 2.5
    for kind in list(COLORS)[1:]:
        right.plot(centres, 100 * (medians[kind].to_numpy() / medians["normal"].to_numpy() - 1), color=COLORS[kind],
                   marker="o", ms=4, label=NAMES[kind])
    right.axhline(0, color=INK, lw=1)
    right.set_title("Extra power at the same load, against normal (median)")
    right.set_xlabel("Load %")
    right.set_ylabel("% above normal")
    right.legend(ncol=2)
    fig.tight_layout()
    return fig


def missing_and_gaps(c):
    raw = load_raw()
    clean = c["clean"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
    y = np.arange(len(SENSORS))
    left.barh(y, raw[SENSORS].isna().sum(), 0.6, color=COLORS["mechanical"])
    left.set_yticks(y, [SHORT[s] for s in SENSORS])
    left.invert_yaxis()
    left.set_title("Missing cells in the raw file (0 after cleaning)")
    gap_rows = clean["is_gap"].resample("1D").sum()
    gap_rows = gap_rows[gap_rows > 0]
    right.vlines(gap_rows.index, 0, gap_rows, color=COLORS["mechanical"], lw=3, label="Rows lost in a gap")
    for day, rows in gap_rows.items():
        right.annotate(f"{rows:.0f}", (day, rows), ha="center", va="bottom", fontsize=8)
    duplicated = raw.loc[raw["Timestamp"].duplicated(), "Timestamp"]
    right.plot(duplicated, np.full(len(duplicated), -7), "|", ms=9, color=COLORS["normal"], label="Duplicated timestamp")
    right.set_ylim(-14, 115)
    right.set_ylabel("rows lost that day")
    right.set_title("Gaps and duplicates over time (whole period, quality only)")
    right.legend(loc="upper left")
    fig.tight_layout()
    return fig


def cleaning_before_after(c):
    raw = load_raw().drop_duplicates("Timestamp").set_index("Timestamp")
    log = read_metadata("corruption_log", parse_dates=["Timestamp"])
    log = log[(log["Timestamp"] < TRAIN_END) & (log["column"] != "*")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, issue in zip(axes, ["outlier", "invalid", "frozen"]):
        entry = log[log["issue"] == issue].iloc[0]
        half = pd.Timedelta(hours=12)
        window = slice(entry["Timestamp"] - half, entry["Timestamp"] + half)
        sensor = entry["column"]
        ax.plot(raw.loc[window, sensor], color=COLORS["mechanical"], lw=1, marker=".", ms=4, label="Raw")
        ax.plot(c["clean"].loc[window, sensor], color=COLORS["normal"], lw=1.6, label="Cleaned")
        ax.set_title(f"Injected {issue}: {SHORT[sensor]}")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Hh"))
        ax.tick_params(axis="x", rotation=30)
    axes[0].legend()
    fig.tight_layout()
    return fig


def fault_and_label_share(c):
    summary = label_summary(c["clean"], read_metadata("fault_events", parse_dates=["onset", "fault_end"]),
                            load_config())
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(3)
    for offset, key, label, color in [(-0.2, "fault_percent", "Raw Fault = 1 rows", COLORS["mechanical"]),
                                      (0.2, "positive_percent", "Scored rows labelled 'onset within 14 days'", COLORS["normal"])]:
        values = [summary[s][key] for s in summary]
        bars = ax.bar(x + offset, values, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_xticks(x, [f"{s} ({summary[s]['fault_episodes']} faults)" for s in summary])
    ax.set_ylim(0, 65)
    ax.set_ylabel("% of rows")
    ax.legend(loc="upper left")
    return fig


FIGURES = {
    "01_healthy_vs_degraded": healthy_vs_degraded, "02_correlation": correlation,
    "03_daily_seasonal": daily_and_seasonal, "04_fault_timeline": fault_timeline,
    "05_scenario_normal": normal_operation, "06_scenario_mechanical": mechanical,
    "07_scenario_heat_transfer": heat_transfer, "08_scenario_cooling": cooling,
    "09_scenario_temporary": temporary_versus_sustained, "10_scenario_comparison": scenario_comparison,
    "11_power_vs_load": power_versus_load, "12_missing_and_gaps": missing_and_gaps,
    "13_cleaning_before_after": cleaning_before_after, "14_fault_and_label_share": fault_and_label_share,
    "15_cooling_overlap": cooling_overlap,
}


def export_scenarios(c):
    """Five analytical subsets of the training period. NOT train/validation/test partitions."""
    out = ROOT / "data" / "scenarios"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for kind in COLORS:
        part = c["train"].loc[c["scen"]["scenario"] == kind, SENSORS + ["Fault"]]
        part.join(c["scen"][["phase", "event_id"]]).to_csv(out / f"{kind}.csv", date_format="%Y-%m-%d %H:%M")
        counts[kind] = len(part)
    return counts


def main():
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    c = context()
    for name, build in FIGURES.items():
        figure = build(c)
        figure.savefig(out / f"{name}.png")
        plt.close(figure)
    print(export_scenarios(c))


if __name__ == "__main__":
    main()
