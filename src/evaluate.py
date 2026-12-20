"""Score the frozen pipeline on the test period (M6) or on the seed-100 set (M7). Nothing is fitted.

    python src/evaluate.py test
    python src/evaluate.py stress     # needs: python src/generate_data.py --config config/generation_config_stress.json

Fault types are read from simulator metadata to report results per type. They are never model input.
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from evaluation import STEPS_PER_DAY, evaluate_alerts, row_metrics, score_notifications
from generate_data import data_paths, load_config
from modeling import KINDS, MODELS, NAMES, ROOT, VARIANTS, available, baseline_scores, info, load, load_model, predict
from preprocessing import load_raw
from select_thresholds import sha256, split_arrays

METRICS = ROOT / "outputs" / "metrics"
PREDICTIONS = ROOT / "outputs" / "predictions"


def check_frozen(frozen):
    changed = [path for path, digest in frozen["files"].items() if sha256(ROOT / path) != digest]
    if changed:
        raise SystemExit(f"Frozen files changed since G3, refusing to evaluate: {changed}")


def no_skill_expected(days, onsets, fault):
    """Average result of an alert every `days` days over every start offset."""
    period, n = days * STEPS_PER_DAY, len(fault)
    runs = [score_notifications(list(range(offset, n, period)), onsets, fault) for offset in range(0, period, 24)]
    keys = ["detected", "early", "late", "missed", "false_alerts", "false_alerts_per_month"]
    return {k: float(np.mean([r[k] for r in runs])) for k in keys}


def dataset(name):
    config = load_config(ROOT / "config" / ("generation_config.json" if name == "test"
                                            else "generation_config_stress.json"))
    raw_path, meta = data_paths(config["data_version"])
    events = pd.read_csv(meta / "fault_events.csv", parse_dates=["onset"])
    return load_raw(raw_path), config["splits"], name, events


def main(name):
    frozen = json.loads((MODELS / "frozen.json").read_text())
    check_frozen(frozen)
    raw, splits, split_name, events = dataset(name)
    data, targets, features, _ = load(raw, splits)
    part = split_arrays(data, targets, split_name)
    inside, rows = part["mask"], part["mask"] & available(data)
    times = data.index[inside]
    types = [events.loc[events["onset"] == times[o], "type"].iloc[0] for o in part["onsets"]]
    ids = [events.loc[events["onset"] == times[o], "event_id"].iloc[0] for o in part["onsets"]]
    usable, label = part["scored"], part["label"]

    scores, seconds = {}, {}
    for kind in KINDS:
        for variant in VARIANTS:
            key = f"{kind}|{variant}"
            model = load_model(kind, variant)
            start = time.perf_counter()
            scores[key] = predict(kind, model, frozen["approaches"][key]["features"], features, rows)[inside]
            seconds[key] = time.perf_counter() - start
    scores.update({k: v[inside] for k, v in baseline_scores(data, rows).items()})

    results, per_fault, alerts = [], [], {}
    for key, score in scores.items():
        approach = frozen["approaches"][key]
        ap = float(average_precision_score(label[usable], score[usable])) if key != "always alert" \
            else float(label[usable].mean())
        for budget, point in approach["budgets"].items():
            event, starts, state = evaluate_alerts(score, point["threshold"], point["k"], part["fault"], part["onsets"])
            row = row_metrics(label[usable], score[usable], point["threshold"])
            leads = event.pop("leads")
            kind, _, variant = key.partition("|")
            results.append({"approach": key, "model": NAMES.get(kind, kind), "variant": variant or "baseline",
                            "budget": float(budget), "threshold": point["threshold"], "k": point["k"],
                            "average_precision": ap, "positive_share": float(label[usable].mean()), **row, **event,
                            "train_seconds": approach.get("train_seconds"), "predict_seconds": seconds.get(key)})
            for fault_id, kind_of, lead in zip(ids, types, leads):
                per_fault.append({"approach": key, "budget": float(budget), "event": fault_id, "type": kind_of,
                                  "lead_days": lead, "outcome": "missed" if lead is None else
                                  ("early" if lead >= 7 else "late")})
            alerts[(key, budget)] = (starts, state)
    for budget, entry in frozen["no_skill"].items():
        days = entry["notify_every_days"]
        results.append({"approach": "fixed schedule", "model": f"alert every {days} days", "variant": "baseline",
                        "budget": float(budget.split("_")[1]), "faults": len(part["onsets"]),
                        **no_skill_expected(days, part["onsets"], part["fault"])})

    METRICS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(METRICS / f"{name}_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(per_fault).to_csv(METRICS / f"{name}_per_fault.csv", index=False, lineterminator="\n")

    predictions = []
    for kind in KINDS:
        key = f"{kind}|all"
        score = scores[key]
        table = pd.DataFrame({
            "timestamp": times.strftime("%Y-%m-%d %H:%M"),
            "model": NAMES[kind],
            "label": pd.array(np.where(targets.loc[inside, "label"].notna(), label, np.nan), dtype="Int64"),
            "fault": data.loc[inside, "Fault"].to_numpy(),
            "scored": usable.astype(int),
            "score": np.round(score, 6),
            "failure_probability_percent": np.round(100 * score, 2),
        })
        for budget in frozen["approaches"][key]["budgets"]:
            starts, state = alerts[(key, budget)]
            new = np.zeros(len(score), dtype=int)
            new[starts] = 1
            table[f"alert_open_{budget}"] = state.astype(int)
            table[f"new_alert_{budget}"] = new
        predictions.append(table)
    pd.concat(predictions).to_csv(PREDICTIONS / f"{name}_predictions.csv", index=False, lineterminator="\n")

    calibration = {}
    for kind in KINDS:
        score, truth = scores[f"{kind}|all"][usable], label[usable]
        bins = np.clip((score * 10).astype(int), 0, 9)
        calibration[kind] = {
            "brier": float(brier_score_loss(truth, score)),
            "brier_of_constant_share": float(truth.mean() * (1 - truth.mean())),
            "bins": [{"mean_score": float(score[bins == b].mean()), "observed_share": float(truth[bins == b].mean()),
                      "rows": int((bins == b).sum())} for b in range(10) if (bins == b).any()],
        }
    (METRICS / f"{name}_calibration.json").write_text(json.dumps(calibration, indent=1))

    shown = pd.DataFrame(results).set_index(["approach", "budget"])
    columns = ["average_precision", "precision", "recall", "f1", "detected", "early", "false_alerts_per_month",
               "share_of_time_in_alert"]
    print(f"{name}: scored rows {int(usable.sum())}, positive share {label[usable].mean():.3f}, faults {list(zip(ids, types))}")
    print(shown[columns].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
