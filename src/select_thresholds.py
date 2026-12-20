"""Choose every operating point on validation, then freeze the pipeline (Gate G3).

    python src/select_thresholds.py

Writes models/frozen.json (thresholds, feature lists, settings, checksums). Only development data
is loaded: it holds no row from the test period.
"""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluation import HORIZON, evaluate_alerts, no_skill_baseline, operating_point, row_metrics
from modeling import (KINDS, MODELS, NAMES, ROOT, VARIANTS, artifact, available, baseline_scores, development_data,
                      info, load_model, predict)

BUDGETS = [0.5, 1.0]        # false alerts per month (D4)
CODE = ["preprocessing", "dataset", "features", "evaluation", "modeling", "train_models", "select_thresholds",
        "evaluate", "generate_data"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_arrays(data, targets, name):
    """Arrays for one split: mask, fault, onset positions, label and scored rows."""
    inside = (targets["split"] == name).to_numpy()
    part = targets[inside]
    return {
        "mask": inside,
        "fault": np.nan_to_num(part["fault"].to_numpy()),
        "onsets": np.flatnonzero(part["onset"].to_numpy()),
        "label": np.nan_to_num(part["label"].to_numpy()).astype(int),
        "scored": part["scored"].to_numpy() & available(data)[inside],
    }


def select(score, split):
    """Operating points at each false alert budget, with the validation results they were chosen on."""
    usable = split["scored"]
    chosen = {"average_precision": float(average_precision_score(split["label"][usable], score[usable]))
              if len(np.unique(score[usable])) > 1 else float(split["label"][usable].mean()), "budgets": {}}
    for budget in BUDGETS:
        point = operating_point(score, split["fault"], split["onsets"], split["label"], usable, budget)
        events = evaluate_alerts(score, point["threshold"], point["k"], split["fault"], split["onsets"])[0]
        rows = row_metrics(split["label"][usable], score[usable], point["threshold"])
        events.pop("leads")
        chosen["budgets"][str(budget)] = {**point, "validation_events": events, "validation_rows": rows}
    return chosen


def all_scores(data, features, rows):
    """Scores of the nine models and the baselines where `rows` is True."""
    scores, columns = {}, {}
    for kind in KINDS:
        for variant in VARIANTS:
            columns[f"{kind}|{variant}"] = info(kind)["variants"][variant]["features"]
            scores[f"{kind}|{variant}"] = predict(kind, load_model(kind, variant), columns[f"{kind}|{variant}"],
                                                  features, rows)
    scores.update(baseline_scores(data, rows))
    return scores


def main():
    data, targets, features, _ = development_data()
    validation = split_arrays(data, targets, "val")
    rows = validation["mask"] & available(data)
    scores = all_scores(data, features, rows)

    frozen = {"alert_rules": {"horizon_samples": HORIZON, "close_after_h": 24, "expire_days": 14},
              "budgets": BUDGETS, "validation_positive_share": float(validation["label"][validation["scored"]].mean()),
              "approaches": {}}
    for name, score in scores.items():
        entry = select(score[validation["mask"]], validation)
        if "|" in name:
            kind, variant = name.split("|")
            details = info(kind)["variants"][variant]
            entry.update({"settings": details["settings"], "features": details["features"],
                          "train_seconds": details["train_seconds"]})
        frozen["approaches"][name] = entry
    frozen["no_skill"] = no_skill_baseline(validation["onsets"], validation["fault"], budgets=BUDGETS)

    # the model to recommend is named now, from validation, so test results cannot pick it
    ranking = sorted(KINDS, key=lambda k: (
        frozen["approaches"][f"{k}|all"]["budgets"]["0.5"]["validation_events"]["early"],
        frozen["approaches"][f"{k}|all"]["average_precision"]), reverse=True)
    frozen["validation_choice"] = ranking[0]

    files = [artifact(k, v) for k in KINDS for v in VARIANTS]
    files += [MODELS / f"lstm_{v}_scaler.joblib" for v in VARIANTS] + [MODELS / "preprocessing.joblib"]
    files += [ROOT / "data" / "raw" / "v2" / "hvac_raw.csv", ROOT / "config" / "generation_config.json",
              ROOT / "config" / "generation_config_stress.json"]
    files += [ROOT / "src" / f"{name}.py" for name in CODE]
    frozen["files"] = {f.relative_to(ROOT).as_posix(): sha256(f) for f in files}
    (MODELS / "frozen.json").write_text(json.dumps(frozen, indent=1))

    table = pd.DataFrame({"label": targets["label"], "scored": targets["scored"],
                          **{n: s for n, s in scores.items() if n != "always alert"}}, index=data.index)
    table[validation["mask"]].to_csv(ROOT / "outputs" / "predictions" / "validation_scores.csv",
                                     date_format="%Y-%m-%d %H:%M", lineterminator="\n", float_format="%.6f")

    print(f"validation positive share {frozen['validation_positive_share']:.3f}; recommended: {NAMES[ranking[0]]}")
    for name, entry in frozen["approaches"].items():
        line = [f"{name:32s} AP {entry['average_precision']:.3f}"]
        for budget, point in entry["budgets"].items():
            e = point["validation_events"]
            line.append(f"| {budget}: thr {point['threshold']:.3f} k {point['k']:>2} early {e['early']}/{e['faults']}"
                        f" det {e['detected']} FA/m {e['false_alerts_per_month']:.2f} in-alert {e['share_of_time_in_alert']:.0%}")
        print(" ".join(line))
    print("no-skill", frozen["no_skill"])


if __name__ == "__main__":
    (ROOT / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
    main()
