"""Change a parameter and see the effect, without touching any saved file (for the walkthrough).

    python src/what_if.py                                   # the frozen XGBoost operating point, on validation
    python src/what_if.py --threshold 0.5 --k 48            # another alert rule
    python src/what_if.py --budget 2                        # re-choose the threshold for another false alert budget
    python src/what_if.py --horizon 7                       # relabel, retrain, re-choose the threshold
    python src/what_if.py --model rf --split test           # test or stress: for explanation only, not for choosing

A changed horizon changes the target, so the model is retrained in memory (seconds for rf and xgb, about half a
minute for lstm) and is shown on validation only. Threshold, k and budget reuse the saved model.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import dataset
import evaluation
from evaluate import dataset as evaluation_data
from modeling import KINDS, NAMES, available, development_data, info, load, load_model, predict
from select_thresholds import split_arrays
from train_models import FIT


def set_horizon(days):
    """Point the label and the alert rules at another horizon, for this process only."""
    rows = days * evaluation.STEPS_PER_DAY
    evaluation.future_onset_label.__defaults__ = (rows,)
    evaluation.alert_state.__defaults__ = (4, evaluation.STEPS_PER_DAY, rows)
    evaluation.score_notifications.__defaults__ = (rows,)
    dataset.HORIZON = rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=KINDS, default="xgb")
    parser.add_argument("--split", choices=["val", "test", "stress"], default="val")
    parser.add_argument("--horizon", type=int, default=14, help="days ahead that count as 'a fault is coming'")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--k", type=int, help="samples above threshold before an alert opens")
    parser.add_argument("--budget", type=float, help="re-choose threshold and k on validation for this budget")
    args = parser.parse_args()
    retrain = args.horizon != 14
    if retrain and args.split != "val":
        parser.error("a changed horizon is shown on validation only")
    if retrain:
        set_horizon(args.horizon)

    data, targets, features, _ = development_data()
    if retrain:     # a longer horizon also needs a longer purge at the end of each split
        from generate_data import load_config
        for name in ["train", "val"]:
            end = pd.Timestamp(load_config()["splits"][name][1])
            targets.loc[(targets["split"] == name) & (targets.index >= end - pd.Timedelta(days=args.horizon)),
                        "scored"] = False

    saved = info(args.model)["variants"]["all"]
    columns = saved["features"]
    usable = available(data)
    if retrain:
        scored = targets["scored"].to_numpy()
        arrays = {"features": features, "y": np.nan_to_num(targets["label"].to_numpy()).astype(int),
                  "train": np.flatnonzero((targets["split"] == "train").to_numpy() & scored),
                  "val": np.flatnonzero((targets["split"] == "val").to_numpy() & scored & usable)}
        if args.model == "lstm":
            arrays["train"] = arrays["train"][usable[arrays["train"]]]
        model = FIT[args.model](saved["settings"], arrays, columns)[0]
    else:
        model = load_model(args.model, "all")

    validation = split_arrays(data, targets, "val")
    validation_score = predict(args.model, model, columns, features, validation["mask"] & usable)[validation["mask"]]

    import json
    from modeling import MODELS
    frozen = json.loads((MODELS / "frozen.json").read_text())
    point = dict(frozen["approaches"][f"{args.model}|all"]["budgets"]["0.5"])
    if retrain or args.budget is not None:
        point = evaluation.operating_point(validation_score, validation["fault"], validation["onsets"],
                                           validation["label"], validation["scored"],
                                           args.budget if args.budget is not None else 0.5)
    threshold = args.threshold if args.threshold is not None else point["threshold"]
    k = args.k if args.k is not None else point["k"]

    if args.split == "val":
        part, score = validation, validation_score
    else:
        raw, splits, name, _ = evaluation_data(args.split)
        data, targets, features, _ = load(raw, splits)
        part = split_arrays(data, targets, name)
        score = predict(args.model, model, columns, features, part["mask"] & available(data))[part["mask"]]

    events = evaluation.evaluate_alerts(score, threshold, k, part["fault"], part["onsets"])[0]
    rows = evaluation.row_metrics(part["label"][part["scored"]], score[part["scored"]], threshold)
    leads = events.pop("leads")
    truth = part["label"][part["scored"]]
    print(f"{NAMES[args.model]} on {args.split}, horizon {args.horizon} d, threshold {threshold:.3f}, k {k}"
          f"{' (retrained in memory)' if retrain else ''}")
    print(f"  average precision {average_precision_score(truth, score[part['scored']]):.3f}"
          f" (no skill {truth.mean():.3f}); precision {rows['precision']:.2f}, recall {rows['recall']:.2f}")
    print(f"  faults {events['faults']}: detected {events['detected']}, early (7 d+) {events['early']};"
          f" lead days {[None if x is None else round(x, 1) for x in leads]}")
    print(f"  notifications {events['alerts']}: true {events['true_alerts']}, false {events['false_alerts']}"
          f" ({events['false_alerts_per_month']:.2f} per month); time in alert {events['share_of_time_in_alert']:.0%}")


if __name__ == "__main__":
    main()
