"""Gate G3: check the frozen pipeline and write the evidence to docs/G3_verification.md.

    python src/verify_g3.py

No test-period outcome is read: models score validation rows only. Exit code 1 if any check fails.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from dataset import window_count
from evaluate import check_frozen
from evaluation import HORIZON
from features import prepare
from generate_data import load_config
from modeling import (KINDS, MODELS, ROOT, SEQUENCE, VARIANTS, available, development_data, frozen_preprocessing,
                      info, load_model, lstm_columns, make_sequences, scale)
from preprocessing import SENSORS, load_raw
from select_thresholds import BUDGETS, all_scores, select, split_arrays

PIPELINE = ["preprocessing", "dataset", "features", "modeling", "train_models", "select_thresholds"]
METADATA_WORDS = ["read_metadata", "fault_events", "row_scenarios", "corruption_log", '"disturbances"', "disturbances.csv",
                  "data/metadata"]        # ways of reading it, not mentions of the word
TEST_FILES = ["environment", "frozen", "generation", "data_versions", "preprocessing", "diagnostics", "alerts",
              "features", "models"]
checks = []


def check(name, passed, evidence):
    checks.append((name, bool(passed), evidence))
    print(("PASS " if passed else "FAIL ") + name + ": " + evidence, flush=True)


def run_test_file(name):
    result = subprocess.run([sys.executable, "-m", "pytest", f"tests/test_{name}.py", "-q", "-p", "no:cacheprovider"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    return name, result.returncode, (result.stdout.strip().splitlines() or [f"no output, exit code {result.returncode}"])[-1]


def run_tests():
    # three at a time: nine exhausted this machine's virtual memory and processes died without output
    with ThreadPoolExecutor(max_workers=3) as pool:
        lines = list(pool.map(run_test_file, TEST_FILES))
    check("All test files pass", all(code == 0 for _, code, _ in lines),
          "; ".join(f"{name}: {summary}" for name, _, summary in lines))


def main():
    frozen = json.loads((MODELS / "frozen.json").read_text())
    try:
        check_frozen(frozen)
        check("Frozen files match their checksums", True, f"{len(frozen['files'])} models, data, config and code files")
    except SystemExit as error:
        check("Frozen files match their checksums", False, str(error))

    splits = load_config()["splits"]
    data, targets, features, dictionary = development_data()
    test_start = pd.Timestamp(splits["test"][0])
    check("Model development holds no test rows", data.index.max() < test_start,
          f"last row used {data.index.max()}, test starts {test_start}")

    # causality and test independence: score validation from the FULL series with every test reading altered
    raw = load_raw()
    later = raw["Timestamp"] >= test_start
    raw.loc[later, SENSORS] = raw.loc[later, SENSORS] * 1.5 + 2
    full_data, full_targets, full_features, _, _ = prepare(raw, splits, frozen_preprocessing())
    validation = split_arrays(full_data, full_targets, "val")
    scores = all_scores(full_data, full_features, validation["mask"] & available(full_data))
    saved = pd.read_csv(ROOT / "outputs" / "predictions" / "validation_scores.csv")
    worst = max(np.nanmax(np.abs(scores[n][validation["mask"]] - saved[n].to_numpy())) for n in saved.columns[3:])
    check("Future readings cannot change earlier scores", worst < 1e-4,
          f"all test readings altered; largest change in any validation score {worst:.1e} across {len(saved.columns) - 3} approaches")

    differences = []
    for name, score in scores.items():
        chosen = select(score[validation["mask"]], validation)
        for budget in map(str, BUDGETS):
            a, b = chosen["budgets"][budget], frozen["approaches"][name]["budgets"][budget]
            if a["k"] != b["k"] or not np.isclose(a["threshold"], b["threshold"], atol=1e-4):
                differences.append((name, budget, a["threshold"], b["threshold"]))
    check("Thresholds come from validation only", not differences,
          f"recomputed with altered test readings: {len(scores) * len(BUDGETS)} operating points, "
          f"{len(differences)} differ {differences[:3]}")

    # chronology and purge
    text, ordered, previous = [], True, None
    for name in ["train", "val", "test"]:
        times = full_targets.index[(full_targets["split"] == name) & full_targets["scored"]]
        ordered &= times.max() + pd.Timedelta(days=14) < pd.Timestamp(splits[name][1])
        ordered &= previous is None or times.min() >= previous
        previous = times.max() + pd.Timedelta(days=14)
        text.append(f"{name} {times.min():%Y-%m-%d} to {times.max():%Y-%m-%d}")
    check("Splits are chronological and label windows stay inside their split", ordered, ", ".join(text))

    # target alignment
    onset = targets["onset"].to_numpy()
    expected = window_count(onset, ahead=HORIZON) > 0
    known = targets["label"].notna().to_numpy()
    label_ok = bool(((targets["label"].to_numpy()[known] == 1) == expected[known]).all())
    columns = lstm_columns(dictionary, "all")
    scaler = load_model("lstm", "all")[1]
    matrix = scale(features, columns, scaler)
    ends = np.random.default_rng(0).choice(np.flatnonzero(available(data) & targets["scored"].to_numpy()), 500, replace=False)
    sequences = make_sequences(matrix, ends)
    check("Targets align with their inputs", label_ok and np.array_equal(sequences[:, -1], matrix[ends]),
          f"label = onset within (t, t+14d] on all {int(known.sum())} known rows; 500 random LSTM sequences of "
          f"{SEQUENCE} steps end on their target row")

    # inputs free of simulator metadata
    used = {f for k in KINDS for v in VARIANTS for f in info(k)["variants"][v]["features"]}
    mentions = [f"{p}.py: {w}" for p in PIPELINE for w in METADATA_WORDS
                if w in (ROOT / "src" / f"{p}.py").read_text(encoding="utf-8")]
    check("No simulator metadata reaches the models", used <= set(dictionary["feature"]) and not mentions,
          f"{len(used)} distinct input features, all in the feature dictionary; metadata references in pipeline code: "
          f"{mentions or 'none'}")

    # saved models agree with their recorded feature lists
    widths = []
    for kind in KINDS:
        for variant in VARIANTS:
            model = load_model(kind, variant)
            width = model[0].input_shape[-1] if kind == "lstm" else model.n_features_in_
            widths.append(width == len(frozen["approaches"][f"{kind}|{variant}"]["features"]))
    check("Saved models load and expect the frozen feature lists", all(widths), f"{sum(widths)} of {len(widths)} models")

    run_tests()

    passed = all(ok for _, ok, _ in checks)
    lines = ["# Gate G3: verification before test evaluation", "",
             f"**Result: {'all checks passed' if passed else 'FAILED'}.** Written by `python src/verify_g3.py` "
             f"on {pd.Timestamp.now():%Y-%m-%d %H:%M}.",
             "G3 was pre-authorised by the user on 2026-12-20, on condition that the essential checks pass.", "",
             "| Check | Result | Evidence |", "|-------|--------|----------|"]
    lines += [f"| {name} | {'Pass' if ok else '**Fail**'} | {evidence.replace('|', '/')} |" for name, ok, evidence in checks]
    lines += ["", "## Frozen operating points (chosen on validation)", "",
              f"Validation positive share: {frozen['validation_positive_share']:.3f}. It has 3 faults, so every number here is coarse.",
              "", "| Approach | Average precision | Budget | Threshold | k | Early | Detected | False alerts / month | Time in alert |",
              "|" + "---|" * 9]
    for name, entry in frozen["approaches"].items():
        for budget, point in entry["budgets"].items():
            e = point["validation_events"]
            lines.append(f"| {name.replace('|', ', ')} | {entry['average_precision']:.3f} | {budget} | "
                         f"{point['threshold']:.3f} | {point['k']} | {e['early']} of {e['faults']} | {e['detected']} | "
                         f"{e['false_alerts_per_month']:.2f} | {e['share_of_time_in_alert']:.0%} |")
    busy = [f"{name.replace('|', ', ')} at {budget}: {point['validation_events']['share_of_time_in_alert']:.0%}"
            for name, entry in frozen["approaches"].items() for budget, point in entry["budgets"].items()
            if point["validation_events"]["share_of_time_in_alert"] > 0.6]
    lines += ["", "**Warning: near-permanent alerts.** These operating points keep an alert open more than 60% of the time, "
                  "so their event results say little (an alert that re-opens every 14 days stays within the false alert "
                  "count). They follow from the approved selection rule and are kept: " + ("; ".join(busy) or "none") + "."]
    lines += ["", f"**Model recommended on validation** (most early warnings at 0.5, then average precision), named before "
                  f"any test score: `{frozen['validation_choice']}`.", "",
              "## What these checks do not cover", "",
              "- Features were designed by people who know how the simulator works.",
              "- Some validation and test readings were inspected while the cleaning rules were refined (see G2_review.md, section 7).",
              "- Validation is used for early stopping, configuration and thresholds, so validation results are optimistic.", ""]
    (ROOT / "docs" / "G3_verification.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("ALL PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
