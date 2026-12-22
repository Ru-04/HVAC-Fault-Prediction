"""Tests for the submission-readiness work: frozen candidate untouched, sealed data untouched, sealed runner safe by construction, reports consistent.
Run: python -m pytest phase3/tests_submission -q"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "phase3" / "src" / "submission"
OUT = ROOT / "phase3" / "outputs_submission"
sys.path.insert(0, str(SRC))
# An extracted archive does not keep file modification times, so tests that compare modification times cannot be run there (content hashes are checked by
# frozen_manifest.py verify and MANIFEST.csv instead). They are skipped, with this reason, only when MANIFEST.csv sits at the root (archive layout).
EXTRACTED = (ROOT / "MANIFEST.csv").exists()
needs_mtimes = pytest.mark.skipif(EXTRACTED, reason="extracted archive: file modification times are not preserved")


def test_frozen_candidate_matches_manifest():
    done = subprocess.run([sys.executable, str(SRC / "frozen_manifest.py"), "verify"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_sealed_runner_refuses_without_owner_approval():
    import sealed_final_eval as S
    if S.APPROVAL.exists():
        pytest.skip("owner approval file exists: the real run is allowed")
    with pytest.raises(SystemExit) as stop:
        S.preconditions(S.REAL, True, None)
    assert "OWNER_APPROVAL" in str(stop.value)


def test_sealed_runner_never_refits_or_writes_models():
    for name in ("sealed_final_eval.py", "frozen_scoring.py", "original_report.py"):
        text = (SRC / name).read_text(encoding="utf-8")
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(("#", '"""')))
        assert "fit_predict(" not in code and ".fit(" not in code, name
        # the sealed runner saves its SCORES (scored_<variant>.joblib) and nothing else; any other dump, and any write into the models folder, is refused
        dumps = re.findall(r"joblib\.dump\((.*)", code)
        assert all("scored_" in d for d in dumps) and (name == "sealed_final_eval.py" or not dumps), (name, dumps)
        assert "phase3/models" not in code.replace("\\", "/") or name == "frozen_scoring.py", name     # frozen_scoring only READS the forests


def test_sealed_data_not_read_by_the_reports():
    for name in ("original_report.py", "alert_check.py", "dataset_requirements.py", "frozen_scoring.py", "check_tensorflow_env.py"):
        text = (SRC / name).read_text(encoding="utf-8")
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        assert not re.search(r"""["']final_test""", code.replace("never final_test*", "")), name


@needs_mtimes
def test_sealed_metadata_unchanged_since_baseline():
    inv = json.loads((ROOT / "phase3" / "outputs_v5" / "baseline" / "protected_inventory.json").read_text())["files"]
    sealed = {k: v for k, v in inv.items() if "/final_test" in k}
    assert sealed
    for rel, meta in list(sealed.items())[::25]:                 # sample: size and modification time only, nothing is opened
        st = (ROOT / rel).stat()
        assert (st.st_size, st.st_mtime_ns) == (meta["size"], meta["mtime_ns"]), rel


def test_rehearsal_matches_confirmation_results():
    r = pd.read_csv(OUT / "rehearsal" / "alert_A.csv")
    c = pd.read_csv(OUT / "metrics" / "alert_confirm_A.csv")
    r_irr, c_irr = r[r.group == "irregular schedule"].iloc[0], c[c.group == "irregular schedule"].iloc[0]
    for k in ("fault_detection", "early_warning_ge7d", "false_alerts_per_chiller_month", "alert_precision"):
        assert r_irr[k] == pytest.approx(c_irr[k], abs=1e-12), k


def test_prediction_file_has_probability_percent_for_every_timestamp():
    p = pd.read_csv(OUT / "rehearsal" / "predictions_pilot_A.csv.gz")
    assert {"timestamp", "failure_probability_percent", "score", "alert_open", "new_alert"} <= set(p.columns)
    s = p.dropna(subset=["score"])
    assert (s.failure_probability_percent - 100 * s.score).abs().max() < 1e-9
    assert s.failure_probability_percent.between(0, 100).all()


def test_reproduces_saved_original_numbers():
    for v in "AB":
        r = json.loads((OUT / "metrics" / f"reproducibility_{v}.json").read_text())
        assert r["largest_difference_vs_saved_development_metrics"] == 0.0
        assert r["largest_score_difference_vs_saved_predictions"] < 1e-6


@needs_mtimes
def test_alert_criteria_declared_before_results():
    crit = OUT / "alert_check" / "criteria.json"
    assert crit.exists()
    for v in "AB":
        assert crit.stat().st_mtime <= (OUT / "alert_check" / f"{v}.csv").stat().st_mtime      # criteria file written before the results file


def test_dataset_meets_assignment_section_3():
    s = json.loads((OUT / "dataset_requirements.json").read_text())
    for v in "AB":
        d = s[v]
        assert d["columns_match_all"] and d["fault_episodes_min"] >= 5 and d["days_min"] >= 183
        assert d["chillers_with_fault_share_in_1_to_5_percent"] == d["chillers"]
        assert d["chillers_with_missing_values"] == d["chillers"] and d["chillers_with_gap_over_1h"] == d["chillers"]


def test_tensorflow_failure_is_policy_not_code():
    t = json.loads((OUT / "tensorflow_environment.json").read_text())
    assert "Application Control" in t["tensorflow_import"]["last_error_line"]
    assert t["frozen_candidate_files_importing_tensorflow_or_keras"] == {}


# after the sealed run
SEALED = OUT / "sealed"


def test_sealed_run_happened_once_and_without_failure():
    events = [json.loads(l) for l in (SEALED / "attempts.jsonl").read_text().splitlines() if l.strip()]
    assert sum(e["event"] == "started" and e.get("mode") == "real" for e in events) == 1
    assert not any(e["event"] == "failed" for e in events)
    assert (SEALED / "OWNER_APPROVAL.txt").exists()


def test_sealed_runner_refuses_a_second_real_run():
    import sealed_final_eval as S
    with pytest.raises(SystemExit):
        S.preconditions(S.REAL, True, None)


def test_final_test_predictions_have_documented_columns_and_percentages():
    cols = ["timestamp", "set", "variant", "chiller", "label_14d", "fault", "scored", "score", "failure_probability_percent", "alert_open", "new_alert"]
    for st in ("final_test", "final_test_irregular"):
        for v in "AB":
            df = pd.read_csv(SEALED / f"predictions_{st}_{v}.csv.gz")
            assert list(df.columns) == cols
            sc = df[df.scored == 1]
            assert sc.score.between(0, 1).all() and (sc.failure_probability_percent - 100 * sc.score).abs().max() < 1e-4
            assert not sc.score.isna().any() and set(df.loc[df.score.isna(), "scored"]) <= {0}     # a missing score only where the row is not scored


def test_final_test_metrics_match_the_prediction_files_and_the_report():
    from sklearn.metrics import average_precision_score
    for v in "AB":
        thr = json.loads((ROOT / "phase3" / "models" / f"final_alert_rule_{v}.json").read_text())["threshold"]
        frames = [pd.read_csv(SEALED / f"predictions_{st}_{v}.csv.gz") for st in ("final_test", "final_test_irregular")]
        d = pd.concat(frames)
        d = d[d.scored == 1]
        res = pd.read_csv(SEALED / "report" / f"results_{v}.csv").set_index("group").loc["all"]
        assert average_precision_score(d.label_14d, d.score) == pytest.approx(res.average_precision_pooled, abs=1e-9)
        pred = d.score >= thr
        assert int((pred & (d.label_14d == 1)).sum()) == int(res.TP) and int((pred & (d.label_14d == 0)).sum()) == int(res.FP)


def test_final_report_is_two_pages_or_less():
    report = ROOT / "report" / "final_report.pdf"
    if not report.exists():
        pytest.skip("report/final_report.pdf has not been supplied yet")
    assert len(re.findall(rb"/Type\s*/Page[^s]", report.read_bytes())) <= 2


def test_frozen_files_unchanged_after_the_sealed_run():
    done = subprocess.run([sys.executable, "-B", str(SRC / "frozen_manifest.py"), "verify"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_no_credentials_in_project_text_files():
    sys.path.insert(0, str(ROOT / "phase3" / "src" / "v5"))
    import security_check as SC
    assert SC.scan_secrets() == []
