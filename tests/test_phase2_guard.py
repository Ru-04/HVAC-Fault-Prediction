"""Sealed-set access control. No test here opens sealed data: every check is that access is REFUSED before any file is read."""
import json, os, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "experiments/evaluation", "experiments/training"):
    sys.path.insert(0, str(ROOT / p))
from phase2 import sealed, fleet, fleetio as fio  # noqa: E402
import final_test as FT, score_set, generate_fleet as gf  # noqa: E402

SETS = ["final_test", "final_test_irregular", "FINAL_TEST", " final_test "]
FOLDER = ROOT / "data/fleet_v3/final_test/variant_A/FIN01"


@pytest.fixture(autouse=True)
def closed():
    sealed.revoke()
    yield
    sealed.revoke()


@pytest.mark.parametrize("name", SETS)
def test_every_set_loader_refuses(name):
    for call in (lambda: fio.chiller_dirs(name, "A"), lambda: fleet.load_set(name, "A"), lambda: fleet.get_fold(name, "A", "P0", 0),
                 lambda: score_set.run(name, "A", boot=0)):
        with pytest.raises(sealed.SealedAccessError):
            call()


def test_every_folder_loader_refuses_including_indirect_paths():
    sneaky = ROOT / "data/fleet_v3/development/../final_test/variant_A/FIN01"
    relative = Path("data/fleet_v3/Final_Test_Irregular/variant_A/FIR01")
    for folder in (FOLDER, sneaky, relative):
        for call in (lambda: fio.load_raw(folder), lambda: fio.info(folder), lambda: fio.meta(folder, "fault_events.csv")):
            with pytest.raises(sealed.SealedAccessError):
                call()
    assert not sealed.is_sealed_path(ROOT / "data/fleet_v3/development/variant_A/DEV01")


def test_authorize_needs_freeze_unchanged_files_and_own_lock(tmp_path):
    lock, freeze, watched = tmp_path / "lock.json", tmp_path / "freeze.json", ROOT / "docs/improvement/plan.md"
    good = {"sha256": {"docs/improvement/plan.md": __import__("hashlib").sha256(watched.read_bytes()).hexdigest()}}
    mine = {"status": "scoring", "pid": os.getpid()}
    cases = [(None, mine), ({"sha256": {"docs/improvement/plan.md": "0" * 64}}, mine), (good, None), (good, {**mine, "pid": os.getpid() + 1}),
             (good, {**mine, "status": "metrics"}), (good, {**mine, "status": "finished"})]
    for frozen, lk in cases:
        for path, content in ((freeze, frozen), (lock, lk)):
            path.unlink(missing_ok=True)
            if content is not None:
                path.write_text(json.dumps(content))
        with pytest.raises(sealed.SealedAccessError):
            sealed.authorize(lock, freeze)
        with pytest.raises(sealed.SealedAccessError):
            sealed.check_set("final_test")
    freeze.write_text(json.dumps(good)); lock.write_text(json.dumps(mine))
    sealed.authorize(lock, freeze)
    sealed.check_set("final_test")                  # open only now, and nothing is read by this test
    sealed.revoke()
    with pytest.raises(sealed.SealedAccessError):
        sealed.check_set("final_test")


def test_only_the_final_script_calls_authorize():
    callers = [p.relative_to(ROOT).as_posix() for base in ("src", "experiments") for p in (ROOT / base).rglob("*.py")
               if "sealed.authorize(" in p.read_text(encoding="utf-8", errors="ignore")]
    assert callers == ["experiments/evaluation/final_test.py"]
    writers = [p.relative_to(ROOT).as_posix() for base in ("src", "experiments") for p in (ROOT / base).rglob("*.py")
               if "_authorized = True" in p.read_text(encoding="utf-8", errors="ignore")]
    assert writers == ["src/phase2/sealed.py"]


def test_no_derived_copy_of_sealed_data_exists_before_the_run():
    if (ROOT / "outputs/exp/final/lock.json").exists():
        pytest.skip("the final evaluation has run")
    for base in ("outputs/exp/cache", "outputs/exp/oof", "outputs/exp/metrics", "outputs/exp/final", "outputs/exp/figures"):
        assert not [p for p in (ROOT / base).rglob("*final_test*")], base


@pytest.mark.parametrize("name", ["final_test", "final_test_irregular"])
def test_generator_refuses_to_regenerate_a_sealed_set(name, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("generation started on a sealed set")
    monkeypatch.setattr(gf, "ProcessPoolExecutor", forbidden)
    monkeypatch.setattr(sys, "argv", ["g", "--set", name, "--n", "8", "--schedule", "irregular"])
    with pytest.raises(SystemExit) as e:
        gf.main()
    assert "refusing" in str(e.value)


def test_retry_rules():
    failed = [{"event": "started"}, {"event": "failed", "metrics_exposed": False}]
    assert FT.may_start(None, [], None) is None
    assert FT.may_start({"status": "failed", "metrics_exposed": False}, failed, None)          # needs --retry
    assert FT.may_start({"status": "failed", "metrics_exposed": False}, failed, "why") is None
    assert FT.may_start({"status": "failed", "metrics_exposed": True}, failed, "why")
    assert FT.may_start(None, failed + [{"event": "finished", "metrics_exposed": True}], "why")     # deleting the lock does not reopen it
    assert FT.may_start({"status": "finished"}, [], "why")
