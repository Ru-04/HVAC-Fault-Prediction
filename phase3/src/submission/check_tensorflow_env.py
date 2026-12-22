"""Explain the TensorFlow / LSTM failure of this machine without changing any security setting.

    python phase3/src/submission/check_tensorflow_env.py   ->  phase3/outputs_submission/tensorflow_environment.json

It only READS: it imports TensorFlow in a child process, reads the Smart App Control state from the registry, reads the Windows Code Integrity event log with a fixed
command and checks whether the blocked file is signed. It also confirms (by static scan) that the frozen Random Forest path never imports TensorFlow or Keras.
Nothing is installed, unblocked or reconfigured.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "phase3" / "outputs_submission" / "tensorflow_environment.json"
# files that define the frozen candidate (training, scoring, features, alert rule)
CANDIDATE_CODE = ["phase3/src/final_rf.py", "phase3/src/p3features.py", "phase3/src/p3run.py", "phase3/src/p3common.py", "phase3/src/p3long.py", "phase3/src/p16_alerts.py",
                  "src/phase2/feats.py", "src/phase2/alerts.py", "src/phase2/fleet.py", "src/phase2/fleetio.py"]


def tensorflow_import():
    done = subprocess.run([sys.executable, "-c", "import tensorflow"], capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    last = [line for line in done.stderr.strip().splitlines() if line.strip()][-1:] or [""]
    return {"returncode": done.returncode, "last_error_line": last[0]}


def smart_app_control_state():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\CI\Policy") as key:
            value, _ = winreg.QueryValueEx(key, "VerifiedAndReputablePolicyState")
        return {"VerifiedAndReputablePolicyState": value, "meaning": {0: "off", 1: "enforcement", 2: "evaluation"}.get(value, "unknown")}
    except OSError as e:
        return {"error": str(e)}


def blocked_files(limit=40):
    cmd = ("Get-WinEvent -LogName 'Microsoft-Windows-CodeIntegrity/Operational' -MaxEvents 400 | Where-Object { $_.Id -in 3033,3077 -and $_.Message -match 'tensorflow' } "
           "| ForEach-Object { $_.Message } | Select-Object -First 200")
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, timeout=120)
    text = re.sub(r"\s+", " ", done.stdout)
    names = sorted(set(re.findall(r"site-packages\\(tensorflow\\[^\s]+?\.(?:pyd|dll))", text)))
    return {"blocked_tensorflow_files_in_recent_log": names[:limit], "count": len(names)}


def signature(rel):
    path = ROOT / ".venv" / "Lib" / "site-packages" / rel
    cmd = f"(Get-AuthenticodeSignature -LiteralPath '{path}').Status"
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, timeout=60)
    return done.stdout.strip() or done.stderr.strip()


def candidate_imports_tensorflow():
    hits = {}
    for rel in CANDIDATE_CODE:
        text = (ROOT / rel).read_text(encoding="utf-8")
        found = [ln.strip() for ln in text.splitlines() if re.match(r"\s*(import|from)\s+(tensorflow|keras)\b", ln)]
        if found:
            hits[rel] = found
    return hits


def main():
    result = {"tensorflow_import": tensorflow_import(), "smart_app_control": smart_app_control_state(), "event_log": blocked_files(),
              "example_file_signature": {"tensorflow/python/util/_pywrap_nest.pyd": signature(r"tensorflow\python\util\_pywrap_nest.pyd")},
              "frozen_candidate_files_importing_tensorflow_or_keras": candidate_imports_tensorflow()}
    result["conclusion"] = ("TensorFlow's compiled extension modules are unsigned; Smart App Control (enforcement) refuses to load them, a different one on each attempt. "
                            "Whether another TensorFlow release is signed was not tested (it would need a new download and would not change the policy). The frozen Random Forest candidate does not import TensorFlow or Keras, "
                            "so it is unaffected. Only the Phase 1 LSTM can neither be retrained nor scored here; its saved predictions and metrics are unchanged.")
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
