"""Run the remaining experiments with at most three Phase 3 jobs at a time (jobs started elsewhere count too).
   python phase3/src/runqueue.py
A job starts when its needs are met (other jobs' .done markers, or files), memory allows, and, for the LSTM, no other LSTM job
is running. Finished jobs are skipped on restart. A failure is recorded and only the jobs that need it are held back."""
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
STATE = ROOT / "phase3" / "outputs" / "queue"
LOGS = ROOT / "phase3" / "outputs" / "logs"
OUT = "phase3/outputs/"
MAX_JOBS, MIN_FREE_GB = 3, 2.0


def J(name, *steps, needs=(), lstm=False):
    return {"name": name, "steps": [s.split() for s in steps], "needs": list(needs), "lstm": lstm}


def both(script, extra="", decide=True):
    steps = [f"{script} A {extra}".strip(), f"{script} B {extra}".strip()]
    return steps + ([f"{script} decide"] if decide else [])


JOBS = [
    J("p06b", *both("p06b_norm.py")),
    J("p03_tables", "p03_detect.py A", "p03_detect.py B", "p03_summary.py"),
    J("p07b_detect", "p07b_physics.py detect A", "p07b_physics.py detect B"),
    J("lstm_1", "p10_lstm.py A L01 L03", lstm=True),
    J("noise", "noise.py A", "noise.py B"),
    J("p06fix", "p06_rerun_xgb.py", needs=[OUT + "p06/decisions.csv"]),
    J("p08_p12", *both("p08_p12.py")),
    J("lstm_2", "p10_lstm.py A C48 D72 E7d", lstm=True, needs=["lstm_1"]),
    J("p07b", *both("p07b_physics.py")),
    J("p13", *both("p13_two_stage.py")),
    J("lstm_3", "p10_lstm.py A MR L02 L04", lstm=True, needs=["lstm_2"]),
    J("p14", *both("p14_horizons.py")),
    J("audit", "audit_ceiling.py A", "audit_ceiling.py B", needs=["p03_tables", "p07b_detect"]),
    J("lstm_4", "p10_lstm.py A U32 TWO DROP SLOW CLIP FOCAL EVENT B128", lstm=True, needs=["lstm_3"]),
    J("hpo_xgb", "hpo.py A xgb", "hpo.py B xgb"),
    J("hpo_rf", "hpo.py A rf", "hpo.py B rf"),
    J("p05_lstm", "p05_reduced.py lstm A", lstm=True, needs=["lstm_3"]),
]


def external_jobs(mine):
    """Phase 3 python jobs not started by this runner (the venv launcher stubs are not counted)."""
    q = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object {$_.CommandLine -like '*phase3*' -and "
         "$_.ExecutablePath -notlike '*.venv*' -and $_.CommandLine -notlike '*runqueue*'} | ForEach-Object {\"$($_.ProcessId) $($_.ParentProcessId)\"}; "
         "\"FREE $((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory)\"")
    lines = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True, timeout=120).stdout.split("\n")
    free = 99.0; n = 0
    own = {p.pid for p in mine}
    for line in lines:
        a = line.split()
        if len(a) == 2 and a[0] == "FREE":
            free = int(a[1]) / 1048576
        elif len(a) == 2 and int(a[1]) not in own and int(a[0]) not in own:
            n += 1
    return n, free


def met(need, done):
    return need in done if "/" not in need else (ROOT / need).exists()


def main():
    STATE.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in STATE.glob("*.done")}
    pending = [j for j in JOBS if j["name"] not in done]
    running = {}                                   # name -> [job, step index, process]
    failed = set()

    def start(job, i):
        log = open(LOGS / f"q_{job['name']}.log", "a", encoding="utf-8")
        step = job["steps"][i]
        print(time.strftime("%H:%M:%S"), "start", job["name"], " ".join(step), flush=True)
        log.write(f"\n=== {time.strftime('%H:%M:%S')} {' '.join(step)}\n"); log.flush()
        return subprocess.Popen([PY, str(ROOT / "phase3" / "src" / step[0]), *step[1:]], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

    while pending or running:
        for name, (job, i, proc) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            if code != 0:
                failed.add(name); (STATE / f"{name}.failed").write_text(f"step {i} exit {code}")
                print(time.strftime("%H:%M:%S"), "FAILED", name, "step", i, "exit", code, flush=True); del running[name]
            elif i + 1 < len(job["steps"]):
                running[name] = [job, i + 1, start(job, i + 1)]
            else:
                (STATE / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S")); done.add(name)
                print(time.strftime("%H:%M:%S"), "done", name, flush=True); del running[name]
        outside, free = external_jobs([r[2] for r in running.values()])
        for job in list(pending):
            if len(running) + outside >= MAX_JOBS or free < MIN_FREE_GB:
                break
            if not all(met(n, done) for n in job["needs"]) or (job["lstm"] and any(r[0]["lstm"] for r in running.values())):
                continue
            pending.remove(job); running[job["name"]] = [job, 0, start(job, 0)]
            free -= 1.2
        if not running and not outside and pending and all(any(n in failed for n in j["needs"]) or not all(met(n, done) for n in j["needs"]) for j in pending):
            print("held back:", [j["name"] for j in pending], flush=True)
            break
        time.sleep(20)
    print("queue finished; failed:", sorted(failed), flush=True)


if __name__ == "__main__":
    main()
