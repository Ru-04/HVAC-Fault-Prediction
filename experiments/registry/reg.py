"""Append-only experiment registry (JSON lines) + decision log + AI activity log. Resume = check status here."""
import json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "experiments" / "registry"

def _append(name, rec):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(REG / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")

def log(exp_id, milestone, status, objective="", hypothesis="", dataset="", seed="", config="", observation="",
        conclusion="", limitations="", metrics=None, evidence="", runtime_s=None, methodology="", changes="", fault_events=""):
    _append("registry.jsonl", dict(id=exp_id, milestone=milestone, status=status, objective=objective, hypothesis=hypothesis,
            dataset=dataset, seed=seed, fault_events=fault_events, config=config, methodology=methodology, changes=changes,
            metrics=metrics, observation=observation, conclusion=conclusion, limitations=limitations,
            runtime_s=runtime_s, evidence=evidence))

def decision(did, milestone, decision, justification, flag_for_review=True):
    _append("decisions.jsonl", dict(id=did, milestone=milestone, decision=decision, justification=justification, review=flag_for_review))

def ai(activity, detail=""):
    _append("ai_activity.jsonl", dict(activity=activity, detail=detail))

def done(exp_id):
    p = REG / "registry.jsonl"
    if not p.exists(): return False
    return any(json.loads(l)["id"] == exp_id and json.loads(l)["status"] == "completed" for l in p.read_text().splitlines() if l)
