"""Phase 3 experiment registry (append-only JSON lines) and progress tracker. The latest record of an experiment is its status;
earlier records stay, so negative results and changes of plan remain visible."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "phase3" / "registry"
DOCS = ROOT / "phase3" / "docs"

PLAN = [
    ("P01", "Baseline verification", "Critical"), ("P02", "Precision-recall capability analysis", "Critical"),
    ("P03", "Fault detectability analysis", "Critical"), ("P04", "Matched false-alert comparison", "Critical"),
    ("P05", "Reduced-feature verification", "High"), ("P06", "Equipment-specific normalization", "High"),
    ("P07", "Enhanced degradation features", "High"), ("P08", "Event-weighted training", "High"),
    ("P09", "Event-grouped validation", "High"), ("P10", "LSTM engineered features", "High"),
    ("P11", "Extended LSTM sequence", "High"), ("P12", "Fault-specific classifiers", "High"),
    ("P13", "Two-stage prediction", "Recommended"), ("P14", "Multi-horizon prediction", "Recommended"),
    ("P15", "Survival / hazard modelling", "Recommended"), ("P16", "Robust alert thresholds", "Critical"),
    ("P17", "Probability calibration", "High"), ("P18", "Condition-driven simulator pilot", "Conditional"),
    ("P19", "Expanded sensor benchmark", "Conditional"), ("P20", "Additional architectures", "Optional"),
    ("P21", "Combined best-supported approach", "High"),
]


def _append(name, record):
    REG.mkdir(parents=True, exist_ok=True)
    with open(REG / name, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}, ensure_ascii=False) + "\n")


def read(name):
    p = REG / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def log(exp_id, status, **fields):
    _append("experiments.jsonl", {"id": exp_id, "status": status, **fields}); render()


def decision(did, decision_text, why):
    _append("decisions.jsonl", {"id": did, "decision": decision_text, "why": why}); render()


def ai(activity, detail):
    _append("ai_activity.jsonl", {"activity": activity, "detail": detail})


def render():
    latest = {}
    for r in read("experiments.jsonl"):
        latest.setdefault(r["id"], {}).update(r)
    out = ["# Phase 3 progress tracker", "",
           "Generated from `phase3/registry/*.jsonl` by `phase3/src/p3reg.py`. All data are synthetic. Sealed test sets: not opened.", "",
           "| ID | Experiment | Priority | Status | Result |", "|---|---|---|---|---|"]
    for eid, title, pri in PLAN:
        r = latest.get(eid, {})
        out.append(f"| {eid} | {title} | {pri} | {r.get('status', 'not started')} | {r.get('result', '').replace('|', '/')} |")
    out += ["", "## Details", ""]
    for eid, title, _ in PLAN:
        r = latest.get(eid)
        if not r:
            continue
        out += [f"### {eid} {title}", ""]
        for k in ("hypothesis", "method", "result", "conclusion", "evidence"):
            if r.get(k):
                out += [f"- **{k.title()}:** {r[k]}"]
        out.append("")
    ds = read("decisions.jsonl")
    if ds:
        out += ["## Decisions", ""] + [f"- **{d['id']}** {d['decision']} — {d['why']}" for d in ds] + [""]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "progress.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    render()
