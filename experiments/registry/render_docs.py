"""Render the append-only JSONL logs into docs/improvement/*.md (experiment_registry.md, decision_log.md, ai_activity_log.md)."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent; D = R.parents[1] / "docs" / "improvement"
def rows(name):
    p = R / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l] if p.exists() else []
def fmt(v):
    if v is None or v == "": return "-"
    if isinstance(v, (dict, list)): return "`" + json.dumps(v, default=str)[:600] + "`"
    return str(v).replace("\n", " ").replace("|", "/")
reg = rows("registry.jsonl")
latest = {}
for r in reg: latest[r["id"]] = r                    # later entries supersede earlier ones with the same id (history kept in the jsonl)
md = ["# Experiment registry", "", "Rendered from `experiments/registry/registry.jsonl` (append-only; later entries with the same id supersede earlier ones). "
      "Status values: completed, failed, blocked, skipped, pending.", "", "| ID | Milestone | Status |", "|---|---|---|"]
md += [f"| {r['id']} | {r['milestone']} | {r['status']} |" for r in latest.values()] + [""]
for r in latest.values():
    md += [f"## {r['id']} ({r['milestone']}, {r['status']})", ""]
    for k in ["objective", "hypothesis", "dataset", "seed", "fault_events", "config", "methodology", "changes", "metrics", "observation", "conclusion", "limitations", "runtime_s", "evidence"]:
        if r.get(k) not in (None, ""): md.append(f"* **{k}**: {fmt(r[k])}")
    md.append("")
(D / "experiment_registry.md").write_text("\n".join(md), encoding="utf-8")
dec = rows("decisions.jsonl")
md = ["# Decision log (autonomous decisions under the Phase-2 authorisation)", "", "Each entry is flagged for the owner's review in the handover.", "", "| ID | Milestone | Decision | Justification |", "|---|---|---|---|"]
md += [f"| {d['id']} | {d['milestone']} | {fmt(d['decision'])} | {fmt(d['justification'])} |" for d in dec]
md += ["", "## Human-owned open items (NOT decided by the AI)", "",
       "* **The personal justification for choosing the original 14-day prediction horizon** is pending. It originates in the owner's opening brief; no rationale was recorded. The AI has not written or attributed one.",
       "* Personal AI-usage disclosure wording, including any ChatGPT assistance, is the owner's to state (see `ai_activity_log.md` for the Claude Code activity record).",
       "* Submission blockers B1-B6 (`docs/submission_prep.md`) are a separate workstream and are **not** resolved by Phase 2."]
(D / "decision_log.md").write_text("\n".join(md), encoding="utf-8")
ai = rows("ai_activity.jsonl")
md = ["# AI activity record (Claude Code, model claude-sonnet-5-5), Phase 2", "", "Factual log of what the AI did. It does not describe the owner's personal involvement; the owner must add that in their own words.", "",
      "| Time | Activity | Detail |", "|---|---|---|"] + [f"| {a['time']} | {fmt(a['activity'])} | {fmt(a.get('detail'))} |" for a in ai]
md += ["", "## Authorisation and instructions given by the owner (as recorded in the session)", "",
       "* 2026-12-21: instruction to run a planning-only phase; plan delivered by the AI (root causes, matrix, estimates).",
       "* 2026-12-21: authorisation to execute X0-X8 autonomously (no commits/pushes/submission; decisions listed in the instruction table).",
       "* 2026-12-21: after a consolidated list of open decisions, the owner approved M1-M8 and O1-O6 (final test as a confirmation experiment only, extra irregular-schedule set, both benchmarks reported, hybrid as diagnostic only, false-alert fix, training deviations kept and documented, missing experiments, seeds, local backup, review of independent decisions, no LightGBM), with one approval checkpoint before either sealed set is opened.",
       "* The AI wrote all Phase-2 code, data, analyses and documents autonomously within that authorisation; every file is AI-authored unless the owner edits it."]
(D / "ai_activity_log.md").write_text("\n".join(md), encoding="utf-8")
print("rendered", len(latest), "experiments,", len(dec), "decisions,", len(ai), "activities")
