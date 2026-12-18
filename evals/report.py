"""Aggregate scenario results into report.json + report.md, and write per-run
traces. All text written is scrubbed of the DeepSeek key and auth tokens."""
from __future__ import annotations

import json
import os
from collections import Counter

from .backend import scrub


def tool_counts(run: dict) -> dict:
    parent, child = Counter(), Counter()
    for s in run.get("sessions", []):
        for t in s.get("turns", []):
            for ev in t.get("events") or []:
                if ev["event"] == "tool_call" and isinstance(ev["data"], dict):
                    parent[ev["data"].get("name")] += 1
    for sid, sess in (run.get("final_sessions") or {}).items():
        if sess.get("is_subagent"):
            for m in sess.get("history") or []:
                for tc in m.get("tool_calls") or []:
                    child[tc.get("function", {}).get("name")] += 1
    return {"parent": dict(parent), "subagents": dict(child)}


def subagent_count(run: dict) -> int:
    return sum(1 for s in (run.get("final_sessions") or {}).values() if s.get("is_subagent"))


def aggregate(result) -> dict:
    """result: harness.ScenarioResult -> JSON-able summary."""
    from .harness import run_passed
    sc = result.scenario
    per_exp: dict[str, dict] = {}
    for ri, outs in enumerate(result.outcomes):
        for o in outs:
            e = per_exp.setdefault(o["id"], {"id": o["id"], "type": o["type"], "scope": o["scope"],
                                             "required": o.get("required", True),
                                             "passed": 0, "failed": 0, "skipped": 0, "runs": []})
            key = {True: "passed", False: "failed", None: "skipped"}[o["passed"]]
            e[key] += 1
            e["runs"].append({"run": ri + 1, "passed": o["passed"], "detail": o["detail"]})
    runs = []
    for ri, (r, outs) in enumerate(zip(result.runs, result.outcomes)):
        turns = [t for s in r.get("sessions", []) for t in s.get("turns", [])]
        runs.append({
            "run": ri + 1, "passed": run_passed(outs), "duration": r.get("duration"),
            "error": r.get("error"),
            "turn_seconds": [round(t.get("duration") or 0, 1) for t in turns],
            "tool_calls": tool_counts(r), "subagent_sessions": subagent_count(r),
            "asks": sum(len(t.get("asks") or []) for t in turns),
            "answers": [(t.get("answer") or "")[:300] for t in turns],
            "failed_expectations": [o["id"] for o in outs if o["passed"] is False and o.get("required", True)],
        })
    return {
        "scenario": sc.key, "description": sc.description, "runs": len(result.runs),
        "passes": result.passes, "required": result.required, "passed": result.passed,
        "pass_rate": round(result.passes / max(1, len(result.runs)), 3),
        "avg_duration": round(sum(r.get("duration") or 0 for r in result.runs) / max(1, len(result.runs)), 1),
        "expectations": list(per_exp.values()), "run_summaries": runs,
    }


def render_md(summary: dict) -> str:
    L = [f"# Behaviour eval report — {summary['started']}", ""]
    meta = summary.get("meta", {})
    for k in ("target", "version", "judge", "cost_note"):
        if meta.get(k) is not None:
            L.append(f"- **{k}**: {meta[k]}")
    L += ["", "| scenario | result | passes | avg run (s) |", "|---|---|---|---|"]
    for s in summary["scenarios"]:
        L.append(f"| {s['scenario']} | {'PASS' if s['passed'] else 'FAIL'} | "
                 f"{s['passes']}/{s['runs']} (need {s['required']}) | {s['avg_duration']} |")
    for s in summary["scenarios"]:
        L += ["", f"## {s['scenario']} — {'PASS' if s['passed'] else 'FAIL'} ({s['passes']}/{s['runs']})", ""]
        if s.get("description"):
            L += [s["description"].strip(), ""]
        L += ["| expectation | req | pass | fail | skip |", "|---|---|---|---|---|"]
        for e in s["expectations"]:
            L.append(f"| `{e['id']}` | {'Y' if e['required'] else 'n'} | {e['passed']} | {e['failed']} | {e['skipped']} |")
        L.append("")
        for r in s["run_summaries"]:
            L.append(f"- run {r['run']}: {'pass' if r['passed'] else 'FAIL'}, {r['duration']}s, "
                     f"turns {r['turn_seconds']}, tools {r['tool_calls']['parent']}"
                     + (f", subagent tools {r['tool_calls']['subagents']}" if r['tool_calls']['subagents'] else "")
                     + (f", subagents {r['subagent_sessions']}" if r['subagent_sessions'] else "")
                     + (f", error: {r['error']}" if r['error'] else ""))
            if r["failed_expectations"]:
                L.append(f"  - failed: {', '.join('`%s`' % x for x in r['failed_expectations'])}")
        fails = [(e["id"], x) for e in s["expectations"] for x in e["runs"] if x["passed"] is False]
        if fails:
            L += ["", "<details><summary>failure details</summary>", ""]
            for eid, x in fails:
                L.append(f"- run {x['run']} `{eid}`: {x['detail']}")
            L += ["", "</details>"]
    return "\n".join(L) + "\n"


def write(out_dir: str, summary: dict, results: list, secrets: list) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for res in results:
        sdir = os.path.join(out_dir, res.scenario.key.replace("/", "__"))
        os.makedirs(sdir, exist_ok=True)
        for i, (run, outs) in enumerate(zip(res.runs, res.outcomes)):
            text = json.dumps({"outcomes": outs, "evidence": run}, indent=1, ensure_ascii=False, default=str)
            with open(os.path.join(sdir, f"run{i + 1}.trace.json"), "w", encoding="utf-8") as f:
                f.write(scrub(text, secrets))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        f.write(scrub(json.dumps(summary, indent=2, ensure_ascii=False, default=str), secrets))
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(scrub(render_md(summary), secrets))
