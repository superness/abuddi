"""CLI: python -m evals.run [--area A] [--scenario S] [--runs N] [--exe PATH]
                           [--parallel N] [--keep-artifacts] [--judge] [--measure-cost]

Writes evals/reports/<timestamp>/report.{json,md} plus one trace per run.
Exit code 1 if any scenario is below its pass threshold (2 on usage errors).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import httpx

from . import report
from .backend import REPO_DIR, read_deepseek_key
from .harness import run_scenario
from .scenario import discover

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def deepseek_balance(api_key: str) -> float | None:
    """Total account balance (account currency). Used only to estimate spend;
    other clients sharing the key during the run make this approximate."""
    try:
        r = httpx.get(os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/user/balance",
                      headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
        r.raise_for_status()
        infos = r.json().get("balance_infos") or []
        return sum(float(i.get("total_balance", 0)) for i in infos) if infos else None
    except Exception:
        return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area")
    p.add_argument("--scenario", help="name, area/name, substring, or a YAML path")
    p.add_argument("--runs", type=int, help="override each scenario's runs")
    p.add_argument("--exe", help="frozen backend exe instead of source (python -m uvicorn server:app)")
    p.add_argument("--python", help="interpreter for the source backend (default: this one)")
    p.add_argument("--parallel", type=int, default=1, help="runs of one scenario in parallel (own backend each)")
    p.add_argument("--keep-artifacts", action="store_true", help="copy each run's data dir + workspace into the report")
    p.add_argument("--judge", action="store_true", help="enable LLM-judged expectations")
    p.add_argument("--measure-cost", action="store_true", help="DeepSeek balance before/after (approximate)")
    p.add_argument("--out", help="report directory (default evals/reports/<timestamp>)")
    p.add_argument("--list", action="store_true", help="list matching scenarios and exit")
    a = p.parse_args(argv)

    scenarios = discover(a.area, a.scenario)
    if not scenarios:
        print("no scenarios matched", file=sys.stderr)
        return 2
    if a.list:
        for sc in scenarios:
            print(f"{sc.key:40s} runs={sc.runs} threshold={sc.pass_threshold}  {sc.description.strip()[:60]}")
        return 0
    key = read_deepseek_key()
    if not key:
        print("DEEPSEEK_API_KEY not found in env or .env", file=sys.stderr)
        return 2
    judge = None
    if a.judge:
        from .judge import Judge
        judge = Judge(key)

    started = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = a.out or os.path.join(REPORTS_DIR, started)
    bal0 = deepseek_balance(key) if a.measure_cost else None
    t0 = time.monotonic()
    results, summaries = [], []
    for sc in scenarios:
        print(f"== {sc.key} ({a.runs or sc.runs} run(s))")
        res = run_scenario(sc, runs=a.runs, exe=a.exe, python=a.python, judge=judge,
                           parallel=max(1, a.parallel),
                           artifacts_root=os.path.join(out_dir, sc.key.replace("/", "__")),
                           keep_artifacts=a.keep_artifacts)
        s = report.aggregate(res)
        print(f"   -> {'PASS' if s['passed'] else 'FAIL'} {s['passes']}/{s['runs']} (need {s['required']})")
        for e in s["expectations"]:
            if e["failed"]:
                print(f"      x {e['id']}: failed {e['failed']}/{len(e['runs'])}"
                      + ("" if e["required"] else " (informational)"))
        results.append(res)
        summaries.append(s)
    bal1 = deepseek_balance(key) if a.measure_cost else None
    cost_note = None
    if bal0 is not None and bal1 is not None:
        cost_note = (f"DeepSeek balance delta {bal0 - bal1:.2f} (account currency, 0.01 resolution) "
                     "over the whole invocation; approximate if other clients share the key")
    summary = {
        "started": started, "wall_seconds": round(time.monotonic() - t0, 1),
        "meta": {"target": a.exe or f"source ({REPO_DIR})",
                 "version": (results[0].runs[0].get("health") or {}).get("version") if results and results[0].runs else None,
                 "judge": bool(judge), "cost_note": cost_note, "balance_before": bal0, "balance_after": bal1},
        "passed": all(s["passed"] for s in summaries), "scenarios": summaries,
    }
    report.write(out_dir, summary, results, [key])
    print(f"report: {os.path.join(out_dir, 'report.md')}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
