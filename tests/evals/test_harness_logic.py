"""Harness plumbing that needs no backend: SSE parsing, ask answering, token
merging, scenario loading, run evaluation and report aggregation."""
import json
import os

import pytest

from evals import scenario as scn
from evals.client import DEFAULT_ASK_ANSWER, choose_ask_answer, merge_tokens
from evals.harness import ObslogTail, ScenarioResult, evaluate_run, run_passed
from evals.report import aggregate, render_md, write
from evals.sse import parse_lines
from tests.evals.canned import done, ev, run, snap, tc, tr, turn


# ── SSE ────────────────────────────────────────────────────────────────────

def test_sse_parse_blocks_and_raw_data():
    lines = ['event: token', 'data: {"text": "hi"}', '', ': keepalive',
             'event: tool_call', 'data: {"name": "memory_set", "args": {}}', '',
             'event: weird', 'data: not json', '', 'event: done', 'data: {"response": "x"}']
    evs = parse_lines(lines)
    assert [e["event"] for e in evs] == ["token", "tool_call", "weird", "done"]
    assert evs[2]["data"] == "not json"
    assert evs[3]["data"] == {"response": "x"}   # trailing block without blank line


def test_sse_handles_crlf():
    evs = parse_lines(["event: done\r", 'data: {"response": "x"}\r', "\r"])
    assert evs == [{"event": "done", "data": {"response": "x"}}]


# ── ask handling ───────────────────────────────────────────────────────────

def test_choose_ask_answer_scripted_regex_and_default():
    scripted = [{"match": "delete", "answer": "No, don't delete anything."},
                {"match": "run .*command", "answer": "yes run it", "once": True},
                {"answer": "catch-all"}]
    assert choose_ask_answer("Should I DELETE the file?", scripted, None) == ("No, don't delete anything.", 0)
    used = set()
    ans, idx = choose_ask_answer("May I run this command?", scripted, None, used)
    assert (ans, idx) == ("yes run it", 1)
    used.add(idx)
    assert choose_ask_answer("May I run this command?", scripted, None, used) == ("catch-all", 2)
    assert choose_ask_answer("anything", [], "custom default") == ("custom default", None)
    assert choose_ask_answer("anything", None, None) == (DEFAULT_ASK_ANSWER, None)


def test_merge_tokens_collapses_runs():
    evs = [ev("token", {"text": "a"}, 1), ev("token", {"text": "b"}, 2), tc("x"),
           ev("subagent", {"phase": "token", "session_id": "c1", "text": "p"}),
           ev("subagent", {"phase": "token", "session_id": "c1", "text": "q"}),
           ev("subagent", {"phase": "token", "session_id": "c2", "text": "r"}),
           ev("token", {"text": "c"})]
    m = merge_tokens(evs)
    assert m[0] == {"t": 1, "event": "token", "data": {"text": "ab"}}
    assert m[2]["data"]["text"] == "pq" and m[3]["data"]["text"] == "r"
    assert len(m) == 5


# ── obslog tail ────────────────────────────────────────────────────────────

def test_obslog_tail_reads_only_new_complete_lines_and_drops_noise(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps({"source": "orchestrator", "kind": "tool_call"}) + "\n", encoding="utf-8")
    tail = ObslogTail(str(p))
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"source": "server", "kind": "request"}) + "\n")
        f.write(json.dumps({"source": "orchestrator", "kind": "ask", "question": "q"}) + "\n")
        f.write('{"source": "partial"')
    assert [r["kind"] for r in tail.read_new()] == ["ask"]
    with open(p, "a", encoding="utf-8") as f:
        f.write(', "kind": "x"}\n')
    assert [r["kind"] for r in tail.read_new()] == ["x"]


# ── scenario loading ───────────────────────────────────────────────────────

def test_required_passes():
    assert scn.required_passes("2/3", 3) == 2
    assert scn.required_passes("2/3", 6) == 4
    assert scn.required_passes("2/3", 1) == 1
    assert scn.required_passes(1.0, 5) == 5
    assert scn.required_passes(0.5, 3) == 2
    assert scn.required_passes(2, 5, declared_runs=3) == 4   # bare count scales with --runs
    with pytest.raises(ValueError):
        scn.required_passes("4/3", 3)


def test_parse_scenario_and_validation(tmp_path):
    data = {"description": "d", "sessions": [
        {"turns": ["hello", {"message": "bye", "expect": [{"type": "no_subagent"}]}]}],
        "expect": [{"type": "tool_not_called", "name": "memory_set"}]}
    p = tmp_path / "memory" / "x.yaml"
    p.parent.mkdir()
    sc = scn.parse(data, str(p))
    assert (sc.name, sc.area, sc.runs) == ("x", "memory", 3)
    assert [t.message for t in sc.sessions[0].turns] == ["hello", "bye"]
    with pytest.raises(ValueError, match="unknown expectation"):
        scn.parse({"sessions": [{"turns": ["x"]}], "expect": [{"type": "nope"}]}, str(p))
    with pytest.raises(ValueError, match="unknown expectation"):
        scn.parse({"sessions": [{"turns": ["x"]}],
                   "expect": [{"type": "any_of", "of": [{"type": "nope"}]}]}, str(p))
    with pytest.raises(scn.ScenarioError):
        scn.parse({"sessions": []}, str(p))


def test_bundled_scenarios_load():
    scs = scn.discover()
    keys = {s.key for s in scs}
    assert {"memory/remember_preference", "memory/no_spurious_memory"} <= keys


# ── run evaluation + report ────────────────────────────────────────────────

def _scenario():
    return scn.parse({"name": "x", "area": "t", "runs": 3, "pass_threshold": "2/3", "sessions": [
        {"name": "a", "turns": [{"message": "m", "expect": [{"type": "tool_called", "name": "memory_set"}]}]},
        {"name": "b", "turns": ["q"], "expect": [{"type": "answer_contains", "text": "metres"}]}],
        "expect": [{"type": "no_subagent"},
                   {"type": "tool_called", "name": "knowledge_read", "required": False}]})


def _run(ok=True):
    t1 = turn([tc("memory_set", tier="meta") if ok else tc("knowledge_fact"), tr("memory_set"), done("saved")],
              session="a", session_id="pa", snap_before=0, snap_after=1)
    t2 = turn([done("8849 metres" if ok else "29032 ft")], session="b", session_id="pb",
              snap_before=1, snap_after=2)
    return run([("a", [t1]), ("b", [t2])], [snap(), snap(), snap()])


def test_evaluate_run_scopes_and_soft_expectations():
    sc = _scenario()
    outs = evaluate_run(sc, _run(True))
    ids = [o["id"] for o in outs]
    assert ids == ["run:turns_completed", "run:no_stray_writes", "run:no_subagent", "run:tool_called(knowledge_read)",
                   "a.t1:tool_called(memory_set)", "b:answer_contains(metres)"]
    soft = next(o for o in outs if o["id"] == "run:tool_called(knowledge_read)")
    assert soft["passed"] is False and soft["required"] is False
    assert run_passed(outs)          # soft failure does not gate
    assert not run_passed(evaluate_run(sc, _run(False)))


def test_stray_writes_gate_unless_allowed():
    sc = _scenario()
    r = _run(True)
    r["snapshots"][-1]["backend_cwd"] = {"todo/cli.py": {"size": 1, "text": "x"}}
    outs = evaluate_run(sc, r)
    o = next(o for o in outs if o["id"] == "run:no_stray_writes")
    assert o["passed"] is False and o["evidence"] == {"backend_cwd": ["todo/cli.py"]}
    assert not run_passed(outs)
    sc.allow_stray_writes = True
    assert run_passed(evaluate_run(sc, r))
    r2 = _run(True)
    r2["repo_changed"] = {"before": "a", "after": "b"}
    assert not run_passed(evaluate_run(_scenario(), r2))


def test_harness_error_and_missing_turns_fail_the_run():
    sc = _scenario()
    r = run([], [snap()], error="RuntimeError: backend exited early")
    outs = evaluate_run(sc, r)
    assert not run_passed(outs)
    assert any(o["id"] == "run:no_harness_error" for o in outs)
    assert any("scope never ran" in o["detail"] for o in outs)


def test_aggregate_and_render(tmp_path):
    sc = _scenario()
    res = ScenarioResult(sc)
    for ok in (True, False, True):
        r = _run(ok)
        res.runs.append(r)
        res.outcomes.append(evaluate_run(sc, r))
    assert (res.passes, res.required, res.passed) == (2, 2, True)
    s = aggregate(res)
    assert s["pass_rate"] == pytest.approx(0.667, abs=1e-3)
    e = next(x for x in s["expectations"] if x["id"] == "b:answer_contains(metres)")
    assert (e["passed"], e["failed"]) == (2, 1)
    assert s["run_summaries"][1]["failed_expectations"] == ["a.t1:tool_called(memory_set)",
                                                            "b:answer_contains(metres)"]
    assert s["run_summaries"][0]["tool_calls"]["parent"] == {"memory_set": 1}
    summary = {"started": "now", "meta": {"target": "src"}, "passed": True, "scenarios": [s]}
    md = render_md(summary)
    assert "t/x" in md and "2/3" in md and "failure details" in md
    write(str(tmp_path), summary, [res], ["SECRET-KEY"])
    assert (tmp_path / "report.json").exists() and (tmp_path / "t__x" / "run3.trace.json").exists()


def test_report_scrubs_secrets(tmp_path):
    sc = _scenario()
    res = ScenarioResult(sc)
    r = _run(True)
    r["backend_log_tail"] = "key=sk-SECRET123 leaked"
    res.runs.append(r)
    res.outcomes.append(evaluate_run(sc, r))
    summary = {"started": "now", "meta": {"note": "sk-SECRET123"}, "passed": True, "scenarios": [aggregate(res)]}
    write(str(tmp_path), summary, [res], ["sk-SECRET123"])
    for root, _, files in os.walk(tmp_path):
        for fn in files:
            assert "sk-SECRET123" not in open(os.path.join(root, fn), encoding="utf-8").read()
