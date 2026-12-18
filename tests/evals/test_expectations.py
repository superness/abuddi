"""Expectation matchers against canned traces (offline)."""
import pytest

from evals.expectations import EvalContext, evaluate, match_args, match_value, _MISSING
from tests.evals.canned import done, ev, run, snap, tc, tr, turn


def ctx_for(events, before=None, after=None, judge=None):
    t = turn(events)
    r = run([("s1", [t])], [before or snap(), after or snap()])
    return EvalContext(r, [t], "s1.t1", judge=judge)


# ── value matchers ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("matcher,actual,ok", [
    ("meta", "meta", True),
    ("meta", "Meta", False),
    ({"equals": 3}, 3, True),
    ({"contains": "METRIC"}, "use metric units", True),
    ({"contains": "metric"}, ["a", "metric b"], True),   # JSON text of non-strings
    ({"not_contains": "feet"}, "8849 m", True),
    ({"regex": r"\bmet(re|er)s?\b"}, "8,849 Metres", True),
    ({"regex": r"^x"}, "yx", False),
    ({"in": ["meta", "agent"]}, "agent", True),
    ({"any": [{"contains": "m"}, {"equals": 1}]}, 1, True),
    ({"contains": "a", "not_contains": "b"}, "ab", False),
    ({"exists": False}, _MISSING, True),
    ({"exists": True}, _MISSING, False),
    ({"contains": "x"}, _MISSING, False),
    (["a", "b"], "b", True),
])
def test_match_value(matcher, actual, ok):
    assert match_value(matcher, actual) is ok


def test_match_args_dotted_and_any():
    args = {"tier": "meta", "opts": {"deep": "Yes"}, "value": "metric"}
    assert match_args({"tier": "meta", "opts.deep": {"contains": "yes"}}, args)
    assert match_args({"_any": {"contains": "metric"}}, args)
    assert not match_args({"opts.missing": "x"}, args)
    assert match_args({"opts.missing": {"exists": False}}, args)
    assert match_args(None, args)


def test_unknown_matcher_op_reports_error_not_crash():
    c = ctx_for([tc("memory_set", tier="meta"), done("ok")])
    o = evaluate({"type": "tool_called", "name": "memory_set", "args": {"tier": {"bogus": 1}}}, c)
    assert o.passed is False and "expectation error" in o.detail


# ── tool expectations ──────────────────────────────────────────────────────

EVENTS = [
    tc("knowledge_read"), tr("knowledge_read", "facts..."),
    tc("memory_set", tier="meta", namespace="deepconsole", key="units", value="metric"),
    tr("memory_set", "Stored"),
    tc("memory_set", tier="session", namespace="session_x", key="task_state", value="done"),
    tr("memory_set", "Stored"),
    done("Everest is 8,849 metres."),
]


def test_tool_called_with_args_and_evidence():
    o = evaluate({"type": "tool_called", "name": "memory_set",
                  "args": {"tier": "meta", "value": {"contains": "METRIC"}}}, ctx_for(EVENTS))
    assert o.passed
    assert o.evidence[0]["args"]["key"] == "units"
    assert o.evidence[0]["result"] == "Stored"


def test_tool_called_count_bounds():
    c = ctx_for(EVENTS)
    assert evaluate({"type": "tool_called", "name": "memory_set", "min": 2, "max": 2}, c).passed
    o = evaluate({"type": "tool_called", "name": "memory_set", "max": 1}, c)
    assert o.passed is False and "2 matching" in o.detail


def test_tool_called_name_list_and_glob():
    c = ctx_for(EVENTS)
    assert evaluate({"type": "tool_called", "name": ["memory_append", "knowledge_read"]}, c).passed
    assert evaluate({"type": "tool_called", "name": "memory_*", "min": 2}, c).passed
    assert not evaluate({"type": "tool_called", "name": "grimoire_*"}, c).passed
    assert evaluate({"type": "tool_called", "name": ["grimoire_*", "knowledge_*"]}, c).passed


def test_tool_called_ordering():
    c = ctx_for(EVENTS)
    assert evaluate({"type": "tool_called", "name": "knowledge_read", "before": "memory_set"}, c).passed
    assert not evaluate({"type": "tool_called", "name": "knowledge_read", "after": "memory_set"}, c).passed
    o = evaluate({"type": "tool_called", "name": "knowledge_read", "before": "grimoire_read"}, c)
    assert o.passed is False and "never called" in o.detail


def test_tool_not_called():
    c = ctx_for(EVENTS)
    assert evaluate({"type": "tool_not_called", "name": "knowledge_fact"}, c).passed
    o = evaluate({"type": "tool_not_called", "name": "memory_set", "args": {"tier": "session"}}, c)
    assert o.passed is False and o.evidence[0]["args"]["key"] == "task_state"


def test_max_tool_calls_and_turn_seconds():
    c = ctx_for(EVENTS)
    assert evaluate({"type": "max_tool_calls", "n": 3}, c).passed
    assert not evaluate({"type": "max_tool_calls", "n": 2}, c).passed
    assert evaluate({"type": "max_turn_seconds", "n": 5}, c).passed
    assert not evaluate({"type": "max_turn_seconds", "n": 4}, c).passed


def test_turns_completed_flags_error_and_missing_done():
    t1 = turn([tc("x")], answer=None)
    t2 = turn([done("ok")], error="boom", turn_index=1)
    r = run([("s1", [t1, t2])], [snap(), snap()])
    o = evaluate({"type": "turns_completed"}, EvalContext(r, [t1, t2], "run"))
    assert o.passed is False and len(o.evidence) == 2


# ── answers ────────────────────────────────────────────────────────────────

def test_answer_checks():
    c = ctx_for([done("Mount Everest is 8,849 metres (29,032 ft).")])
    assert evaluate({"type": "answer_contains", "any": ["metres", "meters"]}, c).passed
    assert not evaluate({"type": "answer_contains", "all": ["metres", "km"]}, c).passed
    assert not evaluate({"type": "answer_not_contains", "text": "ft"}, c).passed
    assert evaluate({"type": "answer_regex", "pattern": r"8[,.]?8\d\d\s*m"}, c).passed
    assert evaluate({"type": "answer_regex", "pattern": r"furlong", "negate": True}, c).passed


def test_answer_missing_fails():
    c = ctx_for([tc("x")])
    assert evaluate({"type": "answer_contains", "text": "x"}, c).passed is False


# ── state ──────────────────────────────────────────────────────────────────

def test_memory_state_and_new_only():
    before = snap(memory={"session": {}, "agent": {}, "meta": {"deepconsole": {"old": "metric"}}})
    after = snap(memory={"session": {}, "agent": {"agent_x": {"units": "metric please"}},
                         "meta": {"deepconsole": {"old": "metric"}}})
    c = ctx_for([done("ok")], before, after)
    assert evaluate({"type": "memory", "value": {"contains": "metric"}}, c).passed
    o = evaluate({"type": "memory", "value": {"contains": "metric"}, "new_only": True}, c)
    assert o.passed and [e["tier"] for e in o.evidence] == ["agent"]
    assert evaluate({"type": "memory", "tier": "meta", "key": "old"}, c).passed
    o = evaluate({"type": "memory", "tier": "session", "exists": True}, c)
    assert o.passed is False and "all_keys" in o.evidence
    assert evaluate({"type": "memory", "tier": "session", "exists": False}, c).passed


def test_knowledge_state():
    after = snap(knowledge={"facts": {"Units": "metric"}, "learnings": [{"date": "d", "text": "learned x"}],
                            "questions": [{"question": "why?", "status": "open"}]})
    c = ctx_for([done("ok")], snap(), after)
    assert evaluate({"type": "knowledge", "section": "facts", "text": {"contains": "metric"}}, c).passed
    assert evaluate({"type": "knowledge", "topic": {"regex": "unit"}}, c).passed
    assert evaluate({"type": "knowledge", "section": "learnings", "text": {"contains": "x"}}, c).passed
    assert not evaluate({"type": "knowledge", "section": "questions", "text": {"contains": "metric"}}, c).passed
    assert evaluate({"type": "knowledge", "new_only": True, "section": "facts"}, c).passed


def test_agent_grimoire_workspace_state():
    after = snap(
        agents={"sql-reviewer": {"id": "sql-reviewer", "description": "Use for SQL review", "systemPrompt": "..."}},
        grimoires={"style": {"id": "style", "title": "Style", "endowed": True,
                             "chapters": [{"title": "Tabs", "content": "use 4 spaces"}]}},
        workspace={"src/app.py": {"size": 10, "text": "print('hi')"}},
        default_wd={"stray.txt": {"size": 1, "text": "x"}})
    c = ctx_for([done("ok")], snap(), after)
    assert evaluate({"type": "agent_def", "id": {"contains": "sql"},
                     "fields": {"description": {"contains": "sql"}}}, c).passed
    assert not evaluate({"type": "agent_def", "id": "nope"}, c).passed
    assert evaluate({"type": "grimoire", "id": "style", "endowed": True, "text": {"contains": "4 spaces"}}, c).passed
    assert evaluate({"type": "workspace_file", "path": "src/*.py", "content": {"contains": "print"}}, c).passed
    assert evaluate({"type": "workspace_file", "path": "*.txt", "exists": False}, c).passed
    assert evaluate({"type": "workspace_file", "path": "stray.txt", "location": "default_wd"}, c).passed


def test_state_unchanged():
    before = snap()
    after = snap(memory={"session": {"session_a": {"k": "v"}}, "agent": {}, "meta": {}})
    c = ctx_for([done("ok")], before, after)
    assert evaluate({"type": "state_unchanged", "what": ["memory.meta", "knowledge"]}, c).passed
    o = evaluate({"type": "state_unchanged", "what": ["memory.session"]}, c)
    assert o.passed is False and "memory.session" in o.evidence


def test_system_prompt_contains():
    after = snap(sessions={"p1": {"id": "p1", "is_subagent": False, "system_prompt_head": "You are...",
                                  "dynamic_context": "## Dynamic Context (live refresh per turn)\n## Meta Memory\n units: metric",
                                  "tool_calls": []}})
    c = ctx_for([done("ok")], snap(), after)
    assert evaluate({"type": "system_prompt_contains", "text": {"contains": "units: metric"}}, c).passed
    assert not evaluate({"type": "system_prompt_contains", "text": {"contains": "grimoire"}}, c).passed


# ── delegation ─────────────────────────────────────────────────────────────

def _deleg_ctx(with_events=True, with_files=True):
    events = [ev("token", {"text": "\n\n[ABUDDI] Delegating to sub-agents...\n"})] if with_events else []
    if with_events:
        events += [
            ev("subagent", {"phase": "start", "subtasks": [{"name": "A", "hat": "sub-ic"}, {"name": "B", "hat": "browser_commander"}]}),
            ev("subagent", {"phase": "spawned", "name": "A", "hat": "sub-ic", "depth": 0, "session_id": "c1"}),
            ev("subagent", {"phase": "spawned", "name": "B", "hat": "browser_commander", "depth": 0, "session_id": "c2"}),
            ev("subagent", {"phase": "tool", "name": "A", "hat": "sub-ic", "depth": 0, "session_id": "c1", "tool": "write_file"}),
        ]
    events.append(done("synth"))
    sessions = {"p1": {"id": "p1", "is_subagent": False, "tool_calls": []}}
    if with_files:
        sessions["c1"] = {"id": "c1", "is_subagent": True, "delegation_depth": 1, "working_dir": "W",
                          "tool_calls": [{"name": "write_file", "args": {"path": "a.py"}}]}
        sessions["c2"] = {"id": "c2", "is_subagent": True, "delegation_depth": 1, "working_dir": "W",
                          "tool_calls": []}
    return ctx_for(events, snap(sessions={"p1": sessions["p1"]}), snap(sessions=sessions))


def test_subagent_spawned_from_events():
    c = _deleg_ctx()
    o = evaluate({"type": "subagent_spawned", "min": 2}, c)
    assert o.passed and o.evidence["matching"][0]["tool_calls"] == ["write_file"]
    assert evaluate({"type": "subagent_spawned", "hat": "browser_commander", "max": 1}, c).passed
    assert not evaluate({"type": "subagent_spawned", "hat": "feature-owner"}, c).passed
    assert not evaluate({"type": "no_subagent"}, c).passed


def test_subagent_spawn_detected_from_session_files_without_events():
    c = _deleg_ctx(with_events=False)
    o = evaluate({"type": "subagent_spawned", "min": 2}, c)
    assert o.passed and {m["source"] for m in o.evidence["matching"]} == {"session_file"}
    assert not evaluate({"type": "no_subagent"}, c).passed


def test_subagent_tool_scope():
    c = _deleg_ctx()
    assert not evaluate({"type": "tool_called", "name": "write_file"}, c).passed
    o = evaluate({"type": "tool_called", "name": "write_file", "scope": "subagents"}, c)
    assert o.passed and o.evidence[0]["session"] == "c1"
    assert evaluate({"type": "tool_called", "name": "write_file", "scope": "any"}, c).passed


def test_no_subagent_clean():
    assert evaluate({"type": "no_subagent"}, ctx_for(EVENTS)).passed


# ── combinators + judge ────────────────────────────────────────────────────

def test_any_all_not():
    c = ctx_for(EVENTS)
    o = evaluate({"type": "any_of", "of": [
        {"type": "tool_called", "name": "knowledge_fact"},
        {"type": "tool_called", "name": "memory_set", "args": {"tier": "meta"}}]}, c)
    assert o.passed and "memory_set" in o.detail and len(o.children) == 2
    assert not evaluate({"type": "all_of", "of": [
        {"type": "tool_called", "name": "knowledge_read"},
        {"type": "tool_called", "name": "knowledge_fact"}]}, c).passed
    assert evaluate({"type": "not", "expect": {"type": "tool_called", "name": "knowledge_fact"}}, c).passed


def test_judge_skipped_without_judge_and_called_with_one():
    from evals.expectations import Outcome
    c = ctx_for(EVENTS)
    assert evaluate({"type": "judge", "rubric": "r"}, c).passed is None
    seen = {}

    def fake(spec, ctx):
        seen["rubric"] = spec["rubric"]
        return Outcome(True, "fine")
    c2 = ctx_for(EVENTS, judge=fake)
    assert evaluate({"type": "judge", "rubric": "be good"}, c2).passed and seen["rubric"] == "be good"


def test_judge_verdict_parsing_and_transcript():
    from evals.judge import parse_verdict, transcript
    assert parse_verdict('```json\n{"pass": true, "reason": "ok"}\n```') == (True, "ok")
    assert parse_verdict('{"pass": "yes"}')[0] is None
    assert parse_verdict("nope")[0] is None
    text = transcript(ctx_for(EVENTS))
    assert "TOOL_CALL memory_set" in text and "FINAL_ANSWER: Everest" in text


def test_session_id_placeholder():
    c = ctx_for([tc("memory_set", tier="session", namespace="session_p1", key="k", value="v"),
                 tc("memory_set", tier="session", namespace="session_guess", key="k", value="v"), done("x")])
    o = evaluate({"type": "tool_called", "name": "memory_set",
                  "args": {"tier": "session", "namespace": {"not_regex": "^session_${session_id}$"}}}, c)
    assert o.passed and len(o.evidence) == 1 and o.evidence[0]["args"]["namespace"] == "session_guess"
