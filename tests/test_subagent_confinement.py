"""Delegated sub-agents must stay inside their parent session's working dir,
git checkpoints must never run outside it, failed children must not be
reported as success, and session-tier memory must land in the calling
session's own namespace."""
import json
import os
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import engine
import memory as _memory
import tools
from agent_orchestrator import SubAgentDispatch, resolve_child_working_dir
from safety import bind_session_memory_namespace, safe_dispatch


def _real(p):
    return os.path.realpath(str(p))


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    sd = tmp_path / "sessions"
    sd.mkdir()
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(sd))
    monkeypatch.setattr(_memory, "MEMORY_DIR", str(tmp_path / "mem"))
    wd = tmp_path / "project"
    wd.mkdir()
    return {"root": tmp_path, "sessions": sd, "wd": wd}


# ── working-dir resolution rules ───────────────────────────────────────────

@pytest.mark.parametrize("given", [None, "", ".", "./", "<working_dir>", "{working_dir}",
                                   "${working_dir}", "  .  "])
def test_unset_dot_and_placeholders_resolve_to_parent(tmp_path, given):
    assert resolve_child_working_dir(given, str(tmp_path)) == _real(tmp_path)


def test_relative_path_resolves_against_parent_not_process_cwd(tmp_path):
    (tmp_path / "sub").mkdir()
    got = resolve_child_working_dir("sub", str(tmp_path))
    assert got == _real(tmp_path / "sub")
    assert got != os.path.realpath(os.path.join(os.getcwd(), "sub"))


def test_relative_missing_dir_falls_back_to_parent(tmp_path):
    assert resolve_child_working_dir("does-not-exist", str(tmp_path)) == _real(tmp_path)


def test_absolute_inside_parent_is_kept(tmp_path):
    inner = tmp_path / "a" / "b"
    inner.mkdir(parents=True)
    assert resolve_child_working_dir(str(inner), str(tmp_path)) == _real(inner)


@pytest.mark.parametrize("escape", ["..", "../sibling", "sub/../../sibling"])
def test_relative_escape_is_clamped(tmp_path, escape):
    parent = tmp_path / "parent"
    parent.mkdir()
    (tmp_path / "sibling").mkdir()
    (parent / "sub").mkdir()
    assert resolve_child_working_dir(escape, str(parent)) == _real(parent)


def test_absolute_outside_parent_is_clamped(tmp_path, caplog):
    parent = tmp_path / "parent"
    parent.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with caplog.at_level("WARNING"):
        assert resolve_child_working_dir(str(outside), str(parent)) == _real(parent)
    assert "outside the parent" in caplog.text
    # The backend's own cwd and a drive root are outside too.
    assert resolve_child_working_dir(os.getcwd(), str(parent)) == _real(parent)
    assert resolve_child_working_dir(os.path.abspath(os.sep), str(parent)) == _real(parent)


def test_prefix_sibling_is_not_inside(tmp_path):
    # C:\x\proj-other is NOT inside C:\x\proj even though it shares a prefix.
    parent = tmp_path / "proj"
    parent.mkdir()
    other = tmp_path / "proj-other"
    other.mkdir()
    assert resolve_child_working_dir(str(other), str(parent)) == _real(parent)


# ── child sessions inherit the parent's dir end to end ─────────────────────

def _fake_chat(seen):
    async def chat_session(session_id, message, owner="local", browser_port=None):
        seen.append(engine.get_session(session_id, owner=owner))
        yield {"event": "token", "data": {"text": "did it"}}
        yield {"event": "done", "data": {"response": "did it"}}
    return chat_session


async def test_children_get_parent_working_dir(dirs, monkeypatch):
    seen, checkpoints = [], []
    monkeypatch.setattr(engine, "chat_session", _fake_chat(seen))
    monkeypatch.setattr(tools, "git_checkpoint",
                        lambda wd, msg, session_root=None: checkpoints.append((wd, session_root)))
    parent = engine.create_session(working_dir=str(dirs["wd"]))
    orch = SubAgentDispatch(engine)
    subtasks = [
        {"name": "a", "hat": "sub-ic", "context": "x", "workingDirectory": "."},
        {"name": "b", "hat": "sub-ic", "context": "y", "workingDirectory": "C:\\"},
        {"name": "c", "hat": "sub-ic", "context": "z"},
    ]
    # Parent dir is looked up from the parent session (nothing passed explicitly).
    results = await orch.dispatch_subtasks(parent["id"], subtasks)
    assert [r["status"] for r in results] == ["completed"] * 3

    files = [json.loads(p.read_text(encoding="utf-8"))
             for p in dirs["sessions"].glob("*.json")]
    children = [f for f in files if f.get("is_subagent")]
    assert len(children) == 3
    for c in children:
        assert c["working_dir"] == _real(dirs["wd"])
        assert c["delegation_depth"] == 1
    for wd, root in checkpoints:
        assert wd == _real(dirs["wd"]) and root == str(dirs["wd"])


async def test_explicit_parent_working_dir_wins_over_unknown_session(dirs, monkeypatch):
    seen = []
    monkeypatch.setattr(engine, "chat_session", _fake_chat(seen))
    monkeypatch.setattr(tools, "git_checkpoint", lambda *a, **k: None)
    orch = SubAgentDispatch(engine)
    await orch.dispatch_subtasks(
        "unknown", [{"name": "a", "context": "x", "workingDirectory": "."},
                    {"name": "b", "context": "y"}],
        parent_working_dir=str(dirs["wd"]))
    assert {s["working_dir"] for s in seen} == {_real(dirs["wd"])}


async def test_nested_delegation_stays_confined(dirs, monkeypatch):
    """A child that itself emits DELEGATE recurses (this used to TypeError on
    an `owner=` kwarg) and its children stay inside the parent's dir."""
    (dirs["wd"] / "pkg").mkdir()
    seen = []

    async def chat_session(session_id, message, owner="local", browser_port=None):
        sess = engine.get_session(session_id, owner=owner)
        seen.append(sess)
        if sess["delegation_depth"] == 1 and message == "split":
            text = ("MAESTRO_DECISION: DELEGATE\n"
                    '[SUBTASK]{"name": "n1", "context": "x", "workingDirectory": "."}[/SUBTASK]\n'
                    '[SUBTASK]{"name": "n2", "context": "y", "workingDirectory": "C:\\\\"}[/SUBTASK]')
        else:
            text = "ok"
        yield {"event": "token", "data": {"text": text}}
        yield {"event": "done", "data": {"response": text}}

    monkeypatch.setattr(engine, "chat_session", chat_session)
    monkeypatch.setattr(tools, "git_checkpoint", lambda *a, **k: None)
    orch = SubAgentDispatch(engine)
    results = await orch.dispatch_subtasks(
        "p", [{"name": "outer", "context": "split", "workingDirectory": "pkg"},
              {"name": "other", "context": "plain"}],
        parent_working_dir=str(dirs["wd"]))
    assert results[0]["status"] == "completed" and len(results[0]["sub_results"]) == 2
    grand = [s for s in seen if s["delegation_depth"] == 2]
    assert len(grand) == 2
    # Grandchildren inherit the child's dir (pkg), which is inside the parent's.
    assert {s["working_dir"] for s in grand} == {_real(dirs["wd"] / "pkg")}


# ── failure reporting ──────────────────────────────────────────────────────

async def test_child_error_is_reported_failed(dirs, monkeypatch):
    async def chat_session(session_id, message, owner="local", browser_port=None):
        if message == "bad":
            yield {"event": "error", "data": {"message": "DeepSeek stream stalled"}}
        else:
            yield {"event": "token", "data": {"text": "fine"}}
            yield {"event": "done", "data": {"response": "fine"}}

    monkeypatch.setattr(engine, "chat_session", chat_session)
    monkeypatch.setattr(tools, "git_checkpoint", lambda *a, **k: None)
    orch = SubAgentDispatch(engine)
    results = await orch.dispatch_subtasks(
        "p", [{"name": "good", "context": "ok"}, {"name": "broken", "context": "bad"}],
        parent_working_dir=str(dirs["wd"]))
    by_name = {r["name"]: r for r in results}
    assert by_name["good"]["status"] == "completed"
    assert by_name["broken"]["status"] == "failed"
    assert "stalled" in by_name["broken"]["error"]


async def test_child_with_no_output_is_failed(dirs, monkeypatch):
    async def chat_session(session_id, message, owner="local", browser_port=None):
        yield {"event": "done", "data": {"response": ""}}

    monkeypatch.setattr(engine, "chat_session", chat_session)
    monkeypatch.setattr(tools, "git_checkpoint", lambda *a, **k: None)
    results = await SubAgentDispatch(engine).dispatch_subtasks(
        "p", [{"name": "silent", "context": "x"}], parent_working_dir=str(dirs["wd"]))
    assert results[0]["status"] == "failed"


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=MagicMock()):
        yield AbuddiDeepSeekBackend()


def _result_block(text):
    return json.loads(text.split("RESULT:", 1)[1])


def test_synthesis_status_reflects_failures(backend):
    ok = {"name": "a", "status": "completed"}
    bad = {"name": "b", "status": "failed", "error": "boom"}
    assert _result_block(backend._synthesize_results({}, [ok, ok]))["status"] == "success"
    partial = backend._synthesize_results({}, [ok, bad])
    assert _result_block(partial)["status"] == "partial"
    assert "Synthesis Complete" not in partial and "boom" in partial
    assert _result_block(backend._synthesize_results({}, [bad, bad]))["status"] == "failed"
    assert _result_block(backend._synthesize_results({}, []))["status"] == "failed"


# ── the backend passes the parent's identity explicitly ────────────────────

async def test_backend_passes_parent_session_and_working_dir(backend, monkeypatch, tmp_path):
    captured = {}

    class FakeOrch:
        async def dispatch_subtasks(self, **kw):
            captured.update(kw)
            return [{"name": "a", "status": "completed"}, {"name": "b", "status": "completed"}]

    monkeypatch.setattr("backends.abuddi_deepseek.get_orchestrator", lambda *_: FakeOrch())
    backend._triage = AsyncMock(return_value={
        "score": 30, "decision": "DELEGATE", "is_code": True,
        "subtasks": [{"name": "a", "workingDirectory": "."}, {"name": "b"}]})
    config = {"delegation_depth": 0, "session_id": "abc123def456", "owner": "alice",
              "working_dir": str(tmp_path)}
    # No "Session:" line in the prompt — identity must come from config.
    events = [e async for e in backend.stream(
        [{"role": "system", "content": "no id here"}, {"role": "user", "content": "go"}],
        [], config)]
    assert captured["parent_session_id"] == "abc123def456"
    assert captured["parent_working_dir"] == str(tmp_path)
    assert captured["parent_owner"] == "alice"
    assert backend._triage.call_args.kwargs["working_dir"] == str(tmp_path)
    assert events[-1]["type"] == "response"


def test_triage_prompt_states_real_working_dir(tmp_path):
    from backends.abuddi_deepseek import build_triage_prompt
    p = build_triage_prompt(str(tmp_path))
    assert str(tmp_path) in p
    assert json.dumps(str(tmp_path)) in p  # the SUBTASK example uses the real path
    assert '"<working_dir>"' not in p
    assert '"<working_dir>"' in build_triage_prompt()  # unchanged without a dir


async def test_engine_request_config_carries_session_identity(dirs, monkeypatch):
    seen = {}

    class FakeBackend:
        async def stream(self, history, tools_, config=None):
            seen.update(config)
            yield {"type": "response", "content": "done", "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda *a, **k: FakeBackend())
    monkeypatch.setattr(engine, "_generate_and_store_title", AsyncMock(return_value=None))
    s = engine.create_session(working_dir=str(dirs["wd"]))
    async for _ in engine.chat_session(s["id"], "hi"):
        pass
    assert seen["session_id"] == s["id"]
    assert seen["working_dir"] == str(dirs["wd"])
    assert seen["owner"] == "local"


# ── tool confinement (same for children as for parents) ────────────────────

def test_relative_run_command_working_dir_resolves_in_workspace(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setitem(tools.TOOLS, "run_command",
                        lambda command, working_dir=None: captured.update(wd=working_dir) or "ok")
    safe_dispatch("run_command", {"command": "dir", "working_dir": "."}, workspace=str(tmp_path))
    assert os.path.normpath(captured["wd"]) == os.path.normpath(str(tmp_path))
    safe_dispatch("run_command", {"command": "dir", "working_dir": "sub"}, workspace=str(tmp_path))
    assert captured["wd"] == os.path.join(str(tmp_path), "sub")


def test_list_directory_defaults_to_workspace(tmp_path):
    (tmp_path / "marker.txt").write_text("x")
    out = safe_dispatch("list_directory", {"path": "."}, workspace=str(tmp_path))
    assert "marker.txt" in out
    out = safe_dispatch("list_directory", {}, workspace=str(tmp_path))
    assert "marker.txt" in out


def test_run_command_missing_dir_errors_instead_of_using_server_cwd(tmp_path):
    out = tools.run_command("Get-Location", working_dir=str(tmp_path / "nope"))
    assert out.startswith("Error:") and "does not exist" in out


# ── git checkpoint confinement ─────────────────────────────────────────────

def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    (r / "seed.txt").write_text("x")
    _git(r, "add", "seed.txt")
    _git(r, "commit", "-q", "-m", "init")
    return r


def test_git_checkpoint_refuses_relative_and_missing_dirs(monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "_git_commit", lambda *a: calls.append(a) or True)
    assert tools.git_checkpoint(".", "m") is False
    assert tools.git_checkpoint("", "m") is False
    assert tools.git_checkpoint(None, "m") is False
    assert tools.git_checkpoint(os.path.join(os.path.abspath(os.sep), "no", "such", "dir"), "m") is False
    assert calls == []


def test_git_checkpoint_refuses_outside_session_root(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "_git_commit", lambda *a: calls.append(a) or True)
    (tmp_path / "session").mkdir()
    (tmp_path / "other").mkdir()
    assert tools.git_checkpoint(str(tmp_path / "other"), "m",
                                session_root=str(tmp_path / "session")) is False
    assert calls == []


def test_git_checkpoint_noop_outside_a_repo(tmp_path):
    (tmp_path / "f.txt").write_text("x")
    assert tools.git_checkpoint(str(tmp_path), "m") is False
    assert not (tmp_path / ".git").exists()


def test_git_checkpoint_only_commits_inside_working_dir(repo):
    sess = repo / "sess"
    sess.mkdir()
    (sess / "inside.txt").write_text("in")
    (repo / "outside.txt").write_text("out")
    assert tools.git_checkpoint(str(sess), "agent: x", session_root=str(sess)) is True
    committed = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert committed == ["sess/inside.txt"]
    assert "outside.txt" in _git(repo, "status", "--porcelain")


# ── Bug 2: session id in prompt + memory namespace binding ─────────────────

def test_default_prompt_contains_session_id(dirs):
    s = engine.create_session(working_dir=str(dirs["wd"]))
    assert f"Session: {s['id']}" in s["system_prompt"]
    assert f"namespace='session_{s['id']}'" in s["system_prompt"]
    assert "session_{id}" not in s["system_prompt"]


def test_custom_prompt_gets_session_line(dirs):
    s = engine.create_session(system_prompt="You are a sub-agent.", working_dir=str(dirs["wd"]),
                              is_subagent=True)
    assert s["system_prompt"].startswith("You are a sub-agent.")
    assert f"Session: {s['id']}" in s["system_prompt"]
    # Not duplicated when the caller already included it.
    s2 = engine.create_session(system_prompt="x")
    assert s2["system_prompt"].count("Session: ") == 1


def test_backend_session_id_fallback_reads_prompt_line(backend, dirs):
    s = engine.create_session()
    assert backend._get_session_id([{"role": "system", "content": s["system_prompt"]}]) == s["id"]


@pytest.mark.parametrize("ns", [None, "", "session_current", "session_math", "session_{id}",
                                "session_ffffffffffff"])
def test_bind_session_namespace_rewrites_wrong_or_missing(ns):
    args = {"tier": "session", "key": "k", "value": "v"}
    if ns is not None:
        args["namespace"] = ns
    out = bind_session_memory_namespace("memory_set", args, "abc123def456")
    assert out["namespace"] == "session_abc123def456"
    assert out["key"] == "k" and out["value"] == "v"


def test_bind_session_namespace_keeps_correct_and_other_tiers():
    own = {"tier": "session", "namespace": "session_abc123def456", "key": "k"}
    assert bind_session_memory_namespace("memory_get", own, "abc123def456") is own
    agent = {"tier": "agent", "namespace": "agent_sub-ic", "key": "k"}
    assert bind_session_memory_namespace("memory_set", agent, "abc123def456") is agent
    meta = {"tier": "meta", "namespace": "deepconsole"}
    assert bind_session_memory_namespace("memory_clear", meta, "abc123def456") is meta
    other_tool = {"tier": "session", "path": "x"}
    assert bind_session_memory_namespace("write_file", other_tool, "abc") is other_tool
    assert bind_session_memory_namespace("memory_set", {"tier": "session"}, None) == {"tier": "session"}


async def test_engine_binds_invented_namespace_and_reinjects_it(dirs, monkeypatch):
    """End to end: the model writes to 'session_current'; the engine stores it
    under the real session namespace, which is injected into the next turn."""
    calls = {"n": 0}
    prompts = []

    class FakeBackend:
        async def stream(self, history, tools_, config=None):
            calls["n"] += 1
            prompts.append(history[0]["content"])
            if calls["n"] == 1:
                yield {"type": "response", "content": "", "tool_calls": [{
                    "id": "c1", "name": "memory_set",
                    "args": {"tier": "session", "namespace": "session_current",
                             "key": "task_state", "value": "step-1-done"}}]}
            else:
                yield {"type": "response", "content": "ok", "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda *a, **k: FakeBackend())
    monkeypatch.setattr(engine, "_generate_and_store_title", AsyncMock(return_value=None))
    s = engine.create_session(working_dir=str(dirs["wd"]))
    async for _ in engine.chat_session(s["id"], "remember"):
        pass
    assert _memory.get("session", f"session_{s['id']}")["memory"] == {"task_state": "step-1-done"}
    assert "session_current" not in _memory.list_namespaces("session")["session"]
    async for _ in engine.chat_session(s["id"], "again"):
        pass
    assert "step-1-done" in prompts[-1]
