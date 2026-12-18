"""Release hygiene: no developer-machine paths, session working_dir is the
single source of truth, and the git workflow / ClaudePlus review are opt-in."""
import asyncio
import os
import subprocess

import pytest

import engine
import git_workflow as gw
from agent_orchestrator import ABUDDI_SYSTEM_PROMPT, SubAgentDispatch
from backends.abuddi_deepseek import TRIAGE_PROMPT_TEMPLATE

WF_ENV = ("ABUDDI_GIT_WORKFLOW", "ABUDDI_CLAUDEPLUS_URL", "ABUDDI_GIT_WORKFLOW_DIR",
          "ABUDDI_DEFAULT_WORKING_DIR")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in WF_ENV:
        monkeypatch.delenv(k, raising=False)
    gw._reset_state()
    yield
    gw._reset_state()


def _tool_names(tools):
    return {t["function"]["name"] for t in tools}


# ── working directory ──────────────────────────────────────────────────────

def test_default_working_dir_is_home():
    assert engine.default_working_dir() == os.path.abspath(os.path.expanduser("~"))


def test_default_working_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ABUDDI_DEFAULT_WORKING_DIR", str(tmp_path))
    assert engine.default_working_dir() == str(tmp_path)


def test_prompt_uses_session_working_dir(tmp_path):
    prompt = engine.build_system_prompt(working_dir=str(tmp_path))
    assert f"Working directory: {tmp_path}" in prompt


def test_create_session_stores_resolved_working_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(tmp_path))
    monkeypatch.setenv("ABUDDI_DEFAULT_WORKING_DIR", str(tmp_path / "ws"))
    s = engine.create_session()
    assert s["working_dir"] == str(tmp_path / "ws")
    assert f"Working directory: {tmp_path / 'ws'}" in s["system_prompt"]
    s2 = engine.create_session(working_dir=str(tmp_path))
    assert s2["working_dir"] == str(tmp_path)


@pytest.mark.parametrize("text", [ABUDDI_SYSTEM_PROMPT, TRIAGE_PROMPT_TEMPLATE,
                                  engine.build_system_prompt()])
def test_no_developer_paths_in_prompts(text):
    lowered = text.lower()
    for bad in ("c:/github", "c:\\github", "/mnt/c", "8081"):
        assert bad not in lowered


class _FakeEngine:
    def __init__(self, wd):
        self.wd = wd

    def get_session(self, session_id, owner="local"):
        return {"id": session_id, "working_dir": self.wd}


@pytest.mark.parametrize("given,expected", [
    (None, "/parent/wd"),
    ("", "/parent/wd"),
    ("<working_dir>", "/parent/wd"),
    ("/explicit", "/explicit"),
])
def test_subtask_inherits_parent_working_dir(given, expected):
    orch = SubAgentDispatch(_FakeEngine("/parent/wd"))
    sub = {"name": "x"} if given is None else {"name": "x", "workingDirectory": given}
    assert orch._subtask_working_dir(sub, "p1", "local") == expected


# ── git workflow opt-in ────────────────────────────────────────────────────

def test_workflow_tools_hidden_and_prompt_silent_by_default():
    assert not gw.workflow_enabled()
    names = _tool_names(engine._tools_for_session({}))
    assert not any(n.startswith("code_workflow_") for n in names)
    prompt = engine.build_system_prompt()
    assert "code_workflow_" not in prompt
    assert "ClaudePlus" not in prompt


def test_workflow_enabled_by_flag_without_review(monkeypatch):
    monkeypatch.setenv("ABUDDI_GIT_WORKFLOW", "1")
    assert gw.workflow_enabled() and not gw.review_enabled()
    assert "code_workflow_start" in _tool_names(engine._tools_for_session({}))
    prompt = engine.build_system_prompt()
    assert "code_workflow_start" in prompt
    assert "automated review is not configured" in prompt


def test_claudeplus_url_enables_workflow_and_review(monkeypatch):
    monkeypatch.setenv("ABUDDI_CLAUDEPLUS_URL", "http://127.0.0.1:8081/")
    assert gw.workflow_enabled() and gw.review_enabled()
    assert gw.claudeplus_url() == "http://127.0.0.1:8081"
    assert "automated code review" in engine.build_system_prompt()


def test_workflow_errors_when_not_a_repo(tmp_path):
    for result in (gw.start_workflow("t", working_dir=str(tmp_path)),
                   gw.merge_branch(working_dir=str(tmp_path)),
                   gw.abort_workflow(working_dir=str(tmp_path))):
        assert "not inside a git repository" in result["error"]
    status = gw.get_workflow_status(working_dir=str(tmp_path))
    assert "error" in status and status["active"] is False


def test_workflow_errors_without_any_working_dir():
    assert "No working directory" in gw.start_workflow("t")["error"]


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    (r / "a.txt").write_text("one\n")
    _git(r, "add", "a.txt")
    _git(r, "commit", "-q", "-m", "init")
    return r


def test_full_workflow_without_review_does_not_hang(repo):
    import tools
    out = tools.code_workflow_start("Add thing", working_dir=str(repo))
    assert "feature/add-thing" in out
    (repo / "a.txt").write_text("two\n")
    out = tools.code_workflow_submit(["a.txt"], "edit a", working_dir=str(repo))
    assert "review is unavailable" in out.lower()
    out = tools.code_workflow_merge(working_dir=str(repo))
    assert "Merged branch 'feature/add-thing' into 'main'" in out
    assert (repo / "a.txt").read_text() == "two\n"


def test_abort_workflow(repo):
    assert gw.start_workflow("Scrap", working_dir=str(repo))["ok"]
    res = gw.abort_workflow(working_dir=str(repo))
    assert res["ok"] and res["base"] == "main"
    assert gw.get_current_branch(str(repo)) == "main"


def test_engine_injects_session_working_dir_into_workflow_tools(monkeypatch, tmp_path):
    """chat_session must hand code_workflow_* the session's working_dir."""
    seen = {}

    def fake_dispatch(name, args, browser_port=None, workspace=None):
        seen.update(name=name, args=args, workspace=workspace)
        return "ok"

    monkeypatch.setattr(engine, "safe_dispatch", fake_dispatch)
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(tmp_path))
    monkeypatch.setenv("ABUDDI_GIT_WORKFLOW", "1")
    s = engine.create_session(working_dir=str(tmp_path))

    calls = {"n": 0}

    class FakeBackend:
        async def stream(self, history, tools, config=None):
            calls["n"] += 1
            if calls["n"] == 1:
                yield {"type": "response", "content": "",
                       "tool_calls": [{"id": "c1", "name": "code_workflow_status", "args": {}}]}
            else:
                yield {"type": "response", "content": "done", "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda *a, **k: FakeBackend())

    async def run():
        async for _ in engine.chat_session(s["id"], "status?"):
            pass

    asyncio.run(run())
    assert seen["name"] == "code_workflow_status"
    assert seen["args"]["working_dir"] == str(tmp_path)
    assert seen["workspace"] == str(tmp_path)
