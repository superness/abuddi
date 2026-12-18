import json
import pytest
import asyncio
from engine import (
    create_session, get_session, list_sessions, delete_session,
    build_system_prompt, chat_session,
    _tools_for_session, TOOLS, SUBAGENT_TOOLS,
)


def _has_ask_user(tools):
    return any(t.get("function", {}).get("name") == "ask_user" for t in tools)


def test_subagent_tools_exclude_ask_user():
    # A delegated child has no human attached; ask_user would hang forever.
    assert _has_ask_user(TOOLS)
    assert not _has_ask_user(SUBAGENT_TOOLS)
    assert len(SUBAGENT_TOOLS) == len(TOOLS) - 1


def test_tools_for_session_drops_ask_user_for_subagents():
    assert _has_ask_user(_tools_for_session({}))
    assert _has_ask_user(_tools_for_session({"is_subagent": False}))
    assert not _has_ask_user(_tools_for_session({"is_subagent": True}))


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def no_llm_title(monkeypatch):
    """chat_session generates a title after the first exchange; never let a
    test reach the real DeepSeek title call (DEEPSEEK_API_KEY may be set)."""
    import session_title

    async def _no_title(first_user, first_assistant):
        return None
    monkeypatch.setattr(session_title, "generate_title", _no_title)


def _session_file(sessions_dir, session_id, owner="local"):
    # Sessions are stored per owner as <owner>_<id>.json.
    return sessions_dir / f"{owner}_{session_id}.json"


def test_create_session_writes_file(sessions_dir):
    session = create_session()
    assert "id" in session
    assert _session_file(sessions_dir, session["id"]).exists()


def test_create_session_writes_file_under_owner_prefix(sessions_dir):
    session = create_session(owner="alice")
    assert _session_file(sessions_dir, session["id"], owner="alice").exists()
    assert not _session_file(sessions_dir, session["id"]).exists()


def test_create_session_has_system_message(sessions_dir):
    session = create_session()
    data = json.loads(_session_file(sessions_dir, session["id"]).read_text(encoding="utf-8"))
    assert data["history"][0]["role"] == "system"


def test_create_session_returns_metadata_not_history(sessions_dir):
    session = create_session()
    assert "history" not in session
    assert "id" in session
    assert "created_at" in session


def test_create_session_stores_backend(sessions_dir):
    session = create_session(backend="abuddi-deepseek")
    data = json.loads(_session_file(sessions_dir, session["id"]).read_text(encoding="utf-8"))
    assert data["backend"] == "abuddi-deepseek"
    assert session["backend"] == "abuddi-deepseek"


def test_create_session_unknown_backend_raises(sessions_dir):
    with pytest.raises(ValueError, match="Unknown backend"):
        create_session(backend="nonexistent")
    # ollama is deliberately not registered (see backends/__init__.py)
    with pytest.raises(ValueError, match="Unknown backend"):
        create_session(backend="ollama")
    assert list(sessions_dir.glob("*.json")) == []  # nothing persisted


def test_get_session_loads_from_disk(sessions_dir):
    created = create_session()
    loaded = get_session(created["id"])
    assert loaded["id"] == created["id"]
    assert "history" in loaded


def test_get_session_raises_for_missing(sessions_dir):
    with pytest.raises(FileNotFoundError):
        get_session("nonexistent")


def test_create_session_writes_metadata_sidecar(sessions_dir):
    session = create_session()
    meta_path = sessions_dir / ".meta" / f"local_{session['id']}.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["id"] == session["id"]
    assert "message_count" in meta and "last_active" in meta


def test_list_sessions_reads_sidecar_not_full_session(sessions_dir):
    import os, time
    session = create_session()
    meta_path = sessions_dir / ".meta" / f"local_{session['id']}.json"
    # plant a distinctive value in the sidecar only; bump its mtime so it's fresh
    meta = json.loads(meta_path.read_text())
    meta["summary"] = "SIDECAR-WINS"
    meta_path.write_text(json.dumps(meta))
    later = time.time() + 10
    os.utime(meta_path, (later, later))
    listed = list_sessions()
    assert listed[0]["summary"] == "SIDECAR-WINS"


def test_list_sessions_backfills_missing_sidecar(sessions_dir):
    session = create_session()
    meta_path = sessions_dir / ".meta" / f"local_{session['id']}.json"
    meta_path.unlink()
    listed = list_sessions()
    assert [s["id"] for s in listed] == [session["id"]]
    assert meta_path.exists()  # regenerated via one-time full parse


def test_list_sessions_regenerates_stale_sidecar(sessions_dir):
    import os, time
    session = create_session()
    spath = sessions_dir / f"local_{session['id']}.json"
    data = json.loads(spath.read_text())
    data["backend"] = "freshly-changed"
    spath.write_text(json.dumps(data))
    later = time.time() + 10
    os.utime(spath, (later, later))  # session file newer than sidecar
    listed = list_sessions()
    assert listed[0]["backend"] == "freshly-changed"


def test_delete_session_removes_sidecar(sessions_dir):
    session = create_session()
    meta_path = sessions_dir / ".meta" / f"local_{session['id']}.json"
    assert meta_path.exists()
    delete_session(session["id"])
    assert not meta_path.exists()


def test_list_sessions_returns_metadata(sessions_dir):
    create_session()
    create_session()
    sessions = list_sessions()
    assert len(sessions) == 2
    for s in sessions:
        assert "id" in s
        assert "message_count" in s
        assert "history" not in s


def test_list_sessions_sorted_by_last_active(sessions_dir):
    import time
    s1 = create_session()
    time.sleep(0.01)
    s2 = create_session()
    sessions = list_sessions()
    ids = [s["id"] for s in sessions]
    assert s2["id"] == ids[0]


def test_delete_session_removes_file(sessions_dir):
    session = create_session()
    assert _session_file(sessions_dir, session["id"]).exists()
    delete_session(session["id"])
    assert not _session_file(sessions_dir, session["id"]).exists()


def test_delete_session_raises_for_missing(sessions_dir):
    with pytest.raises(FileNotFoundError):
        delete_session("nonexistent")


def test_build_system_prompt_contains_default_working_dir(monkeypatch):
    # No working_dir given -> the user's home dir (never a developer checkout).
    import os
    monkeypatch.delenv("ABUDDI_DEFAULT_WORKING_DIR", raising=False)
    prompt = build_system_prompt()
    assert f"Working directory: {os.path.abspath(os.path.expanduser('~'))}" in prompt
    assert "C:/github" not in prompt


async def test_chat_session_yields_done_event(sessions_dir, no_llm_title):
    from unittest.mock import MagicMock, patch

    session = create_session()

    async def mock_stream(messages, tools, config=None):
        yield {"type": "token", "text": "Hello there!"}
        yield {"type": "response", "content": "Hello there!", "tool_calls": []}

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream
    mock_backend.MODEL = "mock-model"

    with patch("engine.get_backend", return_value=mock_backend):
        events = [e async for e in chat_session(session["id"], "hi")]

    # The turn ends with "done" (carrying the full response), followed only by
    # the eager one-time title for the session's first exchange.
    assert [e["event"] for e in events] == ["token", "done", "summary"]
    assert events[1]["data"]["response"] == "Hello there!"
    assert events[2]["data"] == {"text": "hi", "session_id": session["id"]}


async def test_chat_session_dispatches_tool_call(sessions_dir, no_llm_title):
    from unittest.mock import MagicMock, patch

    session = create_session()

    call_count = 0

    async def mock_stream(messages, tools, config=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield {"type": "response", "content": "", "tool_calls": [
                {"name": "list_directory", "args": {"path": "."}, "id": "call_t1"}
            ]}
        else:
            yield {"type": "token", "text": "Done"}
            yield {"type": "response", "content": "Done", "tool_calls": []}

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream
    mock_backend.MODEL = "mock-model"

    with patch("engine.get_backend", return_value=mock_backend), \
         patch("engine.safe_dispatch", return_value="[file] engine.py"):
        events = [e async for e in chat_session(session["id"], "look around")]

    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["data"]["name"] == "list_directory"

    done_events = [e for e in events if e["event"] == "done"]
    assert len(done_events) == 1
    assert done_events[0]["data"]["response"] == "Done"


async def test_chat_session_errors_if_no_response_chunk(sessions_dir, no_llm_title):
    from unittest.mock import MagicMock, patch

    session = create_session()

    async def mock_stream(messages, tools, config=None):
        yield {"type": "token", "text": "partial..."}
        # Never yields a "response" chunk

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream

    # chat_session reports loop failures as an SSE "error" event (and ends the
    # stream) rather than raising out of the generator.
    with patch("engine.get_backend", return_value=mock_backend):
        events = [e async for e in chat_session(session["id"], "hi")]

    assert events[-1]["event"] == "error"
    assert "response chunk" in events[-1]["data"]["message"]
    assert not any(e["event"] == "done" for e in events)


async def test_chat_session_ask_user_path(sessions_dir, no_llm_title):
    from unittest.mock import MagicMock, patch
    import engine as eng

    session = create_session()
    call_count = 0

    async def mock_stream(messages, tools, config=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield {"type": "response", "content": "", "tool_calls": [
                {"name": "ask_user", "args": {"question": "Which file?"}, "id": "call_ask1"}
            ]}
        else:
            yield {"type": "response", "content": "Done!", "tool_calls": []}

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream

    async def run_chat():
        events = []
        async for event in chat_session(session["id"], "do something"):
            events.append(event)
            if event["event"] == "ask":
                # Simulate user answering the question
                queue = eng.get_ask_queue(session["id"])
                await queue.put("file.txt")
        return events

    with patch("engine.get_backend", return_value=mock_backend):
        events = await run_chat()

    ask_events = [e for e in events if e["event"] == "ask"]
    assert len(ask_events) == 1
    assert ask_events[0]["data"]["question"] == "Which file?"
    done_events = [e for e in events if e["event"] == "done"]
    assert len(done_events) == 1
    assert done_events[0]["data"]["response"] == "Done!"


import inspect


def test_chat_session_accepts_browser_port():
    sig = inspect.signature(chat_session)
    assert "browser_port" in sig.parameters
    assert sig.parameters["browser_port"].default is None


# ─── list_sessions ordering + last_active derivation (bugfix) ────────────────
import json as _json_t
import engine as _eng_t


def _write_session(d, owner_dir, fname, obj):
    (d / fname).write_text(_json_t.dumps(obj), encoding="utf-8")


def test_list_sessions_sorted_by_activity_not_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(_eng_t, "SESSIONS_DIR", str(tmp_path))
    # OLD-schema session, id sorts FIRST in reverse-alpha but is LEAST recent.
    # Has last_active field, history msgs have NO timestamps.
    _write_session(tmp_path, "local", "local_zzz.json", {
        "id": "zzz", "backend": "x", "model": "abuddi-deepseek",
        "created_at": "2026-06-07T22:01:00+00:00",
        "last_active": "2026-06-07T22:05:00+00:00",
        "history": [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"}],
    })
    # NEW-schema session, id sorts LAST in reverse-alpha but is MOST recent.
    # No last_active field; freshness only in last history timestamp.
    _write_session(tmp_path, "local", "local_aaa.json", {
        "id": "aaa", "backend": "x", "model": None,
        "created_at": "2026-06-09T12:00:00+00:00",
        "history": [{"role": "user", "content": "hi", "timestamp": "2026-06-09T12:00:00+00:00"},
                    {"role": "assistant", "content": "yo", "timestamp": "2026-06-09T15:30:00+00:00"}],
    })
    out = _eng_t.list_sessions(owner="local")
    ids = [s["id"] for s in out]
    # Most-recently-active first — NOT reverse-filename order (which would be zzz, aaa).
    assert ids == ["aaa", "zzz"], f"expected activity order, got {ids}"
    # last_active is derived and surfaced for both schemas.
    assert out[0]["last_active"] == "2026-06-09T15:30:00+00:00"
    assert out[1]["last_active"] == "2026-06-07T22:05:00+00:00"


# ─── _generate_and_store_title ────────────────────────────────────────────────
import session_title as _st_mod


def _make_async_return(value):
    async def _f(*args, **kwargs):
        return value
    return _f


def test_generate_and_store_title_persists(tmp_path, monkeypatch):
    import asyncio
    path = tmp_path / "local_s1.json"
    session = {"id": "s1", "summary": "",
               "history": [{"role": "user", "content": "count the APIs"},
                           {"role": "assistant", "content": "there are 26"}]}
    path.write_text(_json_t.dumps(session), encoding="utf-8")
    monkeypatch.setattr(_st_mod, "generate_title", _make_async_return("API count"))
    out = asyncio.run(_eng_t._generate_and_store_title(session, str(path)))
    assert out == "API count"
    assert session["summary"] == "API count"
    on_disk = _json_t.loads(path.read_text(encoding="utf-8"))
    assert on_disk["summary"] == "API count"


def test_generate_and_store_title_skips_when_summary_exists(tmp_path, monkeypatch):
    import asyncio
    session = {"id": "s2", "summary": "Already",
               "history": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "a"}]}
    monkeypatch.setattr(_st_mod, "generate_title", _make_async_return("X"))
    out = asyncio.run(_eng_t._generate_and_store_title(session, str(tmp_path / "x.json")))
    assert out is None
    assert session["summary"] == "Already"


def test_list_sessions_summary_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(_eng_t, "SESSIONS_DIR", str(tmp_path))
    (tmp_path / "local_a.json").write_text(_json_t.dumps({
        "id": "a", "created_at": "2026-06-09T10:00:00+00:00", "summary": "Stored Title",
        "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
    }), encoding="utf-8")
    (tmp_path / "local_b.json").write_text(_json_t.dumps({
        "id": "b", "created_at": "2026-06-09T11:00:00+00:00",
        "history": [{"role": "user", "content": "list the APIs please"},
                    {"role": "assistant", "content": "ok"}],
    }), encoding="utf-8")
    out = {s["id"]: s for s in _eng_t.list_sessions(owner="local")}
    assert out["a"]["summary"] == "Stored Title"
    assert out["a"]["summary_generated"] is True
    assert out["b"]["summary"] == "list the APIs please"
    assert out["b"]["summary_generated"] is False


def test_stream_session_summaries(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setattr(_eng_t, "SESSIONS_DIR", str(tmp_path))
    (tmp_path / "local_u1.json").write_text(_json_t.dumps({
        "id": "u1", "history": [{"role": "user", "content": "alpha"},
                                {"role": "assistant", "content": "a"}]}), encoding="utf-8")
    (tmp_path / "local_u2.json").write_text(_json_t.dumps({
        "id": "u2", "history": [{"role": "user", "content": "beta"},
                                {"role": "assistant", "content": "b"}]}), encoding="utf-8")
    (tmp_path / "local_t.json").write_text(_json_t.dumps({
        "id": "t", "summary": "Done", "history": [{"role": "user", "content": "q"},
                                {"role": "assistant", "content": "a"}]}), encoding="utf-8")
    (tmp_path / "local_s.json").write_text(_json_t.dumps({
        "id": "s", "history": [{"role": "user", "content": "solo"}]}), encoding="utf-8")

    async def fake_generate(first_user, first_assistant):
        return None if first_user == "beta" else f"Title for {first_user}"
    monkeypatch.setattr(_st_mod, "generate_title", fake_generate)

    async def collect():
        return [ev async for ev in _eng_t.stream_session_summaries(owner="local")]
    events = asyncio.run(collect())

    # u1: LLM title. u2: LLM failed -> heuristic title from the first user
    # message is persisted, so it is never re-sent to the LLM on every launch.
    # t (already titled) and s (no assistant reply yet) are skipped.
    by_id = {e["session_id"]: e["text"] for e in events}
    assert by_id == {"u1": "Title for alpha", "u2": "beta"}
    assert _json_t.loads((tmp_path / "local_u1.json").read_text(encoding="utf-8"))["summary"] == "Title for alpha"
    assert _json_t.loads((tmp_path / "local_u2.json").read_text(encoding="utf-8"))["summary"] == "beta"
    assert _json_t.loads((tmp_path / "local_t.json").read_text(encoding="utf-8"))["summary"] == "Done"
    assert "summary" not in _json_t.loads((tmp_path / "local_s.json").read_text(encoding="utf-8"))
