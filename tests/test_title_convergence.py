"""When LLM title generation fails, _generate_and_store_title must still persist
a (heuristic) summary so the session is not re-attempted on every app open.
This is what stops the perpetual title-backfill load."""
import asyncio
import json
import os
import pytest
import engine
import session_title as _title


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    os.makedirs(tmp_path / ".meta", exist_ok=True)
    return tmp_path


def test_failed_llm_title_persists_heuristic(sessions_dir, monkeypatch):
    # Simulate the LLM title call always failing (returns None).
    async def _fail(*a, **k):
        return None
    monkeypatch.setattr(_title, "generate_title", _fail)

    path = sessions_dir / "local_x.json"
    session = {"id": "x", "history": [
        {"role": "user", "content": "Refactor the auth module please"},
        {"role": "assistant", "content": "Sure, starting now."},
    ]}
    path.write_text(json.dumps(session), encoding="utf-8")

    title = asyncio.run(engine._generate_and_store_title(session, str(path)))
    assert title, "must persist a fallback title even when the LLM fails"

    # Persisted to disk, so a rescan no longer treats it as needing a title.
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk.get("summary"), "summary must be written to the session file"
    assert not _title._needs_title(on_disk), "session must no longer need a title"


def test_no_user_message_still_returns_none(sessions_dir, monkeypatch):
    async def _fail(*a, **k):
        return None
    monkeypatch.setattr(_title, "generate_title", _fail)
    # No user message -> nothing to title -> None (and nothing stored).
    session = {"id": "y", "history": [{"role": "assistant", "content": "hi"}]}
    title = asyncio.run(engine._generate_and_store_title(session, str(sessions_dir / "local_y.json")))
    assert title is None
