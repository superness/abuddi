"""Deleting a session must also drop its per-conversation memory namespace —
otherwise session_{id} memory accumulates forever after the session is gone."""
import pytest
import engine
import memory as _memory


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    sd = tmp_path / "sessions"
    sd.mkdir()
    (sd / ".meta").mkdir()
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(sd))
    monkeypatch.setattr(_memory, "MEMORY_DIR", str(tmp_path / "mem"))
    return tmp_path


def test_delete_session_drops_its_memory(dirs):
    s = engine.create_session()
    sid = s["id"]
    _memory.set_value("session", f"session_{sid}", "k", "v")
    assert f"session_{sid}" in _memory.list_namespaces("session")["session"]

    engine.delete_session(sid, owner=s["owner"])

    assert f"session_{sid}" not in _memory.list_namespaces("session")["session"]


def test_delete_session_without_memory_is_safe(dirs):
    # No session memory written — delete must not raise.
    s = engine.create_session()
    engine.delete_session(s["id"], owner=s["owner"])  # should not throw
