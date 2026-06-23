"""Tests for engine._summary_scan_targets — the title-backfill scan that runs on
every app open. It must NOT parse full session bodies for sessions that already
have a title (the perf bug behind slow app loads), and must still pick up
sessions that genuinely need a title."""
import json
import os
import pytest
import engine


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    os.makedirs(tmp_path / ".meta", exist_ok=True)
    return tmp_path


def _write(sessions_dir, name, body, meta):
    """Write a session file and a FRESH sidecar (written after, so mtime >= body)."""
    p = sessions_dir / f"local_{name}.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    (sessions_dir / ".meta" / f"local_{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return p


def test_titled_session_skipped_without_reading_body(sessions_dir):
    # Sidecar says it already has a title; the body is deliberately UNPARSEABLE.
    # If the scan reads the body it would error/behave differently — being
    # skipped cleanly proves the body was never opened.
    p = sessions_dir / "local_titled.json"
    p.write_text("{ this is not valid json at all", encoding="utf-8")
    (sessions_dir / ".meta" / "local_titled.json").write_text(
        json.dumps({"id": "titled", "summary_generated": True, "message_count": 8}),
        encoding="utf-8",
    )
    targets = engine._summary_scan_targets("local")
    assert all(t[0] != str(p) for t in targets), "titled session must be skipped"


def test_short_session_skipped(sessions_dir):
    _write(sessions_dir, "short",
           body={"id": "short", "history": [{"role": "user", "content": "hi"}]},
           meta={"id": "short", "summary_generated": False, "message_count": 1})
    targets = engine._summary_scan_targets("local")
    assert all(t[1].get("id") != "short" for t in targets)


def test_untitled_session_is_a_target(sessions_dir):
    _write(
        sessions_dir, "needs",
        body={"id": "needs", "history": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]},
        meta={"id": "needs", "summary_generated": False, "message_count": 2},
    )
    targets = engine._summary_scan_targets("local")
    assert any(t[1].get("id") == "needs" for t in targets), "untitled session must be a target"


def test_stale_sidecar_falls_back_to_body(sessions_dir):
    # Missing sidecar -> must parse the body, confirm need, and self-heal sidecar.
    p = sessions_dir / "local_nostale.json"
    p.write_text(json.dumps({"id": "nostale", "history": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}),
        encoding="utf-8")
    targets = engine._summary_scan_targets("local")
    assert any(t[1].get("id") == "nostale" for t in targets)
    assert (sessions_dir / ".meta" / "local_nostale.json").exists(), "sidecar self-healed"
