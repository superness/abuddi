import pytest
from engine import create_session


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


def test_create_session_defaults_depth_zero(sessions_dir):
    session = create_session()
    assert session["delegation_depth"] == 0


def test_create_session_stores_explicit_depth(sessions_dir):
    session = create_session(delegation_depth=2)
    assert session["delegation_depth"] == 2
