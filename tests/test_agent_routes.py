import pytest
import agent_orchestrator as ao
import server
from fastapi import HTTPException


@pytest.fixture
def agents_dir(tmp_path, monkeypatch):
    d = tmp_path / "agents"
    d.mkdir()
    monkeypatch.setattr(ao, "AGENTS_DIR", str(d))
    ao.reload_agents()
    return d


def test_create_route_returns_agent(agents_dir):
    out = server.create_agent_route({"name": "Router One", "description": "d", "systemPrompt": "p"})
    assert out["id"] == "router-one"


def test_create_route_invalid_400(agents_dir):
    with pytest.raises(HTTPException) as e:
        server.create_agent_route({"name": "", "description": "d", "systemPrompt": "p"})
    assert e.value.status_code == 400


def test_create_route_collision_409(agents_dir):
    server.create_agent_route({"name": "Dup", "description": "d", "systemPrompt": "p"})
    with pytest.raises(HTTPException) as e:
        server.create_agent_route({"name": "Dup", "description": "d", "systemPrompt": "p"})
    assert e.value.status_code == 409


def test_update_builtin_403(agents_dir):
    with pytest.raises(HTTPException) as e:
        server.update_agent_route("sub-ic", {"name": "x", "description": "d", "systemPrompt": "p"})
    assert e.value.status_code == 403


def test_delete_builtin_403(agents_dir):
    with pytest.raises(HTTPException) as e:
        server.delete_agent_route("product-maestro")
    assert e.value.status_code == 403


def test_delete_missing_404(agents_dir):
    with pytest.raises(HTTPException) as e:
        server.delete_agent_route("ghost")
    assert e.value.status_code == 404


def test_list_marks_builtin(agents_dir):
    server.create_agent_route({"name": "Mine", "description": "d", "systemPrompt": "p"})
    records = {r["id"]: r for r in server.list_agents()}
    assert records["mine"]["builtin"] is False
