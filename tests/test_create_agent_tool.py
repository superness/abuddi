import pytest
import agent_orchestrator as ao
import tools


@pytest.fixture
def agents_dir(tmp_path, monkeypatch):
    d = tmp_path / "agents"
    d.mkdir()
    monkeypatch.setattr(ao, "AGENTS_DIR", str(d))
    ao.reload_agents()
    return d


def test_tool_registered():
    assert "create_agent" in tools.TOOLS
    names = [s["function"]["name"] for s in tools.TOOL_SCHEMAS]
    assert "create_agent" in names


def test_create_agent_tool_creates(agents_dir):
    out = tools.create_agent(name="Tool Maker", description="makes things",
                             systemPrompt="You make things.")
    assert "tool-maker" in out
    assert "tool-maker" in ao.get_agents()


def test_create_agent_tool_reports_error(agents_dir):
    out = tools.create_agent(name="", description="d", systemPrompt="p")
    assert out.lower().startswith("error")
