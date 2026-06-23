import json
import os
import pytest
import agent_orchestrator as ao


@pytest.fixture
def agents_dir(tmp_path, monkeypatch):
    d = tmp_path / "agents"
    d.mkdir()
    monkeypatch.setattr(ao, "AGENTS_DIR", str(d))
    ao.reload_agents()
    return d


def test_slugify():
    assert ao.slugify("My Cool Agent") == "my-cool-agent"
    assert ao.slugify("  Spaces  &  Punct!! ") == "spaces-punct"
    assert ao.slugify("UPPER_Case") == "upper-case"
    assert ao.slugify("!!!") == ""


def test_validate_requires_fields():
    assert ao.validate_agent_spec({"name": "A", "description": "d", "systemPrompt": "p"}) is None
    assert ao.validate_agent_spec({"description": "d", "systemPrompt": "p"}) is not None  # missing name
    assert ao.validate_agent_spec({"name": " ", "description": "d", "systemPrompt": "p"}) is not None  # blank
    assert ao.validate_agent_spec({"name": "A", "description": "d", "systemPrompt": "p",
                                   "expertise": "notalist"}) is not None  # wrong type


def test_create_writes_file_and_registers(agents_dir):
    agent = ao.create_agent({"name": "Data Wrangler", "description": "wrangles data",
                             "systemPrompt": "You wrangle data."})
    assert agent["id"] == "data-wrangler"
    assert (agents_dir / "data-wrangler.json").exists()
    assert "data-wrangler" in ao.get_agents()
    assert agent["outputFormat"] == "markdown"  # default applied
    on_disk = json.loads((agents_dir / "data-wrangler.json").read_text(encoding="utf-8"))
    assert "_file" not in on_disk  # internal keys not persisted


def test_create_collision_raises(agents_dir):
    ao.create_agent({"name": "Dup", "description": "d", "systemPrompt": "p"})
    with pytest.raises(FileExistsError):
        ao.create_agent({"name": "Dup", "description": "d2", "systemPrompt": "p2"})


def test_create_invalid_raises(agents_dir):
    with pytest.raises(ValueError):
        ao.create_agent({"name": "", "description": "d", "systemPrompt": "p"})


def test_update_user_agent(agents_dir):
    ao.create_agent({"name": "Editable", "description": "old", "systemPrompt": "p"})
    updated = ao.update_agent("editable", {"name": "Editable", "description": "new",
                                           "systemPrompt": "p2"})
    assert updated["description"] == "new"
    assert updated["id"] == "editable"  # id immutable


def test_update_builtin_forbidden(agents_dir):
    with pytest.raises(PermissionError):
        ao.update_agent("sub-ic", {"name": "x", "description": "d", "systemPrompt": "p"})


def test_update_missing_raises(agents_dir):
    with pytest.raises(KeyError):
        ao.update_agent("ghost", {"name": "x", "description": "d", "systemPrompt": "p"})


def test_delete_user_agent(agents_dir):
    ao.create_agent({"name": "Temp", "description": "d", "systemPrompt": "p"})
    ao.delete_agent("temp")
    assert "temp" not in ao.get_agents()
    assert not (agents_dir / "temp.json").exists()


def test_delete_builtin_forbidden(agents_dir):
    with pytest.raises(PermissionError):
        ao.delete_agent("product-maestro")


def test_delete_missing_raises(agents_dir):
    with pytest.raises(KeyError):
        ao.delete_agent("ghost")
