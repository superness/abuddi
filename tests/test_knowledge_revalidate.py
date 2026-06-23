import pytest
import tools
import curator as _curator
import knowledge as _knowledge
import brain_worms as _bw
import engine


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setattr(_bw, "_curator_engine", object())  # non-None engine
    monkeypatch.setattr(_knowledge, "_load",
                        lambda: {"facts": {"alpha": "alpha is true"}, "learnings": [], "questions": []})

    async def fake_one(topic, fact_text, engine):
        return {"topic": topic, "verdict": "VERIFIED", "evidence": "checked ok"}

    async def fake_all(engine):
        return [{"topic": "alpha", "verdict": "STALE", "evidence": "gone"}]

    monkeypatch.setattr(_curator, "_revalidate_one_fact", fake_one)
    monkeypatch.setattr(_curator, "revalidate_all_facts", fake_all)


def test_tool_registered_and_old_tools_gone():
    assert "knowledge_revalidate" in tools.TOOLS
    assert "curator_revalidate" not in tools.TOOLS
    for name in ("brainworms_status", "brainworms_sightings", "brainworms_burrow", "brainworms_configure"):
        assert name not in tools.TOOLS
    schema_names = [s["function"]["name"] for s in tools.TOOL_SCHEMAS]
    assert "knowledge_revalidate" in schema_names
    assert "curator_revalidate" not in schema_names
    assert not any(n.startswith("brainworms_") for n in schema_names)


def test_single_fact_revalidation(wired):
    out = tools.knowledge_revalidate("alpha")
    assert "VERIFIED" in out and "alpha" in out


def test_missing_fact(wired):
    out = tools.knowledge_revalidate("ghost")
    assert out.lower().startswith("error") and "ghost" in out


def test_sweep_when_no_topic(wired):
    out = tools.knowledge_revalidate()
    assert "STALE" in out and "alpha" in out


def test_engine_unavailable(monkeypatch):
    monkeypatch.setattr(_bw, "_curator_engine", None)
    out = tools.knowledge_revalidate("alpha")
    assert out.lower().startswith("error")


def test_prompt_mentions_revalidate():
    assert "knowledge_revalidate" in engine.build_system_prompt()
