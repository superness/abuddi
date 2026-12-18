import pytest
from unittest.mock import patch

import context_manager as cm


# Production budgets are sized for a ~1M-token model (MAX_CONTEXT_TOKENS
# default 750k, COMPACT_TARGET_TOKENS 600k). The fixtures below build ~40k-token
# histories, so shrink both budgets (keeping TARGET < MAX hysteresis) so those
# histories really are over budget and exercise Stages B/C. safety's copy is
# patched too because prune_history/_estimate_tokens read it there.
TEST_MAX_CONTEXT_TOKENS = 30000
TEST_COMPACT_TARGET_TOKENS = 24000


@pytest.fixture(autouse=True)
def _small_budget_and_isolated_kb(monkeypatch, tmp_path):
    import safety
    import knowledge
    monkeypatch.setattr(safety, "MAX_CONTEXT_TOKENS", TEST_MAX_CONTEXT_TOKENS)
    monkeypatch.setattr(cm, "MAX_CONTEXT_TOKENS", TEST_MAX_CONTEXT_TOKENS)
    monkeypatch.setattr(cm, "COMPACT_TARGET_TOKENS", TEST_COMPACT_TARGET_TOKENS)
    # Stage C writes learnings via knowledge.record_learning; never let a test
    # touch the real knowledge.json in DATA_DIR.
    monkeypatch.setattr(knowledge, "KNOWLEDGE_FILE", str(tmp_path / "knowledge.json"))


def test_render_summary_message_is_marked():
    msg = cm._render_summary_message("did some work")
    assert msg["role"] == "system"
    assert "did some work" in msg["content"]
    assert msg[cm._COMPACT_MARK] is True


def test_stub_old_tool_results_stubs_bulky_old_tool():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "X" * 5000},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "ok"},
    ]
    # recency window is 6, so add filler so the bulky tool msg is OUTSIDE it
    history += [{"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "u3"},
                {"role": "assistant", "content": "a3"}]
    stubbed = cm._stub_old_tool_results(history)
    assert stubbed == 1
    assert history[2]["content"].startswith("[tool result elided")
    assert history[2]["tool_call_id"] == "c1"  # pairing preserved


def test_stub_skips_small_and_recent_tool_results():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "c1", "content": "tiny"},   # too small
        {"role": "tool", "tool_call_id": "c2", "content": "Y" * 5000},  # in recency
    ]
    stubbed = cm._stub_old_tool_results(history)
    assert stubbed == 0
    assert history[2]["content"] == "Y" * 5000


def test_parse_summary_plain_json():
    raw = '{"summary": "we fixed the bug", "facts": ["port is 8000", ""]}'
    out = cm._parse_summary_response(raw)
    assert out["summary"] == "we fixed the bug"
    assert out["facts"] == ["port is 8000"]  # blank fact dropped


def test_parse_summary_strips_code_fence():
    raw = '```json\n{"summary": "did work", "facts": []}\n```'
    out = cm._parse_summary_response(raw)
    assert out["summary"] == "did work"
    assert out["facts"] == []


def test_parse_summary_rejects_missing_summary():
    assert cm._parse_summary_response('{"facts": ["x"]}') is None
    assert cm._parse_summary_response("not json") is None
    assert cm._parse_summary_response('{"summary": ""}') is None


def _big_history(n_pairs=40, fill=2000):
    """Build a history well over MAX_CONTEXT_TOKENS with no bulky tool msgs."""
    h = [{"role": "system", "content": "sys"}]
    for i in range(n_pairs):
        h.append({"role": "user", "content": f"u{i} " + "x" * fill})
        h.append({"role": "assistant", "content": f"a{i} " + "y" * fill})
    return h


async def _fake_summarize(text):
    return {"summary": "rolled up earlier turns", "facts": ["fact-one", "fact-two"]}


@pytest.mark.asyncio
async def test_compact_noop_under_budget():
    session = {"history": [{"role": "system", "content": "sys"},
                           {"role": "user", "content": "hi"}]}
    changed = await cm.compact_session(session, "local", summarize=_fake_summarize)
    assert changed is False


@pytest.mark.asyncio
async def test_stage_a_alone_when_one_huge_tool_result():
    from safety import MAX_CONTEXT_TOKENS
    history = [{"role": "system", "content": "sys"},
               {"role": "user", "content": "read it"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "c1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c1",
                "content": "Z" * (MAX_CONTEXT_TOKENS * 4 + 10)}]
    history += [{"role": "user", "content": f"q{i}"} for i in range(6)]  # recency filler
    calls = []

    async def spy(text):
        calls.append(text)
        return {"summary": "s", "facts": []}

    session = {"history": history}
    changed = await cm.compact_session(session, "local", summarize=spy)
    assert changed is True
    assert calls == []  # Stage A was enough; no summary call
    assert session["history"][3]["content"].startswith("[tool result elided")


@pytest.mark.asyncio
async def test_stage_b_folds_prefix_into_marked_message():
    session = {"history": _big_history()}
    changed = await cm.compact_session(session, "local", summarize=_fake_summarize)
    h = session["history"]
    assert changed is True
    assert h[0]["role"] == "system" and not h[0].get(cm._COMPACT_MARK)
    assert h[1].get(cm._COMPACT_MARK) is True
    assert "rolled up earlier turns" in h[1]["content"]
    assert session["compaction_summary"] == "rolled up earlier turns"
    # recency window preserved verbatim at the tail
    assert h[-1]["content"].startswith("a39")


@pytest.mark.asyncio
async def test_refold_replaces_not_duplicates_marked_message():
    session = {"history": _big_history()}
    await cm.compact_session(session, "local", summarize=_fake_summarize)
    # grow it again and recompact
    session["history"] += _big_history()[1:]
    await cm.compact_session(session, "local", summarize=_fake_summarize)
    marked = [m for m in session["history"] if m.get(cm._COMPACT_MARK)]
    assert len(marked) == 1


@pytest.mark.asyncio
async def test_fallback_drops_prefix_when_summary_fails():
    session = {"history": _big_history()}

    async def failing(text):
        return None

    changed = await cm.compact_session(session, "local", summarize=failing)
    assert changed is True
    assert not any(m.get(cm._COMPACT_MARK) for m in session["history"])
    assert "compaction_summary" not in session  # nothing stored on failure
    assert cm._estimate_tokens(session["history"]) < cm.MAX_CONTEXT_TOKENS


@pytest.mark.asyncio
async def test_fallback_clears_stale_summary_on_refold():
    session = {"history": _big_history()}
    await cm.compact_session(session, "local", summarize=_fake_summarize)
    assert session["compaction_summary"] == "rolled up earlier turns"
    session["history"] += _big_history()[1:]  # grow it again

    async def failing(text):
        return None

    await cm.compact_session(session, "local", summarize=failing)
    assert "compaction_summary" not in session
    assert not any(m.get(cm._COMPACT_MARK) for m in session["history"])


@pytest.mark.asyncio
async def test_stage_c_records_facts_as_learnings():
    session = {"history": _big_history()}
    with patch("context_manager._knowledge.record_learning") as rec:
        await cm.compact_session(session, "local", summarize=_fake_summarize)
    recorded = [c.args[0] for c in rec.call_args_list]
    assert recorded == ["fact-one", "fact-two"]


@pytest.mark.asyncio
async def test_stage_c_failure_does_not_break_compaction():
    session = {"history": _big_history()}
    with patch("context_manager._knowledge.record_learning",
               side_effect=RuntimeError("kb down")):
        changed = await cm.compact_session(session, "local", summarize=_fake_summarize)
    assert changed is True
    assert session["compaction_summary"] == "rolled up earlier turns"


@pytest.mark.asyncio
async def test_orphan_tool_result_sanitized_after_eviction():
    # Build an over-budget history where an assistant tool_calls turn lands in
    # the evicted prefix but its tool result lands in the recency window.
    fill = 2000
    h = [{"role": "system", "content": "sys"}]
    for i in range(40):
        h.append({"role": "user", "content": f"u{i} " + "x" * fill})
        h.append({"role": "assistant", "content": f"a{i} " + "y" * fill})
    h.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "cZ", "type": "function",
         "function": {"name": "read_file", "arguments": "{}"}}]})
    h.append({"role": "tool", "tool_call_id": "cZ", "content": "result data"})
    for i in range(5):
        h.append({"role": "user", "content": f"q{i}"})
    session = {"history": h}
    await cm.compact_session(session, "local", summarize=_fake_summarize)
    # the tool result whose assistant tool_calls was evicted must be cleaned
    assert not any(m.get("role") == "tool" for m in session["history"])
