import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture(autouse=True)
def deepseek_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


def make_chunk(content=None, reasoning_content=None, tool_call_deltas=None):
    chunk = MagicMock()
    choice = MagicMock()
    delta = MagicMock()
    delta.content = content
    delta.reasoning_content = reasoning_content
    delta.tool_calls = tool_call_deltas
    choice.delta = delta
    chunk.choices = [choice]
    return chunk


async def async_iter(items):
    for item in items:
        yield item


def _triage_response(text):
    """A non-streaming completion response object whose message.content == text."""
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    return resp


async def test_triage_returns_score_and_implement():
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_triage_response("COMPLEXITY_SCORE: 8\nMAESTRO_DECISION: IMPLEMENT"))
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = AbuddiDeepSeekBackend()
        result = await backend._triage([{"role": "user", "content": "rename a var"}])
    assert result["score"] == 8
    assert result["decision"] == "IMPLEMENT"
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "deepseek-v4-flash"
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    # No CODE_WORK line in the response -> not code work.
    assert result["is_code"] is False


async def test_triage_parses_code_work_yes():
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_triage_response(
            "COMPLEXITY_SCORE: 10\nCODE_WORK: YES\nMAESTRO_DECISION: IMPLEMENT"))
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = AbuddiDeepSeekBackend()
        result = await backend._triage([{"role": "user", "content": "fix the bug"}])
    assert result["is_code"] is True


async def test_triage_failure_defaults_to_zero_implement():
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = AbuddiDeepSeekBackend()
        result = await backend._triage([{"role": "user", "content": "x"}])
    assert result["score"] == 0
    assert result["decision"] == "IMPLEMENT"
    assert result["is_code"] is False


async def test_work_pass_uses_pro_for_code_work():
    """Model is computed by triage: code work -> pro. Thinking from score."""
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 14\nCODE_WORK: YES\nMAESTRO_DECISION: IMPLEMENT"),
        async_iter([make_chunk(reasoning_content="hmm"), make_chunk("done")]),
    ])
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        events = [e async for e in backend.stream(
            [{"role": "system", "content": "Session: s1"},
             {"role": "user", "content": "implement a feature"}],
            [])]
    response = events[-1]
    assert response["type"] == "response"
    assert response["reasoning_content"] == "hmm"
    work_kwargs = backend_client.chat.completions.create.call_args_list[1].kwargs
    assert work_kwargs["model"] == "deepseek-v4-pro"
    assert work_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert work_kwargs["reasoning_effort"] == "high"


async def test_work_pass_uses_flash_for_non_code_work():
    """Non-code work stays on flash even at a thinking-eligible score."""
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 14\nCODE_WORK: NO\nMAESTRO_DECISION: IMPLEMENT"),
        async_iter([make_chunk("done")]),
    ])
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        events = [e async for e in backend.stream(
            [{"role": "user", "content": "explain recursion"}], [])]
    work_kwargs = backend_client.chat.completions.create.call_args_list[1].kwargs
    assert work_kwargs["model"] == "deepseek-v4-flash"
    # score 14 still enables thinking — thinking is independent of the model choice
    assert work_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}


async def test_work_pass_aborts_on_stalled_stream(monkeypatch):
    """A stream that opens then goes silent mid-flight aborts the turn (raises)
    instead of hanging until the SDK's ~10min default — so an autonomous arm
    releases its claim rather than wedging."""
    from backends import abuddi_deepseek
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    monkeypatch.setattr(abuddi_deepseek, "STREAM_STALL_TIMEOUT", 0.05)

    closed = {"v": False}

    class StalledStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(10)  # never yields a chunk

        async def close(self):
            closed["v"] = True

    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 8\nCODE_WORK: YES\nMAESTRO_DECISION: IMPLEMENT"),
        StalledStream(),
    ])
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        with pytest.raises(TimeoutError):
            [e async for e in backend.stream(
                [{"role": "user", "content": "do code work"}], [])]
    assert closed["v"] is True  # the stalled stream was closed before aborting


def _tool_call_msg(call_id, name, reasoning=None):
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": name, "arguments": "{}"}}],
    }
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return msg


async def test_work_pass_downgrades_thinking_when_prior_toolcall_lacks_reasoning():
    """Regression: the engine drives the agentic loop by calling stream() once per
    tool-call iteration, and each call re-runs triage — so the thinking decision can
    flip mid-loop. If a later pass enables thinking while an earlier assistant
    tool_calls turn was produced WITHOUT reasoning_content, DeepSeek 400s
    ("reasoning_content ... must be passed back"). The work pass must reconcile to a
    consistent, valid request."""
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 14\nCODE_WORK: NO\nMAESTRO_DECISION: IMPLEMENT"),
        async_iter([make_chunk("answer")]),
    ])
    history = [
        {"role": "system", "content": "Session: s1"},
        {"role": "user", "content": "research stuff"},
        # First tool-call turn carried reasoning, second did not — a mixed loop.
        _tool_call_msg("c1", "knowledge_read", reasoning="prior thoughts"),
        {"role": "tool", "tool_call_id": "c1", "content": "facts"},
        _tool_call_msg("c2", "memory_set"),  # no reasoning_content
        {"role": "tool", "tool_call_id": "c2", "content": "stored"},
    ]
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        [e async for e in backend.stream(history, [])]
    work_kwargs = backend_client.chat.completions.create.call_args_list[1].kwargs
    # Score 14 would normally enable thinking, but a prior tool_calls turn has no
    # reasoning_content -> downgrade to keep the request valid.
    assert work_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in work_kwargs
    # And a non-thinking request must not carry stray reasoning_content.
    assert all("reasoning_content" not in m for m in work_kwargs["messages"])


async def test_work_pass_keeps_thinking_when_all_toolcalls_have_reasoning():
    """When every prior assistant tool_calls turn carries reasoning_content, the
    loop is coherently in thinking mode — keep thinking enabled (and preserve the
    reasoning_content) even if this iteration's triage scored low, so the request
    stays valid and the thinking context is not dropped."""
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 8\nCODE_WORK: NO\nMAESTRO_DECISION: IMPLEMENT"),
        async_iter([make_chunk("answer")]),
    ])
    history = [
        {"role": "system", "content": "Session: s1"},
        {"role": "user", "content": "research stuff"},
        _tool_call_msg("c1", "knowledge_read", reasoning="prior thoughts"),
        {"role": "tool", "tool_call_id": "c1", "content": "facts"},
    ]
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        [e async for e in backend.stream(history, [])]
    work_kwargs = backend_client.chat.completions.create.call_args_list[1].kwargs
    assert work_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert work_kwargs["reasoning_effort"] == "high"
    # Reasoning content on the prior tool-call turn is preserved for the API.
    tool_asst = [m for m in work_kwargs["messages"]
                 if m.get("role") == "assistant" and m.get("tool_calls")]
    assert tool_asst[0]["reasoning_content"] == "prior thoughts"


async def test_work_pass_low_score_no_thinking():
    from backends.abuddi_deepseek import AbuddiDeepSeekBackend
    backend_client = MagicMock()
    backend_client.chat.completions.create = AsyncMock(side_effect=[
        _triage_response("COMPLEXITY_SCORE: 5\nCODE_WORK: NO\nMAESTRO_DECISION: IMPLEMENT"),
        async_iter([make_chunk("quick answer")]),
    ])
    with patch("backends.abuddi_deepseek.openai.AsyncOpenAI", return_value=backend_client):
        backend = AbuddiDeepSeekBackend()
        events = [e async for e in backend.stream(
            [{"role": "user", "content": "hi"}], [])]
    work_kwargs = backend_client.chat.completions.create.call_args_list[1].kwargs
    assert work_kwargs["model"] == "deepseek-v4-flash"
    assert work_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in work_kwargs
    assert events[-1]["content"] == "quick answer"
