import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def make_openai_chunk(content=None, tool_call_deltas=None, reasoning_content=None):
    chunk = MagicMock()
    choice = MagicMock()
    delta = MagicMock()
    delta.content = content
    delta.tool_calls = tool_call_deltas
    delta.reasoning_content = reasoning_content
    choice.delta = delta
    chunk.choices = [choice]
    return chunk


def make_tc_delta(index, id=None, name=None, arguments=None):
    tc = MagicMock()
    tc.index = index
    tc.id = id
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


async def async_iter(items):
    for item in items:
        yield item


@pytest.fixture(autouse=True)
def deepseek_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


async def test_deepseek_yields_tokens():
    from backends.deepseek import DeepSeekBackend
    chunks = [make_openai_chunk("Hello"), make_openai_chunk(" world")]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        events = [e async for e in backend.stream([{"role": "user", "content": "hi"}], [])]
    tokens = [e for e in events if e["type"] == "token"]
    assert tokens[0]["text"] == "Hello"
    assert tokens[1]["text"] == " world"


async def test_deepseek_yields_response_at_end():
    from backends.deepseek import DeepSeekBackend
    chunks = [make_openai_chunk("Hi")]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        events = [e async for e in backend.stream([], [])]
    response = events[-1]
    assert response["type"] == "response"
    assert response["content"] == "Hi"
    assert response["tool_calls"] == []


async def test_deepseek_assembles_tool_call_fragments():
    from backends.deepseek import DeepSeekBackend
    args_str = json.dumps({"path": "."})
    chunks = [
        make_openai_chunk(None, [make_tc_delta(0, id="call_xyz", name="list_directory", arguments="")]),
        make_openai_chunk(None, [make_tc_delta(0, id=None, name=None, arguments=args_str[:5])]),
        make_openai_chunk(None, [make_tc_delta(0, id=None, name=None, arguments=args_str[5:])]),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        events = [e async for e in backend.stream([], [])]
    response = events[-1]
    assert response["type"] == "response"
    assert len(response["tool_calls"]) == 1
    tc = response["tool_calls"][0]
    assert tc["name"] == "list_directory"
    assert tc["args"] == {"path": "."}
    assert tc["id"] == "call_xyz"


async def test_deepseek_missing_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    from backends import deepseek
    import importlib
    importlib.reload(deepseek)
    from backends.deepseek import DeepSeekBackend
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        DeepSeekBackend()


async def test_deepseek_model_constant():
    from backends.deepseek import DeepSeekBackend
    assert DeepSeekBackend.MODEL == "deepseek-v4-flash"


async def test_deepseek_captures_reasoning_content():
    from backends.deepseek import DeepSeekBackend
    chunks = [
        make_openai_chunk(reasoning_content="thinking..."),
        make_openai_chunk("answer"),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        events = [e async for e in backend.stream([], [], {"thinking": True})]
    response = events[-1]
    assert response["reasoning_content"] == "thinking..."


async def test_deepseek_no_reasoning_content_is_none():
    from backends.deepseek import DeepSeekBackend
    chunks = [make_openai_chunk("hi")]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        events = [e async for e in backend.stream([], [])]
    assert events[-1]["reasoning_content"] is None


async def test_deepseek_passes_model_and_thinking_from_config():
    from backends.deepseek import DeepSeekBackend
    chunks = [make_openai_chunk("hi")]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        _ = [e async for e in backend.stream(
            [], [], {"model": "deepseek-v4-pro", "thinking": True, "reasoning_effort": "high"})]
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "deepseek-v4-pro"
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kwargs["reasoning_effort"] == "high"


async def test_deepseek_no_reasoning_effort_when_thinking_off():
    from backends.deepseek import DeepSeekBackend
    chunks = [make_openai_chunk("hi")]
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.deepseek.openai.AsyncOpenAI", return_value=mock_client):
        backend = DeepSeekBackend()
        _ = [e async for e in backend.stream([], [])]
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in kwargs
