import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def make_chunk(content=None, tool_calls=None):
    chunk = MagicMock()
    chunk.message.content = content
    chunk.message.tool_calls = tool_calls or []
    return chunk


def make_ollama_tool_call(name, arguments):
    tc = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments  # dict, as Ollama returns
    return tc


async def async_iter(items):
    for item in items:
        yield item


async def test_ollama_yields_tokens():
    from backends.ollama import OllamaBackend
    chunks = [make_chunk("Hello"), make_chunk(" world")]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        events = [e async for e in backend.stream([{"role": "user", "content": "hi"}], [])]
    tokens = [e for e in events if e["type"] == "token"]
    assert tokens[0]["text"] == "Hello"
    assert tokens[1]["text"] == " world"


async def test_ollama_yields_response_at_end():
    from backends.ollama import OllamaBackend
    chunks = [make_chunk("Hi there")]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        events = [e async for e in backend.stream([{"role": "user", "content": "hi"}], [])]
    response = events[-1]
    assert response["type"] == "response"
    assert response["content"] == "Hi there"
    assert response["tool_calls"] == []


async def test_ollama_normalizes_tool_calls_with_generated_ids():
    from backends.ollama import OllamaBackend
    tc = make_ollama_tool_call("list_directory", {"path": "."})
    chunks = [make_chunk(None, [tc])]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        events = [e async for e in backend.stream([], [])]
    response = events[-1]
    assert response["type"] == "response"
    assert len(response["tool_calls"]) == 1
    tc_out = response["tool_calls"][0]
    assert tc_out["name"] == "list_directory"
    assert tc_out["args"] == {"path": "."}
    assert tc_out["id"].startswith("call_")


async def test_ollama_strips_tool_call_id_from_history():
    from backends.ollama import OllamaBackend
    chunks = [make_chunk("ok")]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_abc", "function": {"name": "f", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "call_abc", "content": "result"},
    ]
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        [e async for e in backend.stream(messages, [])]
    call_args = mock_client.chat.call_args
    sent_messages = call_args.kwargs["messages"]
    tool_msg = next(m for m in sent_messages if m["role"] == "tool")
    assert "tool_call_id" not in tool_msg


async def test_ollama_deserializes_string_arguments_in_history():
    from backends.ollama import OllamaBackend
    chunks = [make_chunk("ok")]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    # Simulate history where engine.py has serialized arguments to a JSON string
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_xyz", "function": {"name": "read_file", "arguments": '{"path": "/tmp/a.txt"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_xyz", "content": "file contents"},
    ]
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        [e async for e in backend.stream(messages, [])]
    call_args = mock_client.chat.call_args
    sent_messages = call_args.kwargs["messages"]
    assistant_msg = next(m for m in sent_messages if m["role"] == "assistant")
    tc = assistant_msg["tool_calls"][0]
    # arguments must be a dict, not a string, for Ollama
    assert isinstance(tc["function"]["arguments"], dict)
    assert tc["function"]["arguments"] == {"path": "/tmp/a.txt"}


async def test_ollama_model_constant():
    from backends.ollama import OllamaBackend
    assert OllamaBackend.MODEL == "qwen2.5:14b"


async def test_ollama_handles_chunk_with_content_and_tool_calls():
    from backends.ollama import OllamaBackend
    tc = make_ollama_tool_call("read_file", {"path": "/tmp/x.txt"})
    chunks = [make_chunk("thinking...", [tc])]
    mock_client = AsyncMock()
    mock_client.chat = AsyncMock(return_value=async_iter(chunks))
    with patch("backends.ollama.ollama.AsyncClient", return_value=mock_client):
        backend = OllamaBackend()
        events = [e async for e in backend.stream([], [])]
    tokens = [e for e in events if e["type"] == "token"]
    assert len(tokens) == 1
    assert tokens[0]["text"] == "thinking..."
    response = events[-1]
    assert response["type"] == "response"
    assert len(response["tool_calls"]) == 1
    assert response["tool_calls"][0]["name"] == "read_file"
