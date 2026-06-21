# Pluggable Backends Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hardcoded Ollama dependency with a pluggable backend system supporting Ollama (local) and DeepSeek (cloud API), both with native tool calling, selectable per session.

**Architecture:** A `Backend` Protocol defines a `stream()` async generator interface. `OllamaBackend` and `DeepSeekBackend` each implement it. `engine.py`'s `chat_session` loop becomes backend-agnostic — it reads `session["backend"]`, instantiates the right backend via a registry, and drives the same tool dispatch loop regardless of provider.

**Tech Stack:** Python 3.11+, `ollama>=0.4.0`, `openai>=1.0.0` (pointed at DeepSeek), FastAPI, pytest-asyncio

---

## File Map

| Action | Path | Responsibility |
|---|---|---|
| Create | `backends/__init__.py` | Registry dict + `get_backend()` factory |
| Create | `backends/base.py` | `Backend` Protocol definition |
| Create | `backends/ollama.py` | `OllamaBackend` — wraps `ollama.AsyncClient` |
| Create | `backends/deepseek.py` | `DeepSeekBackend` — wraps `openai.AsyncOpenAI` → `api.deepseek.com` |
| Create | `tests/backends/__init__.py` | empty, makes it a package |
| Create | `tests/backends/test_ollama.py` | OllamaBackend unit tests |
| Create | `tests/backends/test_deepseek.py` | DeepSeekBackend unit tests |
| Create | `tests/backends/test_registry.py` | Registry unit tests |
| Modify | `engine.py` | Use `get_backend()`, canonical history format, remove Ollama import |
| Modify | `server.py` | Add `backend` field to `CreateSessionRequest` |
| Modify | `tests/test_engine.py` | Remove stale `try_parse_text_tool_call` imports; update `chat_session` test |
| Modify | `tests/test_server.py` | Add backend field tests |
| Modify | `requirements.txt` | Add `openai>=1.0.0`, `pytest-asyncio>=0.23.0` |
| Modify | `index.html` | Show backend + model name in `#model-label` |

---

## Task 1: Install dependency and add Backend Protocol

**Files:**
- Modify: `requirements.txt`
- Create: `backends/__init__.py` (stub)
- Create: `backends/base.py`

- [ ] **Step 1: Add openai and pytest-asyncio to requirements.txt**

Replace the contents of `requirements.txt`:
```
ollama>=0.4.0
openai>=1.0.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
fastapi>=0.115.0
uvicorn>=0.30.0
httpx>=0.27.0
ddgs>=0.1.0
```

- [ ] **Step 2: Install the new dependency**

Run:
```
pip install openai>=1.0.0 pytest-asyncio>=0.23.0
```
Expected: installs without error.

- [ ] **Step 3: Add pytest-asyncio config to avoid strict-mode warnings**

Create `pytest.ini` in the project root:
```ini
[pytest]
asyncio_mode = auto
```

- [ ] **Step 4: Create `backends/__init__.py` as a stub**

Create `backends/__init__.py` with empty content (will be filled in Task 4):
```python
```

- [ ] **Step 5: Create `backends/base.py` with the Backend Protocol**

Create `backends/base.py`:
```python
from typing import AsyncIterator, Protocol


class Backend(Protocol):
    MODEL: str

    def stream(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> AsyncIterator[dict]:
        """
        Async generator yielding per-turn events:
          {"type": "token",    "text": str}
          {"type": "response", "content": str, "tool_calls": list[dict]}

        tool_calls items: {"name": str, "args": dict, "id": str}
        """
        ...
```

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pytest.ini backends/__init__.py backends/base.py
git commit -m "feat: add Backend protocol and openai dependency"
```

---

## Task 2: OllamaBackend

**Files:**
- Create: `backends/ollama.py`
- Create: `tests/backends/__init__.py`
- Create: `tests/backends/test_ollama.py`

- [ ] **Step 1: Create `tests/backends/__init__.py`**

Create `tests/backends/__init__.py` with empty content.

- [ ] **Step 2: Write failing tests for OllamaBackend**

Create `tests/backends/test_ollama.py`:
```python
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


async def test_ollama_model_constant():
    from backends.ollama import OllamaBackend
    assert OllamaBackend.MODEL == "qwen2.5:14b"
```

- [ ] **Step 3: Run tests to confirm they fail**

```
pytest tests/backends/test_ollama.py -v
```
Expected: `ImportError` or `ModuleNotFoundError` — `backends.ollama` does not exist yet.

- [ ] **Step 4: Create `backends/ollama.py`**

```python
import uuid
import ollama


MODEL = "qwen2.5:14b"


def _strip_tool_call_ids(messages: list[dict]) -> list[dict]:
    result = []
    for msg in messages:
        if msg.get("role") == "tool" and "tool_call_id" in msg:
            msg = {k: v for k, v in msg.items() if k != "tool_call_id"}
        result.append(msg)
    return result


class OllamaBackend:
    MODEL = MODEL

    async def stream(self, messages: list[dict], tools: list[dict]):
        client = ollama.AsyncClient()
        clean = _strip_tool_call_ids(messages)
        full_content = ""
        raw_tool_calls = []

        async for chunk in await client.chat(
            model=MODEL,
            messages=clean,
            tools=tools,
            options={"num_ctx": 32768},
            stream=True,
        ):
            if chunk.message.content:
                full_content += chunk.message.content
                yield {"type": "token", "text": chunk.message.content}
            if chunk.message.tool_calls:
                raw_tool_calls.extend(chunk.message.tool_calls)

        yield {
            "type": "response",
            "content": full_content,
            "tool_calls": [
                {
                    "name": tc.function.name,
                    "args": tc.function.arguments,
                    "id": f"call_{str(uuid.uuid4())[:8]}",
                }
                for tc in raw_tool_calls
            ],
        }
```

- [ ] **Step 5: Run tests to confirm they pass**

```
pytest tests/backends/test_ollama.py -v
```
Expected: 5 tests PASSED.

- [ ] **Step 6: Commit**

```bash
git add backends/ollama.py tests/backends/__init__.py tests/backends/test_ollama.py
git commit -m "feat: add OllamaBackend with normalized tool call streaming"
```

---

## Task 3: DeepSeekBackend

**Files:**
- Create: `backends/deepseek.py`
- Create: `tests/backends/test_deepseek.py`

- [ ] **Step 1: Write failing tests for DeepSeekBackend**

Create `tests/backends/test_deepseek.py`:
```python
import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def make_openai_chunk(content=None, tool_call_deltas=None):
    chunk = MagicMock()
    choice = MagicMock()
    delta = MagicMock()
    delta.content = content
    delta.tool_calls = tool_call_deltas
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
    assert DeepSeekBackend.MODEL == "deepseek-chat"
```

- [ ] **Step 2: Run tests to confirm they fail**

```
pytest tests/backends/test_deepseek.py -v
```
Expected: `ImportError` — `backends.deepseek` does not exist yet.

- [ ] **Step 3: Create `backends/deepseek.py`**

```python
import json
import os
import openai


MODEL = "deepseek-chat"


class DeepSeekBackend:
    MODEL = MODEL

    def __init__(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY environment variable is not set. "
                "Set it to your DeepSeek API key before using the deepseek backend."
            )
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )

    async def stream(self, messages: list[dict], tools: list[dict]):
        full_content = ""
        tool_calls_map: dict[int, dict] = {}

        raw_stream = await self._client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools if tools else openai.NOT_GIVEN,
            stream=True,
        )

        async for chunk in raw_stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            if delta.content:
                full_content += delta.content
                yield {"type": "token", "text": delta.content}

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"id": "", "name": "", "args": ""}
                    if tc_delta.id:
                        tool_calls_map[idx]["id"] = tc_delta.id
                    if tc_delta.function.name:
                        tool_calls_map[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_map[idx]["args"] += tc_delta.function.arguments

        normalized = []
        for tc in tool_calls_map.values():
            try:
                args = json.loads(tc["args"]) if tc["args"] else {}
            except json.JSONDecodeError:
                args = {}
            normalized.append({"name": tc["name"], "args": args, "id": tc["id"]})

        yield {"type": "response", "content": full_content, "tool_calls": normalized}
```

- [ ] **Step 4: Run tests to confirm they pass**

```
pytest tests/backends/test_deepseek.py -v
```
Expected: 5 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add backends/deepseek.py tests/backends/test_deepseek.py
git commit -m "feat: add DeepSeekBackend with tool call fragment assembly"
```

---

## Task 4: Backend Registry

**Files:**
- Modify: `backends/__init__.py`
- Create: `tests/backends/test_registry.py`

- [ ] **Step 1: Write failing tests for the registry**

Create `tests/backends/test_registry.py`:
```python
import pytest
import os


@pytest.fixture(autouse=True)
def deepseek_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


def test_get_backend_ollama():
    from backends import get_backend
    from backends.ollama import OllamaBackend
    backend = get_backend("ollama")
    assert isinstance(backend, OllamaBackend)


def test_get_backend_deepseek():
    from backends import get_backend
    from backends.deepseek import DeepSeekBackend
    backend = get_backend("deepseek")
    assert isinstance(backend, DeepSeekBackend)


def test_get_backend_unknown_raises():
    from backends import get_backend
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("anthropic")


def test_backends_dict_has_both():
    from backends import BACKENDS
    assert "ollama" in BACKENDS
    assert "deepseek" in BACKENDS


def test_backends_expose_model():
    from backends import BACKENDS
    for name, cls in BACKENDS.items():
        assert hasattr(cls, "MODEL"), f"{name} backend missing MODEL"
```

- [ ] **Step 2: Run tests to confirm they fail**

```
pytest tests/backends/test_registry.py -v
```
Expected: `ImportError` — `get_backend` not defined in `backends/__init__.py` yet.

- [ ] **Step 3: Fill in `backends/__init__.py`**

```python
from .base import Backend
from .ollama import OllamaBackend
from .deepseek import DeepSeekBackend

BACKENDS: dict[str, type] = {
    "ollama": OllamaBackend,
    "deepseek": DeepSeekBackend,
}


def get_backend(name: str) -> Backend:
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown backend: {name!r}. Available: {sorted(BACKENDS)}"
        )
    return cls()
```

- [ ] **Step 4: Run tests to confirm they pass**

```
pytest tests/backends/ -v
```
Expected: all 15 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add backends/__init__.py tests/backends/test_registry.py
git commit -m "feat: add backend registry with get_backend() factory"
```

---

## Task 5: Refactor `engine.py`

**Files:**
- Modify: `engine.py`
- Modify: `tests/test_engine.py`

- [ ] **Step 1: Update `tests/test_engine.py` — remove stale imports and update chat_session test**

Replace the full contents of `tests/test_engine.py`:
```python
import json
import pytest
import asyncio
from engine import (
    create_session, get_session, list_sessions, delete_session,
    build_system_prompt, chat_session,
)


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


def test_create_session_writes_file(sessions_dir):
    session = create_session()
    assert "id" in session
    assert (sessions_dir / f"{session['id']}.json").exists()


def test_create_session_has_system_message(sessions_dir):
    session = create_session()
    data = json.loads((sessions_dir / f"{session['id']}.json").read_text())
    assert data["history"][0]["role"] == "system"


def test_create_session_returns_metadata_not_history(sessions_dir):
    session = create_session()
    assert "history" not in session
    assert "id" in session
    assert "created_at" in session


def test_create_session_stores_backend(sessions_dir):
    session = create_session(backend="ollama")
    data = json.loads((sessions_dir / f"{session['id']}.json").read_text())
    assert data["backend"] == "ollama"


def test_create_session_unknown_backend_raises(sessions_dir):
    with pytest.raises(ValueError, match="Unknown backend"):
        create_session(backend="nonexistent")


def test_get_session_loads_from_disk(sessions_dir):
    created = create_session()
    loaded = get_session(created["id"])
    assert loaded["id"] == created["id"]
    assert "history" in loaded


def test_get_session_raises_for_missing(sessions_dir):
    with pytest.raises(FileNotFoundError):
        get_session("nonexistent")


def test_list_sessions_returns_metadata(sessions_dir):
    create_session()
    create_session()
    sessions = list_sessions()
    assert len(sessions) == 2
    for s in sessions:
        assert "id" in s
        assert "message_count" in s
        assert "history" not in s


def test_list_sessions_sorted_by_last_active(sessions_dir):
    s1 = create_session()
    s2 = create_session()
    sessions = list_sessions()
    ids = [s["id"] for s in sessions]
    assert s2["id"] == ids[0]


def test_delete_session_removes_file(sessions_dir):
    session = create_session()
    delete_session(session["id"])
    assert not (sessions_dir / f"{session['id']}.json").exists()


def test_delete_session_raises_for_missing(sessions_dir):
    with pytest.raises(FileNotFoundError):
        delete_session("nonexistent")


def test_build_system_prompt_contains_cwd():
    prompt = build_system_prompt()
    import os
    assert os.getcwd().replace("\\", "/") in prompt


async def test_chat_session_yields_done_event(sessions_dir):
    from unittest.mock import MagicMock, patch

    session = create_session()

    async def mock_stream(messages, tools):
        yield {"type": "token", "text": "Hello there!"}
        yield {"type": "response", "content": "Hello there!", "tool_calls": []}

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream
    mock_backend.MODEL = "mock-model"

    with patch("engine.get_backend", return_value=mock_backend):
        events = [e async for e in chat_session(session["id"], "hi")]

    assert events[-1]["event"] == "done"
    assert events[-1]["data"]["full_response"] == "Hello there!"


async def test_chat_session_dispatches_tool_call(sessions_dir):
    from unittest.mock import MagicMock, patch

    session = create_session()

    call_count = 0

    async def mock_stream(messages, tools):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield {"type": "response", "content": "", "tool_calls": [
                {"name": "list_directory", "args": {"path": "."}, "id": "call_t1"}
            ]}
        else:
            yield {"type": "token", "text": "Done"}
            yield {"type": "response", "content": "Done", "tool_calls": []}

    mock_backend = MagicMock()
    mock_backend.stream = mock_stream
    mock_backend.MODEL = "mock-model"

    with patch("engine.get_backend", return_value=mock_backend), \
         patch("engine.safe_dispatch", return_value="[file] engine.py"):
        events = [e async for e in chat_session(session["id"], "look around")]

    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["data"]["name"] == "list_directory"

    done_events = [e for e in events if e["event"] == "done"]
    assert done_events[-1]["data"]["full_response"] == "Done"
```

- [ ] **Step 2: Run the updated tests to confirm they fail for the right reason**

```
pytest tests/test_engine.py -v
```
Expected: the two new `asyncio` tests fail with `AttributeError` or `ImportError` because `engine.py` still imports `ollama` and has no `get_backend` call. Old tests should still pass.

- [ ] **Step 3: Rewrite `engine.py`**

Replace the full contents of `engine.py`:
```python
import asyncio
import json as _json
import os
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator

from backends import BACKENDS, get_backend
from safety import prune_history, safe_dispatch
from tools import TOOL_SCHEMAS

SESSIONS_DIR = "sessions"

os.makedirs(SESSIONS_DIR, exist_ok=True)

_ask_queues: dict[str, asyncio.Queue] = {}

TOOLS = TOOL_SCHEMAS + [
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a clarifying question and wait for their answer. "
                "Always call this before run_command to confirm the exact command."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to ask the user"},
                },
                "required": ["question"],
            },
        },
    },
]


def build_system_prompt() -> str:
    cwd = os.getcwd().replace("\\", "/")
    return (
        f"You are a helpful AI assistant. The current working directory is: {cwd}.\n\n"
        f"You have tools available. Use them when the user asks you to act on files, "
        f"directories, or commands. For conversation, greetings, and explanations respond "
        f"in plain text.\n\n"
        f"Rules:\n"
        f"  - 'look around', 'explore', 'check', 'investigate' → use list_directory then read_file as needed.\n"
        f"  - Before run_command → always call ask_user first to confirm.\n"
        f"  - Use full absolute paths based on {cwd} for all file operations."
    )


def _session_path(session_id: str) -> str:
    return os.path.join(SESSIONS_DIR, f"{session_id}.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load(session_id: str) -> dict:
    path = _session_path(session_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Session {session_id} not found")
    with open(path, encoding="utf-8") as f:
        return _json.load(f)


def _save(session: dict) -> None:
    session["last_active"] = _now()
    with open(_session_path(session["id"]), "w", encoding="utf-8") as f:
        _json.dump(session, f, indent=2, default=str)


def create_session(system_prompt: str | None = None, backend: str = "ollama") -> dict:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend!r}. Available: {sorted(BACKENDS)}")
    backend_instance = BACKENDS[backend]
    session_id = str(uuid.uuid4())[:8]
    session = {
        "id": session_id,
        "created_at": _now(),
        "last_active": _now(),
        "backend": backend,
        "model": backend_instance.MODEL,
        "history": [{"role": "system", "content": system_prompt or build_system_prompt()}],
    }
    _save(session)
    return {k: v for k, v in session.items() if k != "history"}


def get_session(session_id: str) -> dict:
    return _load(session_id)


def list_sessions() -> list[dict]:
    result = []
    for filename in os.listdir(SESSIONS_DIR):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(SESSIONS_DIR, filename), encoding="utf-8") as f:
            data = _json.load(f)
        result.append({
            "id": data["id"],
            "created_at": data["created_at"],
            "last_active": data["last_active"],
            "model": data.get("model", "unknown"),
            "backend": data.get("backend", "ollama"),
            "message_count": len(data["history"]),
        })
    return sorted(result, key=lambda s: s["last_active"], reverse=True)


def get_ask_queue(session_id: str) -> asyncio.Queue | None:
    return _ask_queues.get(session_id)


def delete_session(session_id: str) -> None:
    path = _session_path(session_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Session {session_id} not found")
    os.remove(path)


async def chat_session(session_id: str, message: str) -> AsyncIterator[dict]:
    """Async generator yielding SSE event dicts. Each token flushes immediately."""
    session = _load(session_id)
    history = session["history"]
    history.append({"role": "user", "content": message})

    history, was_pruned = prune_history(history)
    if was_pruned:
        yield {"event": "warning", "data": {"message": "Context pruned to stay within budget"}}

    _ask_queues[session_id] = asyncio.Queue()
    backend = get_backend(session.get("backend", "ollama"))

    while True:
        response = None

        async for chunk in backend.stream(history, TOOLS):
            if chunk["type"] == "token":
                yield {"event": "token", "data": {"text": chunk["text"]}}
            elif chunk["type"] == "response":
                response = chunk

        tool_calls = response["tool_calls"]

        if tool_calls:
            history.append({
                "role": "assistant",
                "content": response["content"],
                "tool_calls": [
                    {"id": tc["id"], "function": {"name": tc["name"], "arguments": tc["args"]}}
                    for tc in tool_calls
                ],
            })
            for tc in tool_calls:
                name = tc["name"]
                args = tc["args"]
                call_id = tc["id"]
                yield {"event": "tool_call", "data": {"name": name, "args": args}}
                if name == "ask_user":
                    question = args.get("question", "")
                    yield {"event": "ask", "data": {"question": question}}
                    answer = await _ask_queues[session_id].get()
                    history.append({"role": "tool", "tool_call_id": call_id, "content": answer})
                else:
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(None, safe_dispatch, name, args)
                    yield {"event": "tool_result", "data": {"name": name, "result": result}}
                    history.append({"role": "tool", "tool_call_id": call_id, "content": result})
        else:
            history.append({"role": "assistant", "content": response["content"]})
            yield {"event": "done", "data": {"full_response": response["content"]}}
            break

    session["history"] = history
    _save(session)
```

- [ ] **Step 4: Run all engine tests**

```
pytest tests/test_engine.py -v
```
Expected: all tests PASSED (including the two new asyncio tests).

- [ ] **Step 5: Run full test suite**

```
pytest -v
```
Expected: all tests PASSED (backends + engine + server + others).

- [ ] **Step 6: Commit**

```bash
git add engine.py tests/test_engine.py
git commit -m "refactor: engine.py uses pluggable Backend protocol, drops direct Ollama dependency"
```

---

## Task 6: Update `server.py`

**Files:**
- Modify: `server.py`
- Modify: `tests/test_server.py`

- [ ] **Step 1: Add tests for the backend field**

Add the following tests to the bottom of `tests/test_server.py`:
```python
def test_create_session_with_backend_ollama():
    response = client.post("/sessions", json={"backend": "ollama"})
    assert response.status_code == 200
    assert response.json()["backend"] == "ollama"


def test_create_session_with_backend_deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    response = client.post("/sessions", json={"backend": "deepseek"})
    assert response.status_code == 200
    assert response.json()["backend"] == "deepseek"


def test_create_session_unknown_backend_returns_422():
    response = client.post("/sessions", json={"backend": "anthropic"})
    assert response.status_code == 422


def test_create_session_default_backend_is_ollama():
    response = client.post("/sessions", json={})
    assert response.status_code == 200
    assert response.json()["backend"] == "ollama"
```

- [ ] **Step 2: Run the new server tests to confirm they fail**

```
pytest tests/test_server.py -v -k "backend"
```
Expected: FAIL — `CreateSessionRequest` does not have a `backend` field yet.

- [ ] **Step 3: Update `server.py`**

Replace the full contents of `server.py`:
```python
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, field_validator
import engine
from backends import BACKENDS

app = FastAPI(title="LocalLLM Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateSessionRequest(BaseModel):
    system_prompt: str | None = None
    backend: str = "ollama"

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        if v not in BACKENDS:
            raise ValueError(
                f"Unknown backend: {v!r}. Available: {sorted(BACKENDS)}"
            )
        return v


class ChatRequest(BaseModel):
    message: str


class RespondRequest(BaseModel):
    answer: str


def _sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"


@app.post("/sessions")
def create_session(body: CreateSessionRequest = CreateSessionRequest()):
    return engine.create_session(
        system_prompt=body.system_prompt,
        backend=body.backend,
    )


@app.get("/sessions")
def list_sessions():
    return engine.list_sessions()


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    try:
        return engine.get_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    try:
        engine.delete_session(session_id)
        return {"deleted": session_id}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.get("/sessions/{session_id}/history")
def get_history(session_id: str):
    try:
        session = engine.get_session(session_id)
        return {"history": session["history"]}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.post("/sessions/{session_id}/respond")
async def respond(session_id: str, body: RespondRequest):
    queue = engine.get_ask_queue(session_id)
    if queue is None:
        raise HTTPException(status_code=409, detail="No pending ask for this session")
    await queue.put(body.answer)
    return {"ok": True}


@app.post("/sessions/{session_id}/chat")
async def chat(session_id: str, body: ChatRequest):
    try:
        engine.get_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

    async def sse_stream():
        try:
            async for event in engine.chat_session(session_id, body.message):
                yield _sse(event)
        except Exception as e:
            yield _sse({"event": "error", "data": {"message": str(e)}})

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def ui():
    return FileResponse("index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 4: Run all server tests**

```
pytest tests/test_server.py -v
```
Expected: all tests PASSED.

- [ ] **Step 5: Run the full test suite**

```
pytest -v
```
Expected: all tests PASSED.

- [ ] **Step 6: Commit**

```bash
git add server.py tests/test_server.py
git commit -m "feat: server accepts backend field on session creation, validates against registry"
```

---

## Task 7: Update `index.html` model label

**Files:**
- Modify: `index.html`

The `#model-label` span currently shows a hardcoded string. After selecting a session, update it to show `<model> • <backend>` using the data already returned by `GET /sessions/{id}`.

- [ ] **Step 1: Update `selectSession` in `index.html` to refresh the model label**

Find the `selectSession` function and add a label update after loading history. Locate this block in `index.html`:
```javascript
async function selectSession(id) {
  currentSessionId = id;
  document.getElementById('send-btn').disabled = false;
  await loadSessions();
  await loadHistory(id);
}
```

Replace it with:
```javascript
async function selectSession(id) {
  currentSessionId = id;
  document.getElementById('send-btn').disabled = false;
  await loadSessions();
  await loadHistory(id);
  const session = await apiGet(`/sessions/${id}`);
  const model = session.model || 'unknown';
  const backend = session.backend || 'ollama';
  document.getElementById('model-label').textContent = `${model} • ${backend} • localhost:8000`;
}
```

- [ ] **Step 2: Verify manually**

Start the server:
```
python server.py
```
Open `http://localhost:8000`. Create a session. Confirm the `#model-label` span shows e.g. `qwen2.5:14b • ollama • localhost:8000`.

- [ ] **Step 3: Commit**

```bash
git add index.html
git commit -m "feat: show backend and model name in UI header after session selection"
```

---

## Task 8: Smoke test with real DeepSeek

This task is manual — it verifies the full end-to-end flow with the real DeepSeek API.

- [ ] **Step 1: Set the API key**

In your shell:
```
$env:DEEPSEEK_API_KEY = "your-key-here"
```

- [ ] **Step 2: Start the server**

```
python server.py
```

- [ ] **Step 3: Create a DeepSeek session and send a tool-using message**

```
curl -X POST http://localhost:8000/sessions -H "Content-Type: application/json" -d "{\"backend\":\"deepseek\"}"
```
Note the session `id`. Then:
```
curl -X POST http://localhost:8000/sessions/<id>/chat -H "Content-Type: application/json" -d "{\"message\":\"list the files in the current directory\"}" --no-buffer
```
Expected: SSE stream with `tool_call` event for `list_directory`, followed by a `done` event with the model's summary.

- [ ] **Step 4: Verify in the UI**

Open `http://localhost:8000`. Create a new session with `backend: deepseek` — confirm `deepseek-chat • deepseek` appears in the header and tool calls render correctly in the chat UI.
