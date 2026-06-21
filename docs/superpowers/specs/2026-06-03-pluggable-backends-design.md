# Pluggable Backend System — Design Spec
**Date:** 2026-06-03  
**Status:** Approved

## Overview

Replace the hardcoded Ollama dependency in `engine.py` with a pluggable backend system. Initial backends: Ollama (local) and DeepSeek (cloud API). Both support native tool calling. The REST API and UI are unchanged except for a new optional `backend` field on session creation.

---

## File Structure

```
backends/
  __init__.py      # BACKENDS registry + get_backend()
  base.py          # Backend Protocol definition
  ollama.py        # OllamaBackend — wraps existing ollama.AsyncClient logic
  deepseek.py      # DeepSeekBackend — openai SDK pointed at api.deepseek.com
engine.py          # chat_session becomes backend-agnostic
server.py          # CreateSessionRequest gains optional "backend" field
tools.py           # unchanged
safety.py          # unchanged
index.html         # minor: show backend name in #model-label span
```

---

## Backend Protocol

**`backends/base.py`**

```python
from typing import AsyncIterator, Protocol

class Backend(Protocol):
    async def stream(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> AsyncIterator[dict]: ...
```

Each backend is an async generator yielding exactly two event shapes during one LLM turn:

| Shape | When |
|---|---|
| `{"type": "token", "text": str}` | Each token as it arrives |
| `{"type": "response", "content": str, "tool_calls": list}` | End of turn |

`tool_calls` items are normalized: `{"name": str, "args": dict, "id": str}`.

`engine.py` forwards `token` events directly to SSE and uses `response` to drive the tool dispatch loop. The loop logic is identical regardless of backend.

---

## Backend Implementations

### OllamaBackend (`backends/ollama.py`)
- Client: `ollama.AsyncClient()`
- Model: `qwen2.5:14b` (constant)
- Streams via `client.chat(..., stream=True)`
- Ollama does not return tool call IDs — `OllamaBackend` generates a `str(uuid4())[:8]` ID for each tool call and includes it in the normalized `response` event, keeping history consistently shaped
- Before sending history to Ollama, strip `tool_call_id` from tool-result messages (Ollama ignores/rejects it)

### DeepSeekBackend (`backends/deepseek.py`)
- Client: `openai.AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")`
- Model: `deepseek-chat` (constant, supports function calling natively)
- Streams via `client.chat.completions.create(..., stream=True)`
- OpenAI streaming delivers tool call arguments in fragments across chunks; `DeepSeekBackend` assembles them by `index` before yielding `response`
- Returns native tool call IDs — used as-is

---

## Canonical History Format

Session JSON stores history in OpenAI-compatible format (superset of Ollama's format):

```jsonc
// Assistant message with tool calls
{
  "role": "assistant",
  "content": "",
  "tool_calls": [
    {"id": "call_a1b2", "function": {"name": "list_directory", "arguments": {"path": "."}}}
  ]
}

// Tool result
{
  "role": "tool",
  "tool_call_id": "call_a1b2",
  "content": "[file] engine.py\n[file] server.py"
}
```

`OllamaBackend` strips `tool_call_id` before passing history to the Ollama client.  
`DeepSeekBackend` passes history as-is.

Existing sessions (no `backend` field) default to `"ollama"` and their legacy history format (no IDs) continues to work — Ollama is tolerant of missing fields.

---

## Session & API Changes

### `POST /sessions` — updated request body
```json
{
  "system_prompt": "optional string",
  "backend": "ollama"
}
```
- `backend` is optional, defaults to `"ollama"`
- Validated against `BACKENDS` registry; returns `422` for unknown values

### Session JSON — new field
```json
{ "id": "abc12345", "backend": "ollama", "model": "qwen2.5:14b", ... }
```

### `engine.py` — `chat_session` changes
- Reads `session["backend"]`, calls `get_backend(name)` to instantiate backend
- Iterates `backend.stream(history, TOOLS)`:
  - `token` → `yield {"event": "token", ...}` (unchanged SSE shape)
  - `response` → drives existing tool dispatch loop (unchanged logic)
- Uses IDs from `response.tool_calls[].id` directly when appending to history (backends are responsible for providing them)

---

## Configuration

| Env var | Required | Default | Purpose |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | Only for DeepSeek sessions | — | DeepSeek cloud auth |

If a session with `backend: deepseek` is created and `DEEPSEEK_API_KEY` is not set, `DeepSeekBackend.__init__` raises `RuntimeError` with a clear message; the server returns `500`.

---

## UI Change

`index.html` — `#model-label` currently shows a hardcoded string. After session selection, update it to reflect `session.backend` and the model name, e.g. `deepseek-chat • deepseek` or `qwen2.5:14b • ollama`.

---

## Out of Scope

- Per-session model selection (both backends use fixed defaults)
- Additional backends (Anthropic, Gemini, etc.) — the Protocol makes adding them trivial later
- API key per-request (env var only)
