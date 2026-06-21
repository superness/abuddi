# LocalLLM Service Engine — Design Spec
**Date:** 2026-06-03

## Overview

Transform the current CLI prototype into a REST + SSE service with a session engine and safety layer. The service manages persistent conversations, streams responses in real time, and protects the agent from self-destructive actions.

**Stack:** Python 3.12, FastAPI, `ollama` library, `llama3.1:8b`
**Interface:** REST for session management, SSE for streaming chat
**Storage:** JSON files in `sessions/` directory

---

## Structure

```
localllm/
  server.py          # FastAPI app — routes, SSE streaming, request/response shapes
  engine.py          # Session engine — create, load, save, list, delete, chat
  safety.py          # Safety layer — git snapshots, context budget, blocked commands
  sessions/          # One JSON file per session (auto-created)
  tools.py           # (unchanged) tool functions + registry
  main.py            # (updated) CLI — calls engine.chat_session() directly, bypasses HTTP
  tests/
    test_engine.py   # Unit tests for session lifecycle
    test_safety.py   # Unit tests for each guardrail
```

Layer hierarchy — each layer talks only to the one below it:

```
HTTP client
    ↓
server.py   — HTTP/SSE, knows nothing about agents
    ↓
engine.py   — session lifecycle, chat loop
    ↓
safety.py   — intercepts tool calls, enforces guardrails
    ↓
tools.py    — pure tool functions, no safety logic
```

`main.py` is updated to call `engine.chat_session()` directly, bypassing HTTP. The interactive loop stays the same — only the underlying chat call changes.

---

## API Surface

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/sessions` | Create session, returns `session_id` |
| `GET` | `/sessions` | List sessions (id, created, last_active, message count) |
| `GET` | `/sessions/{id}` | Full session detail + history |
| `DELETE` | `/sessions/{id}` | Delete session and its file |
| `POST` | `/sessions/{id}/chat` | Send message, returns SSE stream |
| `GET` | `/sessions/{id}/history` | Conversation history as JSON |

### SSE Event Types

All emitted on `POST /sessions/{id}/chat`:

```
event: token        data: {"text": "Hello"}
event: tool_call    data: {"name": "write_file", "args": {...}}
event: tool_result  data: {"name": "write_file", "result": "Written to ..."}
event: warning      data: {"message": "Context pruned: removed 2 messages"}
event: done         data: {"full_response": "..."}
event: error        data: {"message": "..."}
```

`done` carries the full assembled response so clients don't have to reconstruct from tokens.

---

## Session Engine (`engine.py`)

### Session file format

Stored at `sessions/{session_id}.json`:

```json
{
  "id": "abc123",
  "created_at": "2026-06-03T01:00:00Z",
  "last_active": "2026-06-03T01:05:00Z",
  "model": "llama3.1:8b",
  "history": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi there"}
  ]
}
```

### Public API

```python
create_session() -> dict                          # creates file, returns session metadata
get_session(session_id: str) -> dict              # loads from disk, raises if not found
list_sessions() -> list[dict]                     # scans sessions/ dir, returns metadata list
delete_session(session_id: str) -> None           # removes file
chat_session(session_id: str, message: str)       # async generator, yields SSE event dicts
```

### Lifecycle

- **Create** — generate UUID, write JSON with system prompt as first history entry
- **Load** — read from disk per request (no in-memory cache; avoids staleness)
- **Save** — write back to disk after every chat turn completes
- **Delete** — remove file from `sessions/`

---

## Safety Layer (`safety.py`)

Three guardrails applied as a wrapper around every tool call, before execution.

### 1. Git snapshot before `.py` writes

Any `write_file` call targeting a `.py` file triggers `git stash --include-untracked` before the write executes. If the agent corrupts its own code, the user can restore with `git stash pop`. Stash happens silently; the agent does not need to know about it.

### 2. Context budget enforcement

Each `chat_session` call checks estimated token count (character count ÷ 4) against `MAX_CONTEXT_TOKENS = 28000` before sending to Ollama. If over budget, the oldest non-system message pairs (user + assistant) are pruned until under budget. A `warning` SSE event is emitted to the client when pruning occurs.

### 3. Blocked command list

`run_command` calls are checked against `BLOCKED_COMMANDS` before execution:

```python
BLOCKED_COMMANDS = [
    "rm -rf", "del /f /s /q", "format", "rd /s /q",
    "Remove-Item -Recurse -Force", "git reset --hard",
    "DROP TABLE", "DROP DATABASE",
]
```

If matched (case-insensitive substring), returns `"Error: command blocked by safety policy"` to the agent without executing.

### Interception flow

```
tool call arrives at safety.py
      ├── write_file + .py extension? → git stash, then execute
      ├── run_command? → check blocked list; block or execute
      └── any tool + context over budget? → prune history, emit warning, then execute
      ↓
tool executes, result returned to engine
```

---

## SSE Streaming Flow

```
POST /sessions/{id}/chat  { "message": "..." }
      ↓
engine loads session from disk
      ↓
ollama.chat(..., stream=True)
      ↓
for each chunk:
  ├── content token  → emit  event: token
  └── tool_calls     → emit  event: tool_call
                            safety.py intercepts + executes
                       emit  event: tool_result
                            loop back to ollama with updated history
      ↓
stream ends
  → emit  event: done  { full_response }
  → save session to disk
```

`server.py` wraps the async generator in FastAPI's `StreamingResponse`:
- `media_type="text/event-stream"`
- Headers: `Cache-Control: no-cache`, `X-Accel-Buffering: no`

---

## Out of Scope

- Authentication / API keys
- Multi-user isolation
- Agent spawning / sub-sessions
- Model switching per session
- Web UI (separate project)
- Docker / deployment config
