# LocalLLM Prototype — Design Spec
**Date:** 2026-06-02

## Overview

A local Python CLI app that lets the user talk to a locally-running Ollama model. The model can take real actions on the user's PC via a tool system. This is a prototype — the foundation for a larger agent/orchestration system that will evolve over time.

**Model:** `qwen2.5-coder:14b` via Ollama at `http://localhost:11434`
**Language:** Python
**Interface:** CLI (web UI is a future step)

---

## Structure

Two files:

```
localllm/
  main.py        # entry point + agent loop
  tools.py       # tool functions + registry
```

### `tools.py`
- Defines each tool as a plain Python function
- Exports a `TOOLS` registry: dict mapping tool name → function
- Exports `TOOL_SCHEMAS`: list of JSON schema dicts in Ollama's expected format

### `main.py`
- Imports tool registry and schemas
- Runs the agent loop
- Handles entry/exit

---

## Tool System

Each tool is a Python function paired with a JSON schema description. The schema tells Ollama the tool name, what it does, its parameters, and which are required. When the model decides to call a tool, it returns a structured tool call; `main.py` looks up the function in the registry and calls it with the model's arguments.

### Prototype tools

| Tool | Parameters | What it does |
|---|---|---|
| `write_file` | `path`, `content` | Writes text to a file at the given path |
| `read_file` | `path` | Reads and returns file contents |
| `run_command` | `command` | Runs a PowerShell command, returns stdout/stderr |

`run_command` executes via PowerShell (`subprocess` with `powershell -Command`) and prints the command before executing so the user can see what's happening.

---

## Conversation Loop & Data Flow

```
User types message
       ↓
Append to history as {"role": "user", "content": "..."}
       ↓
Send history + tool schemas → Ollama
       ↓
       ├── Model returns text
       │      → print response
       │      → append to history as {"role": "assistant", ...}
       │      → wait for next input
       │
       └── Model returns tool call(s)
              ↓
         Print: "► calling <tool>(<args>)"
              ↓
         Execute function, capture result
              ↓
         Append tool result to history
              ↓
         Re-send history → Ollama
              ↓
         Model responds in natural language
              ↓
         Print response, wait for next input
```

### Memory
Conversation history is an in-memory list that grows across the session. The model always receives the full history, giving it complete context. No disk persistence in the prototype — that is a planned next step.

### Exit
Typing `exit` or `quit` ends the session cleanly.

---

## Out of Scope (Prototype)

- Persistent memory across sessions
- Web UI
- Multiple agents / orchestration
- Authentication or sandboxing of tool calls
- Streaming responses

These are all natural next steps once the prototype is working.
