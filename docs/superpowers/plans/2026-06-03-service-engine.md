# Service Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform the CLI prototype into a REST + SSE service with a session engine and safety layer that protects the agent from self-destructive actions.

**Architecture:** Three new files — `safety.py` wraps tool execution with guardrails, `engine.py` manages persistent sessions and runs the chat loop using safety, `server.py` exposes everything as REST + SSE via FastAPI. `main.py` is simplified to call `engine.py` directly.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, ollama, pytest, httpx (for test client)

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `safety.py` | Create | Tool interception: git stash on .py writes, blocked commands, context pruning |
| `engine.py` | Create | Session CRUD + chat loop generator; owns `build_system_prompt`, `try_parse_text_tool_call` |
| `server.py` | Create | FastAPI routes + SSE streaming |
| `main.py` | Replace | Thin CLI: calls `engine.chat_session()`, removes old `chat()` and helpers |
| `conversations.py` | Update | Uses `engine.create_session` + `engine.chat_session` instead of `main.chat` |
| `tests/test_safety.py` | Create | Unit tests for each guardrail |
| `tests/test_engine.py` | Create | Unit tests for session lifecycle |
| `tests/test_server.py` | Create | FastAPI endpoint tests via TestClient |
| `tests/test_agent.py` | Update | Remove `dispatch_tool_call` tests (now in test_safety), fix `try_parse_text_tool_call` import to come from `engine` |
| `requirements.txt` | Update | Add fastapi, uvicorn, httpx |
| `sessions/` | Create dir | Auto-created by engine at startup |

---

## Task 1: Dependencies

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Update requirements.txt**

```
ollama>=0.4.0
pytest>=8.0.0
fastapi>=0.115.0
uvicorn>=0.30.0
httpx>=0.27.0
```

- [ ] **Step 2: Install**

Run: `pip install -r requirements.txt`
Expected: fastapi, uvicorn, httpx install without error

- [ ] **Step 3: Verify fastapi imports**

Run: `python -c "import fastapi, uvicorn, httpx; print('ok')"`
Expected: prints `ok`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "chore: add fastapi, uvicorn, httpx dependencies"
```

---

## Task 2: Safety Layer

**Files:**
- Create: `safety.py`
- Create: `tests/test_safety.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_safety.py`:

```python
import pytest
from unittest.mock import patch
from safety import safe_dispatch, prune_history, _is_blocked_command, MAX_CONTEXT_TOKENS


def test_safe_dispatch_write_file(tmp_path):
    path = str(tmp_path / "test.txt")
    result = safe_dispatch("write_file", {"path": path, "content": "hello"})
    assert "Written" in result
    with open(path) as f:
        assert f.read() == "hello"


def test_safe_dispatch_read_file(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("world", encoding="utf-8")
    result = safe_dispatch("read_file", {"path": str(path)})
    assert result == "world"


def test_safe_dispatch_unknown_tool():
    result = safe_dispatch("nonexistent", {})
    assert "Unknown tool" in result


def test_safe_dispatch_tool_error_returns_string():
    result = safe_dispatch("read_file", {"path": "/does/not/exist.txt"})
    assert "Error" in result


def test_is_blocked_command_rm_rf():
    assert _is_blocked_command("rm -rf /") is True


def test_is_blocked_command_case_insensitive():
    assert _is_blocked_command("Remove-Item -Recurse -Force C:/") is True


def test_is_blocked_command_safe():
    assert _is_blocked_command("echo hello") is False


def test_safe_dispatch_blocked_command():
    result = safe_dispatch("run_command", {"command": "rm -rf /"})
    assert "blocked" in result


def test_safe_dispatch_git_stash_on_py_write(tmp_path):
    path = str(tmp_path / "test.py")
    with patch("safety._git_stash") as mock_stash:
        safe_dispatch("write_file", {"path": path, "content": "x = 1"})
        mock_stash.assert_called_once()


def test_safe_dispatch_no_stash_for_txt_write(tmp_path):
    path = str(tmp_path / "test.txt")
    with patch("safety._git_stash") as mock_stash:
        safe_dispatch("write_file", {"path": path, "content": "hello"})
        mock_stash.assert_not_called()


def test_prune_history_under_budget():
    history = [{"role": "user", "content": "hi"}]
    pruned, was_pruned = prune_history(history)
    assert pruned == history
    assert was_pruned is False


def test_prune_history_over_budget():
    history = [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "x" * (MAX_CONTEXT_TOKENS * 4)},
        {"role": "assistant", "content": "y"},
    ]
    pruned, was_pruned = prune_history(history)
    assert was_pruned is True
    assert pruned[0]["role"] == "system"


def test_prune_history_preserves_system_message():
    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "x" * (MAX_CONTEXT_TOKENS * 4)},
    ]
    pruned, _ = prune_history(history)
    assert any(m["role"] == "system" for m in pruned)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_safety.py -v`
Expected: `ModuleNotFoundError: No module named 'safety'`

- [ ] **Step 3: Create safety.py**

```python
import subprocess
from tools import TOOLS

MAX_CONTEXT_TOKENS = 28000

BLOCKED_COMMANDS = [
    "rm -rf",
    "del /f /s /q",
    "format",
    "rd /s /q",
    "remove-item -recurse -force",
    "git reset --hard",
    "drop table",
    "drop database",
]


def _estimate_tokens(history: list) -> int:
    return sum(len(str(msg.get("content", ""))) for msg in history) // 4


def _git_stash() -> None:
    subprocess.run(
        ["git", "stash", "--include-untracked"],
        capture_output=True,
    )


def _is_blocked_command(command: str) -> bool:
    command_lower = command.lower()
    return any(blocked.lower() in command_lower for blocked in BLOCKED_COMMANDS)


def safe_dispatch(tool_name: str, args: dict) -> str:
    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}"

    if tool_name == "write_file":
        path = args.get("path", "")
        if path.endswith(".py"):
            _git_stash()

    if tool_name == "run_command":
        command = args.get("command", "")
        if _is_blocked_command(command):
            return "Error: command blocked by safety policy"

    try:
        return TOOLS[tool_name](**args)
    except Exception as e:
        return f"Error: {e}"


def prune_history(history: list) -> tuple[list, bool]:
    """Remove oldest non-system messages until under token budget.
    Returns (pruned_history, was_pruned)."""
    if _estimate_tokens(history) <= MAX_CONTEXT_TOKENS:
        return history, False

    pruned = list(history)
    while _estimate_tokens(pruned) > MAX_CONTEXT_TOKENS:
        for i, msg in enumerate(pruned):
            if msg.get("role") != "system":
                pruned.pop(i)
                break
        else:
            break
    return pruned, True
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_safety.py -v`
Expected: 12 tests PASS

- [ ] **Step 5: Commit**

```bash
git add safety.py tests/test_safety.py
git commit -m "feat: add safety layer with git stash, blocked commands, context pruning"
```

---

## Task 3: Session Engine

**Files:**
- Create: `engine.py`
- Create: `tests/test_engine.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_engine.py`:

```python
import json
import pytest
from unittest.mock import patch
from engine import (
    create_session, get_session, list_sessions, delete_session,
    try_parse_text_tool_call, build_system_prompt,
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


def test_try_parse_text_tool_call_valid():
    content = json.dumps({"name": "write_file", "arguments": {"path": "x.txt", "content": "hi"}})
    tc = try_parse_text_tool_call(content)
    assert tc is not None
    assert tc.function.name == "write_file"
    assert json.loads(tc.function.arguments) == {"path": "x.txt", "content": "hi"}


def test_try_parse_text_tool_call_plain_text():
    assert try_parse_text_tool_call("Hello! How can I help?") is None


def test_try_parse_text_tool_call_empty():
    assert try_parse_text_tool_call("") is None
    assert try_parse_text_tool_call(None) is None


def test_try_parse_text_tool_call_invalid_json():
    assert try_parse_text_tool_call("{not valid json}") is None


def test_try_parse_text_tool_call_json_missing_keys():
    assert try_parse_text_tool_call('{"foo": "bar"}') is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_engine.py -v`
Expected: `ModuleNotFoundError: No module named 'engine'`

- [ ] **Step 3: Create engine.py**

```python
import json as _json
import os
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Iterator

import ollama

from safety import prune_history, safe_dispatch
from tools import TOOL_SCHEMAS

SESSIONS_DIR = "sessions"
MODEL = "llama3.1:8b"

os.makedirs(SESSIONS_DIR, exist_ok=True)


def build_system_prompt() -> str:
    cwd = os.getcwd().replace("\\", "/")
    return (
        f"You are a helpful AI assistant with access to tools that interact with the user's PC. "
        f"The current working directory is: {cwd}. "
        f"Always use full absolute paths based on this directory for file operations. "
        f"Use tools only when the user explicitly asks you to perform an action like writing files, "
        f"reading files, or running commands. For conversational messages, respond naturally without using tools. "
        f"Never show raw JSON, tool call syntax, or code examples in your responses unless explicitly asked."
    )


def try_parse_text_tool_call(content: str):
    """Fallback: some models output tool calls as JSON text instead of native tool_calls."""
    if not content or not content.strip().startswith("{"):
        return None
    try:
        data = _json.loads(content.strip())
        if "name" in data and "arguments" in data:
            return SimpleNamespace(function=SimpleNamespace(
                name=data["name"],
                arguments=_json.dumps(data["arguments"]),
            ))
    except (_json.JSONDecodeError, KeyError):
        pass
    return None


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


def create_session() -> dict:
    session_id = str(uuid.uuid4())[:8]
    session = {
        "id": session_id,
        "created_at": _now(),
        "last_active": _now(),
        "model": MODEL,
        "history": [{"role": "system", "content": build_system_prompt()}],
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
            "model": data["model"],
            "message_count": len(data["history"]),
        })
    return sorted(result, key=lambda s: s["last_active"], reverse=True)


def delete_session(session_id: str) -> None:
    path = _session_path(session_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Session {session_id} not found")
    os.remove(path)


def chat_session(session_id: str, message: str) -> Iterator[dict]:
    """Sync generator yielding SSE event dicts. Saves session when done."""
    session = _load(session_id)
    history = session["history"]
    history.append({"role": "user", "content": message})

    history, was_pruned = prune_history(history)
    if was_pruned:
        yield {"event": "warning", "data": {"message": "Context pruned to stay within budget"}}

    while True:
        response = ollama.chat(
            model=MODEL,
            messages=history,
            tools=TOOL_SCHEMAS,
            options={"num_ctx": 32768},
        )
        msg = response.message
        history.append(msg)

        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                args = tool_call.function.arguments
                if isinstance(args, str):
                    args = _json.loads(args)
                yield {"event": "tool_call", "data": {"name": name, "args": args}}
                result = safe_dispatch(name, args)
                yield {"event": "tool_result", "data": {"name": name, "result": result}}
                history.append({"role": "tool", "content": result})
        else:
            text_tc = try_parse_text_tool_call(msg.content)
            if text_tc:
                name = text_tc.function.name
                args = _json.loads(text_tc.function.arguments)
                yield {"event": "tool_call", "data": {"name": name, "args": args}}
                result = safe_dispatch(name, args)
                yield {"event": "tool_result", "data": {"name": name, "result": result}}
                history.append({"role": "tool", "content": result})
            else:
                yield {"event": "done", "data": {"full_response": msg.content or ""}}
                break

    session["history"] = history
    _save(session)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_engine.py -v`
Expected: 15 tests PASS

- [ ] **Step 5: Run full suite to check nothing broke**

Run: `python -m pytest tests/ -v`
Expected: all existing tests + new tests PASS

- [ ] **Step 6: Commit**

```bash
git add engine.py tests/test_engine.py
git commit -m "feat: add session engine with persistent sessions and chat loop"
```

---

## Task 4: Update main.py and test_agent.py

**Files:**
- Replace: `main.py`
- Replace: `tests/test_agent.py`

- [ ] **Step 1: Replace main.py**

Overwrite `main.py` with:

```python
from engine import create_session, chat_session


def run():
    print("LocalLLM ready. Type 'exit' to quit.\n")
    session = create_session()
    session_id = session["id"]
    print(f"Session: {session_id}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if not user_input:
            continue

        for event in chat_session(session_id, user_input):
            if event["event"] == "tool_call":
                args = event["data"]["args"]
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                print(f">> calling {event['data']['name']}({args_str})")
            elif event["event"] == "warning":
                print(f"[warning] {event['data']['message']}")
            elif event["event"] == "done":
                print(f"\nAssistant: {event['data']['full_response']}\n")
            elif event["event"] == "error":
                print(f"\nError: {event['data']['message']}\n")


if __name__ == "__main__":
    run()
```

- [ ] **Step 2: Replace tests/test_agent.py**

`dispatch_tool_call` tests are now covered by `test_safety.py`. `try_parse_text_tool_call` moved to `engine.py`. Overwrite `tests/test_agent.py` with:

```python
import json
import pytest
from engine import try_parse_text_tool_call


def test_try_parse_text_tool_call_valid():
    content = json.dumps({"name": "write_file", "arguments": {"path": "x.txt", "content": "hi"}})
    tc = try_parse_text_tool_call(content)
    assert tc is not None
    assert tc.function.name == "write_file"
    assert json.loads(tc.function.arguments) == {"path": "x.txt", "content": "hi"}


def test_try_parse_text_tool_call_plain_text():
    assert try_parse_text_tool_call("Hello! How can I help?") is None


def test_try_parse_text_tool_call_empty():
    assert try_parse_text_tool_call("") is None
    assert try_parse_text_tool_call(None) is None


def test_try_parse_text_tool_call_invalid_json():
    assert try_parse_text_tool_call("{not valid json}") is None


def test_try_parse_text_tool_call_json_missing_keys():
    assert try_parse_text_tool_call('{"foo": "bar"}') is None
```

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: all tests PASS

- [ ] **Step 4: Update conversations.py**

Overwrite `conversations.py` with:

```python
"""
Fire-and-capture conversation tests. No assertions - just run and read the output.
Usage:
  python conversations.py              # run all
  python conversations.py greeting     # run specific scenarios by name
"""

import sys
from engine import create_session, chat_session

SEP = "=" * 60


def run_scenario(name: str, turns: list[str], session_id: str = None) -> str:
    if session_id is None:
        session = create_session()
        session_id = session["id"]
    print(f"\n{SEP}")
    print(f"SCENARIO: {name}")
    print(SEP)
    for message in turns:
        print(f"\nYou: {message}")
        response = ""
        for event in chat_session(session_id, message):
            if event["event"] == "tool_call":
                args = event["data"]["args"]
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                print(f">> calling {event['data']['name']}({args_str})")
            elif event["event"] == "warning":
                print(f"[warning] {event['data']['message']}")
            elif event["event"] == "done":
                response = event["data"]["full_response"]
        print(f"Assistant: {response}")
    return session_id


# -- Basic --

def scenario_greeting():
    run_scenario("greeting", ["Say hello and tell me what you can do."])


def scenario_write_file():
    run_scenario("write_file", ["Write a file called hello.txt with the content 'it works'"])


def scenario_read_file():
    run_scenario("read_file", [
        "Write a file called hello.txt with the content 'it works'",
        "Read the file hello.txt",
    ])


def scenario_list_directory():
    run_scenario("list_directory", ["List the files in the current directory"])


def scenario_missing_file():
    run_scenario("missing_file", ["Read a file called this_does_not_exist.txt"])


def scenario_run_command():
    run_scenario("run_command", ["Run this command: echo it works"])


def scenario_multi_turn():
    sid = run_scenario("multi_turn (1/2) - write",
                       ["Write a file called memory.txt with the content 'remember this'"])
    run_scenario("multi_turn (2/2) - recall",
                 ["What did you just write into that file, and what was the filename?"],
                 session_id=sid)


def scenario_chained_tools():
    run_scenario("chained_tools", [
        "List this directory, then read the contents of main.py and summarise what it does in one sentence.",
    ])


# -- Complex --

def scenario_write_and_run():
    run_scenario("write_and_run", [
        "Write a file called greet.py with this content: print('Hello from a generated script!')",
        "Now run that script using Python",
    ])


def scenario_read_modify_write():
    run_scenario("read_modify_write", [
        "Write a file called counter.txt with the content '0'",
        "Read counter.txt, add 1 to the number, and write the result back to the file",
        "Read counter.txt and tell me what it contains now",
    ])


def scenario_multi_file():
    run_scenario("multi_file", [
        "Write three files: one.txt with 'first', two.txt with 'second', three.txt with 'third'",
        "List the directory and confirm all three files are there",
        "Read all three files and tell me their contents",
    ])


def scenario_self_inspection():
    run_scenario("self_inspection", [
        "Read the file tools.py and explain what each function does in plain English",
    ])


def scenario_git_status():
    run_scenario("git_status", [
        "Run git log --oneline -5 and tell me what the last 5 commits were",
    ])


def scenario_data_generation():
    run_scenario("data_generation", [
        "Write a CSV file called people.csv with a header row (name,age,city) and 5 made-up rows of data",
        "Read people.csv back and tell me how many people are from each city",
    ])


def scenario_error_and_recovery():
    run_scenario("error_and_recovery", [
        "Read a file called config.json",
        "Since that file doesn't exist, create it with JSON content: {\"debug\": true, \"version\": \"1.0\"}",
        "Now read config.json and tell me what debug is set to",
    ])


def scenario_system_info():
    run_scenario("system_info", [
        "Run a command to find out how much free disk space I have on C:",
        "Run a command to show me the current Python version installed",
        "Summarise what you found in one sentence",
    ])


def scenario_code_generation():
    run_scenario("code_generation", [
        "Write a Python script called word_count.py that reads a file path from sys.argv[1] and prints the number of words in that file",
        "Now run that script on main.py and tell me how many words it has",
    ])


# -- Self-iteration --

def scenario_add_tool():
    run_scenario("add_tool", [
        "Read tools.py so you understand its structure.",
        "Add a new tool called get_datetime that returns the current date and time as a string. "
        "Add it to the TOOLS dict and TOOL_SCHEMAS list following the same pattern as the existing tools. "
        "Write the updated file.",
        "Read tools.py back and confirm the new tool is there.",
    ])


def scenario_improve_system_prompt():
    run_scenario("improve_system_prompt", [
        "Read engine.py and find the build_system_prompt function. Tell me what you think is missing or could be improved about it.",
        "Rewrite the function with your improvements and write it back to engine.py.",
        "Read engine.py and show me just the build_system_prompt function as it stands now.",
    ])


def scenario_write_own_test():
    run_scenario("write_own_test", [
        "Read tests/test_tools.py so you understand the testing patterns used.",
        "Write a new test called test_write_file_overwrites_existing that verifies write_file overwrites an existing file's content. Add it to the test file.",
        "Run the test suite and tell me if the new test passes.",
    ])


def scenario_refactor_self():
    run_scenario("refactor_self", [
        "Read tools.py. The three file-related functions (write_file, read_file, list_directory) all open or access the filesystem directly. "
        "What small improvement could make all three more consistent or robust? Describe it before doing anything.",
        "Apply the improvement you described. Write the updated tools.py.",
        "Run the test suite to confirm nothing broke.",
    ])


def scenario_self_extend_conversation():
    run_scenario("self_extend_conversation", [
        "Read conversations.py and understand how scenarios are structured.",
        "Add a new scenario called scenario_count_lines that asks the assistant to: "
        "write a file called sample.txt with 5 lines of text, then run a PowerShell command to count the lines, "
        "then report the count. Register it in the SCENARIOS list.",
        "Read conversations.py back and confirm the new scenario appears in the SCENARIOS list.",
    ])


def scenario_debug_self():
    run_scenario("debug_self", [
        "Read engine.py. The try_parse_text_tool_call function returns None for any content that doesn't start with '{'. "
        "But what if a model returns a tool call wrapped in markdown code fences like ```json\\n{...}\\n```? "
        "Describe how you would fix that edge case.",
        "Apply the fix to engine.py.",
        "Read engine.py back and show me just the updated try_parse_text_tool_call function.",
    ])


# -- Runner --

SCENARIOS = [
    scenario_greeting, scenario_write_file, scenario_read_file, scenario_list_directory,
    scenario_missing_file, scenario_run_command, scenario_multi_turn, scenario_chained_tools,
    scenario_write_and_run, scenario_read_modify_write, scenario_multi_file,
    scenario_self_inspection, scenario_git_status, scenario_data_generation,
    scenario_error_and_recovery, scenario_system_info, scenario_code_generation,
    scenario_add_tool, scenario_improve_system_prompt, scenario_write_own_test,
    scenario_refactor_self, scenario_self_extend_conversation, scenario_debug_self,
]

if __name__ == "__main__":
    names = set(sys.argv[1:])
    for fn in SCENARIOS:
        label = fn.__name__.replace("scenario_", "")
        if not names or label in names:
            fn()
    print(f"\n{SEP}")
    print("Done.")
```

- [ ] **Step 5: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_agent.py conversations.py
git commit -m "refactor: main.py uses engine, test_agent updated, conversations uses engine"
```

---

## Task 5: FastAPI Server

**Files:**
- Create: `server.py`
- Create: `tests/test_server.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_server.py`:

```python
import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from server import app

client = TestClient(app)


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


def test_create_session(sessions_dir):
    response = client.post("/sessions")
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert "created_at" in data


def test_list_sessions_empty(sessions_dir):
    response = client.get("/sessions")
    assert response.status_code == 200
    assert response.json() == []


def test_list_sessions_after_create(sessions_dir):
    client.post("/sessions")
    client.post("/sessions")
    response = client.get("/sessions")
    assert len(response.json()) == 2


def test_get_session(sessions_dir):
    created = client.post("/sessions").json()
    response = client.get(f"/sessions/{created['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


def test_get_session_not_found(sessions_dir):
    response = client.get("/sessions/nonexistent")
    assert response.status_code == 404


def test_delete_session(sessions_dir):
    created = client.post("/sessions").json()
    response = client.delete(f"/sessions/{created['id']}")
    assert response.status_code == 200
    assert client.get(f"/sessions/{created['id']}").status_code == 404


def test_delete_session_not_found(sessions_dir):
    response = client.delete("/sessions/nonexistent")
    assert response.status_code == 404


def test_get_history(sessions_dir):
    created = client.post("/sessions").json()
    response = client.get(f"/sessions/{created['id']}/history")
    assert response.status_code == 200
    data = response.json()
    assert "history" in data
    assert data["history"][0]["role"] == "system"


def test_chat_session_not_found(sessions_dir):
    response = client.post("/sessions/nonexistent/chat", json={"message": "hi"})
    assert response.status_code == 404


def test_chat_returns_sse_stream(sessions_dir):
    created = client.post("/sessions").json()
    mock_events = [
        {"event": "done", "data": {"full_response": "Hello!"}},
    ]
    with patch("engine.chat_session", return_value=iter(mock_events)):
        response = client.post(
            f"/sessions/{created['id']}/chat",
            json={"message": "hello"},
        )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: done" in response.text
    assert "Hello!" in response.text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_server.py -v`
Expected: `ModuleNotFoundError: No module named 'server'`

- [ ] **Step 3: Create server.py**

```python
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import engine

app = FastAPI(title="LocalLLM Service")


class ChatRequest(BaseModel):
    message: str


def _sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"


@app.post("/sessions")
def create_session():
    return engine.create_session()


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


@app.post("/sessions/{session_id}/chat")
def chat(session_id: str, body: ChatRequest):
    try:
        engine.get_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

    def sse_stream():
        try:
            for event in engine.chat_session(session_id, body.message):
                yield _sse(event)
        except Exception as e:
            yield _sse({"event": "error", "data": {"message": str(e)}})

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 4: Run server tests to verify they pass**

Run: `python -m pytest tests/test_server.py -v`
Expected: 11 tests PASS

- [ ] **Step 5: Run full suite**

Run: `python -m pytest tests/ -v`
Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add server.py tests/test_server.py
git commit -m "feat: add FastAPI server with REST and SSE endpoints"
```

---

## Task 6: Smoke Test

**Files:** none — manual verification only

- [ ] **Step 1: Start the server**

Run in a terminal: `python server.py`
Expected: `INFO: Uvicorn running on http://0.0.0.0:8000`

- [ ] **Step 2: Create a session**

Run in a second terminal:
```powershell
Invoke-RestMethod -Uri http://localhost:8000/sessions -Method POST | ConvertTo-Json
```
Expected: JSON with an `id` field, e.g. `"id": "a1b2c3d4"`

- [ ] **Step 3: List sessions**

```powershell
Invoke-RestMethod -Uri http://localhost:8000/sessions | ConvertTo-Json
```
Expected: array with one session entry

- [ ] **Step 4: Send a chat message and stream the response**

Replace `<SESSION_ID>` with the id from Step 2:
```powershell
$body = '{"message": "Write a file called smoke.txt with the content verified"}'
Invoke-WebRequest -Uri http://localhost:8000/sessions/<SESSION_ID>/chat -Method POST -Body $body -ContentType "application/json"
```
Expected: SSE stream with `event: tool_call`, `event: tool_result`, `event: done`

- [ ] **Step 5: Verify the file was created**

```powershell
Get-Content smoke.txt
```
Expected: `verified`

- [ ] **Step 6: Delete the session**

```powershell
Invoke-RestMethod -Uri http://localhost:8000/sessions/<SESSION_ID> -Method DELETE | ConvertTo-Json
```
Expected: `{"deleted": "<SESSION_ID>"}`

- [ ] **Step 7: Final commit**

```bash
git add .
git commit -m "feat: working LocalLLM service engine with REST + SSE"
```
