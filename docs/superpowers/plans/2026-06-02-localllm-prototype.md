# LocalLLM Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI app that lets the user chat with a local Ollama model and have it take real actions on the PC (write files, read files, run PowerShell commands).

**Architecture:** Two files — `tools.py` defines the tool functions and their JSON schemas, `main.py` runs the agent loop that sends messages to Ollama, dispatches tool calls, and feeds results back. Conversation history accumulates in memory for full-session context.

**Tech Stack:** Python 3.12, `ollama` library, `pytest` for tests, `qwen2.5-coder:14b` model via Ollama at `http://localhost:11434`

---

## File Map

| File | Responsibility |
|---|---|
| `requirements.txt` | Pin `ollama` and `pytest` |
| `tools.py` | Tool functions + `TOOLS` registry + `TOOL_SCHEMAS` list |
| `main.py` | `dispatch_tool_call()` + `run()` agent loop |
| `tests/test_tools.py` | Unit tests for tool functions, registry, schemas |
| `tests/test_agent.py` | Unit tests for `dispatch_tool_call` |

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `tests/__init__.py` (empty)

- [ ] **Step 1: Create requirements.txt**

```
ollama>=0.4.0
pytest>=8.0.0
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: both packages install without error

- [ ] **Step 3: Verify ollama import works**

Run: `python -c "import ollama; print('ok')"`
Expected: prints `ok`

- [ ] **Step 4: Create tests package**

Create an empty file at `tests/__init__.py` (no content needed).

- [ ] **Step 5: Commit**

```bash
git add requirements.txt tests/__init__.py
git commit -m "chore: project setup with ollama and pytest"
```

---

## Task 2: Tool Functions, Registry, and Schemas

**Files:**
- Create: `tools.py`
- Create: `tests/test_tools.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_tools.py`:

```python
import os
import pytest
import tempfile
from tools import write_file, read_file, run_command, TOOLS, TOOL_SCHEMAS


def test_write_file_creates_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.txt")
        result = write_file(path, "hello world")
        assert os.path.exists(path)
        assert "Written" in result


def test_write_file_content():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.txt")
        write_file(path, "hello world")
        with open(path) as f:
            assert f.read() == "hello world"


def test_read_file_returns_content():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.txt")
        with open(path, "w") as f:
            f.write("test content")
        assert read_file(path) == "test content"


def test_run_command_returns_output():
    result = run_command("echo hello")
    assert "hello" in result


def test_tools_registry_has_all_tools():
    assert "write_file" in TOOLS
    assert "read_file" in TOOLS
    assert "run_command" in TOOLS
    assert TOOLS["write_file"] is write_file
    assert TOOLS["read_file"] is read_file
    assert TOOLS["run_command"] is run_command


def test_tool_schemas_count():
    assert len(TOOL_SCHEMAS) == 3


def test_tool_schemas_structure():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {"write_file", "read_file", "run_command"}
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "description" in schema["function"]
        assert "parameters" in schema["function"]
        assert "required" in schema["function"]["parameters"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_tools.py -v`
Expected: `ModuleNotFoundError: No module named 'tools'`

- [ ] **Step 3: Implement tools.py**

Create `tools.py`:

```python
import subprocess


def write_file(path: str, content: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Written to {path}"


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def run_command(command: str) -> str:
    print(f"► running: {command}")
    result = subprocess.run(
        ["powershell", "-Command", command],
        capture_output=True,
        text=True,
    )
    output = result.stdout.strip()
    if result.stderr.strip():
        output += f"\nSTDERR: {result.stderr.strip()}"
    return output or "(no output)"


TOOLS = {
    "write_file": write_file,
    "read_file": read_file,
    "run_command": run_command,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file at the given path. Creates the file if it does not exist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "Text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and return the full text contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a PowerShell command on the user's PC and return stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "PowerShell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_tools.py -v`
Expected: all 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add tools.py tests/test_tools.py
git commit -m "feat: add tool functions, registry, and schemas"
```

---

## Task 3: dispatch_tool_call

**Files:**
- Create: `main.py` (partial — dispatch function only)
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_agent.py`:

```python
import json
import pytest
from unittest.mock import MagicMock
from main import dispatch_tool_call


def test_dispatch_write_file(tmp_path):
    tool_call = MagicMock()
    tool_call.function.name = "write_file"
    path = str(tmp_path / "out.txt")
    tool_call.function.arguments = json.dumps({"path": path, "content": "hello"})

    result = dispatch_tool_call(tool_call)

    assert "Written" in result
    with open(path) as f:
        assert f.read() == "hello"


def test_dispatch_read_file(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("world", encoding="utf-8")

    tool_call = MagicMock()
    tool_call.function.name = "read_file"
    tool_call.function.arguments = json.dumps({"path": str(path)})

    result = dispatch_tool_call(tool_call)
    assert result == "world"


def test_dispatch_unknown_tool():
    tool_call = MagicMock()
    tool_call.function.name = "nonexistent_tool"
    tool_call.function.arguments = json.dumps({})

    result = dispatch_tool_call(tool_call)
    assert "Unknown tool" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_agent.py -v`
Expected: `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Create main.py with dispatch_tool_call only**

Create `main.py`:

```python
import json
from tools import TOOLS, TOOL_SCHEMAS


def dispatch_tool_call(tool_call) -> str:
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    print(f"► calling {name}({', '.join(f'{k}={repr(v)}' for k, v in args.items())})")
    if name not in TOOLS:
        return f"Unknown tool: {name}"
    return TOOLS[name](**args)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_agent.py -v`
Expected: all 3 tests PASS

- [ ] **Step 5: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: all 11 tests PASS

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_agent.py
git commit -m "feat: add dispatch_tool_call with tests"
```

---

## Task 4: Agent Loop

**Files:**
- Modify: `main.py` — add `run()` function and `__main__` entry point

- [ ] **Step 1: Replace main.py with the complete final version**

Overwrite `main.py` with:

```python
import json
import ollama
from tools import TOOLS, TOOL_SCHEMAS

MODEL = "qwen2.5-coder:14b"


def dispatch_tool_call(tool_call) -> str:
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    print(f"► calling {name}({', '.join(f'{k}={repr(v)}' for k, v in args.items())})")
    if name not in TOOLS:
        return f"Unknown tool: {name}"
    return TOOLS[name](**args)


def run():
    print("LocalLLM ready. Type 'exit' to quit.\n")
    history = []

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

        history.append({"role": "user", "content": user_input})

        while True:
            response = ollama.chat(
                model=MODEL,
                messages=history,
                tools=TOOL_SCHEMAS,
            )
            message = response.message
            history.append(message)

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    result = dispatch_tool_call(tool_call)
                    history.append({"role": "tool", "content": result})
            else:
                print(f"\nAssistant: {message.content}\n")
                break


if __name__ == "__main__":
    run()
```

- [ ] **Step 2: Verify existing tests still pass**

Run: `python -m pytest tests/ -v`
Expected: all 11 tests PASS (the import of `ollama` at module level inside `run()` won't affect tests that only call `dispatch_tool_call`)

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add agent loop with tool-call support"
```

---

## Task 5: Smoke Test

**Files:** none — manual verification only

- [ ] **Step 1: Make sure Ollama is running**

Run: `ollama list`
Expected: `qwen2.5-coder:14b` appears in the list. If not, run `ollama pull qwen2.5-coder:14b` and wait for download.

- [ ] **Step 2: Start the app**

Run: `python main.py`
Expected: prints `LocalLLM ready. Type 'exit' to quit.` and shows `You:` prompt

- [ ] **Step 3: Say hello**

Type: `hello`
Expected: model responds with a greeting

- [ ] **Step 4: Ask it to write a file**

Type: `write a text file called hello.txt in the current directory with the content "it works"`
Expected:
- Prints `► calling write_file(...)` 
- Model confirms the file was written

- [ ] **Step 5: Verify the file exists**

In a separate terminal run: `python -m pytest tests/ -v` (all still pass)
And: `Get-Content hello.txt` (in PowerShell)
Expected: prints `it works`

- [ ] **Step 6: Exit cleanly**

Type: `exit`
Expected: prints `Goodbye.` and returns to shell

- [ ] **Step 7: Final commit**

```bash
git add .
git commit -m "feat: working localllm prototype with file and command tools"
```
