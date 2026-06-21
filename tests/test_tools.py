import os
import pytest
import tempfile
from tools import write_file, read_file, run_command, list_directory, TOOLS, TOOL_SCHEMAS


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


def test_run_command_kills_tree_on_timeout(monkeypatch):
    """A hanging command that spawned a child must return within the ceiling, not
    block forever on the orphaned child's still-open stdout pipe. PowerShell here
    spawns a python that sleeps 30s; with a 2s ceiling the call must come back in
    well under that 30s (proving the tree was killed and the pipe released)."""
    import time
    import tools as tools_mod
    monkeypatch.setattr(tools_mod, "RUN_COMMAND_TIMEOUT", 2)
    start = time.monotonic()
    result = run_command('python -c "import time; time.sleep(30)"')
    elapsed = time.monotonic() - start
    assert "timed out" in result
    assert elapsed < 15


def test_list_directory_shows_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "subdir").mkdir()
    result = list_directory(str(tmp_path))
    assert "[file] a.txt" in result
    assert "[file] b.txt" in result
    assert "[dir]  subdir" in result or "[dir] subdir" in result


def test_list_directory_empty(tmp_path):
    assert list_directory(str(tmp_path)) == "(empty)"


def test_tools_registry_has_all_tools():
    assert "write_file" in TOOLS
    assert "read_file" in TOOLS
    assert "run_command" in TOOLS
    assert "list_directory" in TOOLS
    assert TOOLS["write_file"] is write_file
    assert TOOLS["read_file"] is read_file
    assert TOOLS["run_command"] is run_command
    assert TOOLS["list_directory"] is list_directory


def test_tool_schemas_count():
    assert len(TOOL_SCHEMAS) == 4


def test_tool_schemas_structure():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {"write_file", "read_file", "run_command", "list_directory"}
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "description" in schema["function"]
        assert "parameters" in schema["function"]
        assert "required" in schema["function"]["parameters"]
