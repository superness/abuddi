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


# --- process-kill guard: an arm must never kill the shared backend / sibling arms ---
def test_block_taskkill_python():
    assert _is_blocked_command("taskkill /F /IM python.exe") is True


def test_block_taskkill_node():
    assert _is_blocked_command("taskkill /F /IM node.exe") is True


def test_block_stop_process_python():
    assert _is_blocked_command("Stop-Process -Name python -Force") is True


def test_block_pkill_node():
    assert _is_blocked_command("pkill -f node") is True


def test_block_killall_python():
    assert _is_blocked_command("killall python") is True


def test_block_kill_backend_port():
    assert _is_blocked_command("npx kill-port 8000") is True


def test_block_get_process_pipe_stop():
    assert _is_blocked_command("Get-Process python | Stop-Process") is True


def test_allow_targeted_pid_kill():
    # killing your OWN pid (no python/node/port target) stays allowed
    assert _is_blocked_command("taskkill /F /PID 12345") is False


def test_allow_word_containing_kill():
    assert _is_blocked_command("echo skill issue") is False


def test_safe_dispatch_blocks_process_kill():
    result = safe_dispatch("run_command", {"command": "taskkill /F /IM python.exe"})
    assert "blocked" in result and "8000" in result


def test_safe_dispatch_blocked_command():
    result = safe_dispatch("run_command", {"command": "rm -rf /"})
    assert "blocked" in result


# --- per-arm workspace confinement (server-enforced isolation) ---
def test_workspace_defaults_run_command_cwd():
    import tools
    captured = {}
    orig = tools.TOOLS["run_command"]
    tools.TOOLS["run_command"] = lambda command, working_dir=None: captured.update(wd=working_dir) or "ok"
    try:
        safe_dispatch("run_command", {"command": "echo hi"}, workspace=r"C:\github\.arms\arm-0\work")
    finally:
        tools.TOOLS["run_command"] = orig
    assert captured["wd"] == r"C:\github\.arms\arm-0\work"


def test_workspace_does_not_override_explicit_working_dir():
    import tools
    captured = {}
    orig = tools.TOOLS["run_command"]
    tools.TOOLS["run_command"] = lambda command, working_dir=None: captured.update(wd=working_dir) or "ok"
    try:
        safe_dispatch("run_command", {"command": "echo hi", "working_dir": "D:/x"},
                      workspace=r"C:\github\.arms\arm-0\work")
    finally:
        tools.TOOLS["run_command"] = orig
    assert captured["wd"] == "D:/x"


def test_workspace_resolves_relative_file_path(tmp_path):
    ws = str(tmp_path)
    safe_dispatch("write_file", {"path": "sub.txt", "content": "hi"}, workspace=ws)
    assert (tmp_path / "sub.txt").read_text() == "hi"


def test_workspace_leaves_absolute_path_alone(tmp_path):
    target = tmp_path / "abs.txt"
    safe_dispatch("write_file", {"path": str(target), "content": "hi"},
                  workspace=str(tmp_path / "ws"))
    assert target.read_text() == "hi"


# Overwrites are protected by write_file's anti-truncation guard (the old
# per-write git stash is gone): a write that would gut a substantial file is
# refused, the original is left intact and a .bak copy is saved.
def test_safe_dispatch_refuses_truncating_overwrite_and_backs_up(tmp_path):
    target = tmp_path / "test.py"
    original = "x = 1\n" * 300
    target.write_text(original)
    result = safe_dispatch("write_file", {"path": str(target), "content": "x = 1"})
    assert result.startswith("REFUSED")
    assert target.read_text() == original
    assert (tmp_path / "test.py.bak").read_text() == original


def test_safe_dispatch_normal_overwrite_makes_no_backup(tmp_path):
    target = tmp_path / "test.txt"
    target.write_text("hello")
    result = safe_dispatch("write_file", {"path": str(target), "content": "goodbye"})
    assert "Written" in result
    assert target.read_text() == "goodbye"
    assert not (tmp_path / "test.txt.bak").exists()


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


from unittest.mock import patch as _patch


def test_safe_dispatch_injects_browser_port():
    captured = {}

    def fake_navigate(url, _browser_port=0):
        captured["port"] = _browser_port
        return "ok"

    with _patch.dict("safety.TOOLS", {"browser_navigate": fake_navigate}):
        result = safe_dispatch("browser_navigate", {"url": "x"}, browser_port=63847)
    assert result == "ok"
    assert captured["port"] == 63847


def test_safe_dispatch_does_not_inject_for_non_browser(tmp_path):
    # read_file would raise TypeError on an unexpected _browser_port kwarg.
    path = tmp_path / "f.txt"
    path.write_text("hi", encoding="utf-8")
    result = safe_dispatch("read_file", {"path": str(path)}, browser_port=63847)
    assert result == "hi"
