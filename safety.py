import logging
import os
import re
from tools import TOOLS

log = logging.getLogger("localllm.safety")

# Compaction TRIGGER (not the model's hard limit). 28k was absurdly small and,
# combined with a giant system prompt, caused whole conversations to be evicted
# every turn. DeepSeek V4's context is far larger, so keep this high enough that
# normal conversations are never compacted. Tunable via env (raise toward the
# model's real limit if you want; higher = more cost/latency per turn).
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "750000"))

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

# An arm must NEVER terminate python/node/uvicorn or the shared servers — doing so
# kills the DeepSeek backend (:8000), the Overmind (:9200), and every sibling arm
# at once (this exact crash took the whole fleet down). Block any process-kill verb
# aimed at those targets, plus blanket killers that nuke everything.
_KILL_VERB_RE = re.compile(r"\b(taskkill|stop-process|pkill|killall|kill)\b", re.IGNORECASE)
_KILL_TARGET_RE = re.compile(
    r"(python|pythonw|node(\.exe)?|uvicorn|server\.py|deepseek|abuddi|overmind|:8000|:9200|port\s*8000|port\s*9200)",
    re.IGNORECASE,
)
_BLANKET_KILL_RE = re.compile(
    r"(/im\s*\*|stop-process\s+-name|killall|get-process\s+(python|node)[^\n]*stop-process)",
    re.IGNORECASE,
)


def _is_process_kill(command: str) -> bool:
    """True if the command would kill python/node/uvicorn or the backend servers."""
    if not _KILL_VERB_RE.search(command):
        return False
    return bool(_KILL_TARGET_RE.search(command) or _BLANKET_KILL_RE.search(command))

# Detect read | write-to-same-file patterns (the style.css catastrophe)
_PIPE_WRITE_RE = re.compile(
    r'(?:Out-File|Set-Content|Add-Content|>>)\s+["\']?([^\s"\'|;]+)',
    re.IGNORECASE,
)
_READ_RE = re.compile(
    r'(?:Get-Content|ReadAllText|ReadAllBytes|ReadAllLines)\s+["\']?([^\s"\'|;,\)]+)',
    re.IGNORECASE,
)


def _normalize_path(p: str) -> str:
    return p.strip("\"'").replace("/", "\\").lower().rstrip("\\")


def _is_self_pipe(command: str) -> bool:
    """Return True if a command reads and writes the same file path."""
    reads = {_normalize_path(m.group(1)) for m in _READ_RE.finditer(command)}
    writes = {_normalize_path(m.group(1)) for m in _PIPE_WRITE_RE.finditer(command)}
    return bool(reads & writes)


def _estimate_tokens(history: list) -> int:
    return sum(len(str(msg.get("content", ""))) for msg in history) // 4


def _is_blocked_command(command: str) -> bool:
    command_lower = command.lower()
    if any(blocked.lower() in command_lower for blocked in BLOCKED_COMMANDS):
        return True
    return _is_process_kill(command)


def safe_dispatch(tool_name: str, args: dict, browser_port: int | None = None,
                  workspace: str | None = None) -> str:
    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}"

    if tool_name.startswith("browser_"):
        args = {**args, "_browser_port": browser_port or 0}

    # Confine the arm to its own workspace: default run_command's cwd there and
    # resolve relative file paths against it. Each arm has its own clone, so this
    # is what keeps parallel PRs collision-free — by default an arm only ever
    # touches its own tree. (Absolute paths still pass through, e.g. to copy .env.)
    # A relative working_dir (e.g. ".") is resolved against the workspace too —
    # otherwise the tool would resolve it against the BACKEND PROCESS cwd.
    if workspace:
        if tool_name in ("run_command", "list_directory"):
            wd = args.get("working_dir")
            if not wd:
                args = {**args, "working_dir": workspace}
            elif not os.path.isabs(wd):
                args = {**args, "working_dir": os.path.join(workspace, wd)}
        elif tool_name in ("read_file", "write_file", "edit_file", "append_file"):
            p = args.get("path", "")
            if p and not os.path.isabs(p):
                args = {**args, "path": os.path.join(workspace, p)}

    if tool_name == "run_command":
        command = args.get("command", "")
        if _is_process_kill(command):
            return ("Error: command blocked — it would terminate python/node or the shared LLM "
                    "backend (:8000) / Overmind (:9200), crashing every arm. Never kill processes by "
                    "name or port; if you must stop something, target only your OWN pid.")
        if _is_blocked_command(command):
            return "Error: command blocked by safety policy"
        if _is_self_pipe(command):
            return (
                "Error: command blocked — reads and writes the same file path. "
                "This creates a feedback loop that can corrupt the file. "
                "Use read_file + write_file tools instead."
            )

    try:
        return TOOLS[tool_name](**args)
    except Exception as e:
        return f"Error: {e}"


_MEMORY_NS_TOOLS = ("memory_get", "memory_set", "memory_append", "memory_delete",
                    "memory_search", "memory_clear")


def bind_session_memory_namespace(tool_name: str, args: dict, session_id: str | None) -> dict:
    """Pin session-tier memory calls to the CALLING session's namespace.

    The model is told to use `session_<id>` but often omits the namespace or
    invents one (`session_current`, `session_math`) that is never injected
    back into its context nor cleaned up on delete. For tier='session' any
    namespace other than `session_<calling id>` is rewritten to it (logged).
    Other tiers, and explicit correct namespaces, pass through unchanged."""
    if (tool_name not in _MEMORY_NS_TOOLS or not session_id or not isinstance(args, dict)
            or str(args.get("tier", "")).strip().lower() != "session"):
        return args
    own = f"session_{session_id}"
    ns = args.get("namespace")
    if ns == own:
        return args
    if ns:
        log.info("%s: session namespace %r rewritten to %r", tool_name, ns, own)
    return {**args, "namespace": own}


def sanitize_history(history: list) -> list:
    """Remove orphaned tool messages that lack a preceding assistant+tool_calls message."""
    result = []
    for msg in history:
        if msg.get("role") == "tool":
            prev = next((m for m in reversed(result) if m["role"] != "system"), None)
            if prev and (
                (prev.get("role") == "assistant" and prev.get("tool_calls"))
                or prev.get("role") == "tool"
            ):
                result.append(msg)
        else:
            result.append(msg)
    return result


def prune_history(history: list) -> tuple[list, bool]:
    """Remove oldest non-system messages until under token budget.
    Returns (pruned_history, was_pruned)."""
    if _estimate_tokens(history) <= MAX_CONTEXT_TOKENS:
        return list(history), False

    pruned = list(history)
    while _estimate_tokens(pruned) > MAX_CONTEXT_TOKENS:
        for i, msg in enumerate(pruned):
            if msg.get("role") != "system":
                pruned.pop(i)
                break
        else:
            break
    return pruned, True
