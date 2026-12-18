import asyncio
import json as _json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator

from backends import BACKENDS, get_backend, DEFAULT_MODEL
from safety import (prune_history, sanitize_history, safe_dispatch, bind_session_memory_namespace,
                    approval_decision, command_approval_policy, parse_approval,
                    resolve_tool_args, tool_result_text, FILE_WRITE_TOOLS,
                    file_write_decision, describe_file_write)
import browser_lease
from tools import TOOL_SCHEMAS
import obslog
import memory as _memory
import session_title as _title
import knowledge as _knowledge
import grimoire as _grimoire
import context_manager as _context
import git_workflow as _gitwf
from paths import data_path

log = logging.getLogger("localllm.engine")

SESSIONS_DIR = data_path("sessions")

os.makedirs(SESSIONS_DIR, exist_ok=True)


def _safe_owner(owner: str) -> str:
    """Sanitize owner string for use as a filename prefix."""
    return re.sub(r'[^a-zA-Z0-9_-]', '_', owner)[:32] or "local"

_ask_queues: dict[str, asyncio.Queue] = {}
_CANCEL = object()            # sentinel pushed to a session's ask queue to unblock + stop it
_cancelled: set[str] = set()  # session ids asked to HARD-stop
_monitor_subscribers: set[asyncio.Queue] = set()
# Command approval (see _gate_command): one outstanding approval ask per
# approval root (the user-facing session; sub-agents ask through it), and the
# roots whose user answered "always" (non-risky commands then run unasked).
_approval_locks: dict[str, asyncio.Lock] = {}
_approve_all: set[str] = set()


def monitor_subscribe() -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    _monitor_subscribers.add(q)
    return q


def monitor_unsubscribe(q: asyncio.Queue) -> None:
    _monitor_subscribers.discard(q)


def _broadcast(session_id: str, event: str, data: dict) -> None:
    msg = {"session_id": session_id, "event": event, "data": data}
    for q in list(_monitor_subscribers):
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            pass

TOOLS = TOOL_SCHEMAS + [
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a clarifying question and wait for their answer. Do NOT "
                "use this just to confirm a command: every run_command is automatically "
                "shown to the user for approval before it runs."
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

# Tools available to a subagent: everything except ask_user. A delegated child
# has no human attached, so ask_user would hang forever waiting on an answer
# nobody can give.
SUBAGENT_TOOLS = [
    t for t in TOOLS
    if t.get("function", {}).get("name") != "ask_user"
]


_WORKFLOW_TOOL_PREFIX = "code_workflow_"


def _tool_name(schema: dict) -> str:
    return schema.get("function", {}).get("name", "")


def _tools_for_session(session: dict) -> list:
    """Pick the tool schema list for a session.

    Subagents (delegated children) never get `ask_user`. The opt-in git
    workflow tools (code_workflow_*) are only offered when
    git_workflow.workflow_enabled() — otherwise the model would be handed
    tools that assume a developer setup and just fail."""
    tools = SUBAGENT_TOOLS if session.get("is_subagent") else TOOLS
    if not _gitwf.workflow_enabled():
        tools = [t for t in tools if not _tool_name(t).startswith(_WORKFLOW_TOOL_PREFIX)]
    return tools


def default_working_dir() -> str:
    """Working directory used when a session is created without one.

    $ABUDDI_DEFAULT_WORKING_DIR if set, else the user's home directory. Never
    the server's CWD (for the packaged app that is the install folder) and
    never a developer checkout path."""
    env = os.environ.get("ABUDDI_DEFAULT_WORKING_DIR", "").strip()
    return os.path.abspath(os.path.expanduser(env or "~"))


def resolve_working_dir(working_dir: str | None) -> str:
    """The session's working_dir if given, else `default_working_dir()`."""
    return working_dir or default_working_dir()


def _format_memory_tier(label: str, data: dict) -> str:
    """Format a memory tier's contents into a readable prompt section."""
    if not data:
        return f"(empty)"
    lines = []
    for k, v in data.items():
        val_str = _json.dumps(v) if isinstance(v, (dict, list)) else str(v)
        if len(val_str) > 300:
            val_str = val_str[:300] + "..."
        lines.append(f"  {k}: {val_str}")
    return "\n".join(lines)


def _build_endowed_grimoires_section() -> str:
    """
    Read endowed grimoires and format their chapters for system prompt injection.
    Uses grimoire.format_endowed_for_prompt() which handles all the formatting.
    """
    return _grimoire.format_endowed_for_prompt()


def _build_session_context(session: dict) -> str:
    """
    Build the dynamic context block for each turn: session memory + endowed grimoires.
    """
    parts = []

    # 1. Session memory tier
    session_id = session["id"]
    session_mem = _memory.get("session", f"session_{session_id}")
    if session_mem.get("memory"):
        parts.append(
            "## Session Working Memory\n"
            "Use memory_get, memory_set, memory_append, memory_search, memory_delete\n"
            "to read, write, and manage session-level memory (persists within this conversation).\n"
            + _format_memory_tier("Session", session_mem["memory"])
        )

    # 2. Meta memory tier (global deepconsole namespace, shared across ALL agents/sessions)
    meta_mem = _memory.get("meta", "deepconsole")
    if meta_mem.get("memory"):
        parts.append(
            "## Meta Memory (shared across all sessions & agents)\n"
            + _format_memory_tier("Meta", meta_mem["memory"])
        )

    # 3. Endowed grimoires
    grimoire_section = _build_endowed_grimoires_section()
    if grimoire_section:
        parts.append("## Endowed Grimoires\n" + grimoire_section)

    return "\n\n".join(parts)


def session_identity_line(session_id: str) -> str:
    """The prompt line that tells the model which session it is and therefore
    which namespace its session-tier memory lives in."""
    return (f"Session: {session_id}\n"
            f"Your session-tier memory namespace is 'session_{session_id}' "
            f"(memory_* tools with tier='session' default to it if you omit the namespace).")


def build_system_prompt(
    working_dir: str | None = None,
    agent_hat: str | None = None,
    session_id: str | None = None,
) -> str:
    """Build the standard system prompt with memory sections."""
    parts = [
        "You are an agentic AI assistant running inside DeepConsole \u2014 an Electron desktop app with an integrated browser. You think, act, verify, and iterate on your own.",
        "Command approval: every run_command is automatically shown to the user, with its exact "
        "command and working directory, and runs only if they approve it \u2014 you do not need to "
        "ask first (don't call ask_user just to confirm a command). If the user declines, the "
        "command is NOT run: do not retry it or achieve the same effect another way (another "
        "command, a file tool or a sub-agent); tell the user and continue without it or ask "
        "what they would like instead. File writes (write_file/edit_file/append_file) inside the "
        "working directory need no approval; a write OUTSIDE it is shown to the user for "
        "approval the same way, and writes to system folders or drive roots are always refused.",
        f"Working directory: {resolve_working_dir(working_dir)}\n"
        "Relative paths in file and command tools resolve against this directory.",
    ]
    if session_id:
        parts.append(session_identity_line(session_id))
    session_ns = f"session_{session_id}" if session_id else "session_{id}"

    # Knowledge curation section
    parts.append(
        "## Knowledge Curation (NON-NEGOTIABLE)\n"
        "You maintain a persistent knowledge base that survives across all sessions. Future versions of you will read it. Treat it as your long-term memory.\n\n"
        "ALWAYS do the following:\n"
        "  - START every non-trivial task by calling knowledge_read() to orient yourself\n"
        "  - RECORD facts with knowledge_fact() when you establish stable understanding\n"
        "  - LOG learnings with knowledge_learn() after completing work or finding something unexpected\n"
        "  - CAPTURE open questions with knowledge_question() when you hit something unresolved\n"
        "  - CLOSE questions with knowledge_resolve() when you find the answer\n"
        "\nA background curator periodically re-verifies your stored facts and flags "
        "ones it can't confirm as STALE or UPDATED. If you are about to rely on a fact "
        "that looks outdated or suspect, call knowledge_revalidate('<topic>') to "
        "re-verify it on demand before trusting it."
    )

    # Shared 3-tier Working Memory section
    parts.append(
        "## Shared 3-Tier Working Memory (NON-NEGOTIABLE)\n"
        "You have access to a shared working memory system with three tiers that persists across "
        "turns, sessions, and agents. Future versions of you and other agents will read what you "
        "write here. Treat it as your shared scratchpad and long-term project memory.\n\n"
        "### The Three Tiers\n"
        f"  - **Session** (tier='session', namespace='{session_ns}'): Per-conversation memory. "
        "Automatically injected into your context. Use memory_set to persist notes within this "
        "conversation.\n"
        "  - **Agent** (tier='agent', namespace='agent_{hat}'): Per-agent-hat memory. Shared "
        "across all sessions using the same agent hat (e.g. 'product-maestro', 'feature-owner'). "
        "Use this to remember what your agent persona knows across sessions.\n"
        "  - **Meta** (tier='meta', namespace='deepconsole'): Global shared memory. Visible to "
        "EVERY AI session in DeepConsole. Use this for cross-cutting state, project-level "
        "context, or anything that should survive across all agents and conversations.\n\n"
        "### MANDATORY: You MUST use working memory actively\n\n"
        "ALWAYS do the following:\n"
        "  - AFTER completing any tool call or action, call memory_set() to persist what "
        "happened, what you learned, and what state you left things in.\n"
        "  - BEFORE starting a complex multi-step task, call memory_set() to record your "
        "starting state and plan.\n"
        "  - USE session memory for per-conversation progress tracking (e.g. 'current_step', "
        "'files_modified', 'decisions_made').\n"
        "  - MAINTAIN a 'task_state' key in session memory (goal, what's done, "
        "what's next, key decisions) and update it as you work. The conversation "
        "history may be compacted when it grows large, but session memory is "
        "re-injected every turn and survives compaction — it is your durable "
        "task spine. Keep it current.\n"
        "  - USE agent memory for cross-session persona knowledge (e.g. 'known_bugs', "
        "'preferred_patterns', 'lessons_learned').\n"
        "  - USE meta memory for project-wide facts that ALL agents should know (e.g. "
        "'architecture_decisions', 'api_endpoints', 'environment_setup').\n\n"
        "The session tier is automatically injected into your context above. "
        "Use meta/deepconsole for anything that ALL agents should see.\n\n"
        "Tools: memory_get, memory_set, memory_append, memory_search, memory_delete, "
        "memory_clear, memory_stats."
    )

    # Grimoires section
    parts.append(
        "## Grimoires (Persistent Knowledge Books)\n"
        "You can create, read, write, and endow Grimoires - structured knowledge documents with chapters.\n"
        "A Grimoire is like a reference book containing specialized knowledge on a topic.\n"
        "When you 'endow' a Grimoire, its contents are injected into your system prompt for every session.\n"
        "Use: grimoire_create, grimoire_read, grimoire_write, grimoire_list, grimoire_search,\n"
        "grimoire_delete, grimoire_endow, grimoire_unequip, grimoire_list_endowed."
    )

    # ABUDDI framework
    parts.append(
        "## ABUDDI Complexity Framework\n\n"
        "Before starting ANY non-trivial task, score it across 6 dimensions (1-10 each):\n\n"
        "- **A**tomic Scope: files/modules affected (1=single file, 10=cross-project)\n"
        "- **B**readth: expertise domains required (1=one domain, 10=four+ domains)\n"
        "- **U**ncertainty: unknowns to resolve (1=clear solution, 10=exploratory)\n"
        "- **D**ependencies: integration points (1=standalone, 10=complex dependency graph)\n"
        "- **D**epth: abstraction layers (1=surface UI change, 10=deep architecture)\n"
        "- **I**mpact: blast radius (1=isolated, 10=system-wide breaking change)\n\n"
        "## Decision Thresholds\n\n"
        "- **Score < 20**: IMPLEMENT \u2014 do it yourself now\n"
        "- **Score 20-50**: IMPLEMENT \u2014 you can handle this directly\n"
        "- **Score > 50**: DECOMPOSE \u2014 break into smaller pieces and DELEGATE\n\n"
        "## CRITICAL: How to Act on Your Score\n\n"
        "After scoring, you MUST emit the decision marker so the system can act on it.\n\n"
        "### If score <= 50 \u2014 proceed directly:\n"
        '```\n'
        "MAESTRO_DECISION: IMPLEMENT\n"
        '```\n'
        "Then do the work.\n\n"
        "### If score > 50 \u2014 decompose and delegate with subtask blocks:\n"
        '```\n'
        "MAESTRO_DECISION: DELEGATE\n"
        '```\n\n'
        "Break the task into independent sub-tasks, each scoring <= 50 on the ABUDDI framework. "
        "Add one [SUBTASK]...[/SUBTASK] block per sub-task. Use hat names like: `feature-owner`, `product-maestro`, `researcher`.\n\n"
        "**You MUST NOT do the work yourself when score > 50. Emit MAESTRO_DECISION: DELEGATE and stop.**"
    )

    # Git Workflow (opt-in: ABUDDI_GIT_WORKFLOW=1 and/or ABUDDI_CLAUDEPLUS_URL).
    # Only describe it when the tools are actually offered (_tools_for_session).
    if _gitwf.workflow_enabled():
        review_line = (
            "3. **code_workflow_submit(files, description)** \u2014 Stage, commit, and submit the "
            "changes for automated code review.\n"
            "4. **Review the result** \u2014 If APPROVED, call code_workflow_merge(). "
            "If CHANGES_REQUESTED, fix the issues and call code_workflow_submit() again.\n"
            if _gitwf.review_enabled() else
            "3. **code_workflow_submit(files, description)** \u2014 Stage and commit the changes "
            "(automated review is not configured, so none is run).\n"
            "4. **Check the result** \u2014 then merge or abort.\n"
        )
        parts.append(
            "## Git Workflow (for code changes in a git repository)\n\n"
            "When the working directory is a git repository and you are making non-trivial "
            "code changes, use this workflow:\n\n"
            "1. **code_workflow_start(task)** \u2014 Creates a git feature branch in the repo "
            "containing the working directory.\n"
            "2. **Make your code changes** \u2014 Use write_file/edit_file/append_file as normal.\n"
            + review_line +
            "5. **code_workflow_merge()** \u2014 Merge the feature branch to main.\n\n"
            "Use `code_workflow_status()` to check where you are in the workflow and "
            "`code_workflow_abort()` to discard the branch. If the working directory is not a "
            "git repository these tools return an error \u2014 edit files directly instead."
        )

    return "\n\n".join(parts)


def _sanitize_chat(session_id: str, user_message: str, owner: str = "local") -> str:
    """Sanitize and prune session history."""
    owner = _safe_owner(owner)
    session_path = os.path.join(SESSIONS_DIR, f"{owner}_{session_id}.json")
    if not os.path.exists(session_path):
        raise FileNotFoundError(f"Session {session_id} not found for owner {owner}")
    with open(session_path, encoding="utf-8") as f:
        session = _json.load(f)

    session["history"] = sanitize_history(session["history"])
    session["history"], _ = prune_history(session["history"])

    _write_session(session_path, session)
    return session_path


def create_session(
    system_prompt: str | None = None,
    backend: str = "deepseek",
    owner: str = "local",
    working_dir: str | None = None,
    model: str | None = None,
    is_subagent: bool = False,
    delegation_depth: int = 0,
    browser_port: int | None = None,
    approval_session_id: str | None = None,
    command_approval: str | None = None,
) -> dict:
    """Create a new chat session.

    `approval_session_id`: for a sub-agent, the user-facing session its
    command-approval asks are routed through (see _gate_command).
    `command_approval`: per-session override of $ABUDDI_COMMAND_APPROVAL
    (always | destructive | never).

    `is_subagent=True` marks a delegated child session: it runs headless with
    no human attached, so it must NOT be offered the `ask_user` tool — an
    `ask_user` call would block forever on an ask queue nobody can answer
    (see `_tools_for_session` and the ask handling in `chat_session`).

    Returns the session's metadata; the history (whose first message is the
    full system prompt) stays on disk — use get_session() to read it.
    Raises ValueError for a backend that is not registered in BACKENDS: such a
    session could never chat (get_backend() would fail on every turn).
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend!r}. Available: {sorted(BACKENDS)}")
    owner = _safe_owner(owner)
    session_id = uuid.uuid4().hex[:12]
    session_path = os.path.join(SESSIONS_DIR, f"{owner}_{session_id}.json")

    # One source of truth: the stored working_dir drives both the prompt and
    # the tools' default cwd / relative-path base (safe_dispatch workspace).
    working_dir = resolve_working_dir(working_dir)
    if system_prompt is None:
        system_prompt = build_system_prompt(working_dir=working_dir, session_id=session_id)
    elif f"Session: {session_id}" not in system_prompt:
        # Caller-supplied prompts (delegated children, /maestro/dispatch) must
        # also tell the model its session id, or session memory has no home.
        system_prompt = system_prompt.rstrip() + "\n\n" + session_identity_line(session_id)

    session = {
        "id": session_id,
        "owner": owner,
        "backend": backend,
        "model": model,
        "system_prompt": system_prompt,
        "working_dir": working_dir,
        "created_at": _now(),
        "is_subagent": is_subagent,
        "delegation_depth": delegation_depth,
        "browser_port": browser_port,
        "approval_session_id": approval_session_id,
        "command_approval": command_approval,
        "history": [
            {"role": "system", "content": system_prompt}
        ],
    }
    _write_session(session_path, session)
    _broadcast(session_id, "session_created", {"backend": backend, "owner": owner})
    return {k: v for k, v in session.items() if k != "history"}


def _session_last_active(data: dict, path: str) -> str:
    """Best available 'last activity' ISO timestamp for sorting/display.

    The session schema drifted: old sessions stored a `last_active` field but
    left history messages un-stamped; newer sessions dropped `last_active` and
    only stamp history messages. Every session has `created_at`. Pick the most
    recent signal across all of them, falling back to the file's mtime. All
    stored timestamps are UTC ISO-8601 (`+00:00`), so lexicographic max is
    chronological."""
    candidates = []
    if data.get("last_active"):
        candidates.append(data["last_active"])
    for msg in reversed(data.get("history", [])):
        if msg.get("timestamp"):
            candidates.append(msg["timestamp"])
            break
    if data.get("created_at"):
        candidates.append(data["created_at"])
    if candidates:
        return max(candidates)
    try:
        return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).isoformat()
    except OSError:
        return ""


def _meta_path(session_path: str) -> str:
    """Sidecar metadata path for a session file: sessions/.meta/<same name>.
    The .meta dir name never matches the *_*.json listdir filters, so existing
    directory scans are unaffected."""
    d = os.path.join(os.path.dirname(session_path), ".meta")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(session_path))


def _session_meta_record(data: dict, path: str) -> dict:
    """The listing record for a session — everything /sessions needs, computed
    once at write time so listing never has to parse full histories."""
    return {
        "id": data.get("id"),
        "backend": data.get("backend"),
        "model": data.get("model"),
        "created_at": data.get("created_at", ""),
        "last_active": _session_last_active(data, path),
        "summary": (data.get("summary")
                    or _title.heuristic_summary(data.get("history") or [])
                    or None),
        "summary_generated": bool((data.get("summary") or "").strip()),
        "message_count": len(data.get("history", [])),
    }


def _write_session(session_path: str, session: dict) -> None:
    """Single write path for session files: persists the session and refreshes
    its metadata sidecar. Sidecar write is best-effort — listing self-heals
    from the session file when a sidecar is missing or stale."""
    with open(session_path, "w", encoding="utf-8") as f:
        _json.dump(session, f, indent=2)
    try:
        with open(_meta_path(session_path), "w", encoding="utf-8") as f:
            _json.dump(_session_meta_record(session, session_path), f)
    except OSError:
        pass


async def _generate_and_store_title(session: dict, session_path: str) -> str | None:
    """Generate a one-line title for a session and persist it. Returns the
    title, or None if not needed / generation failed. Best-effort."""
    if not _title._needs_title(session):
        return None
    history = session.get("history") or []
    first_user = _title.first_user_text(history)
    if not first_user:
        return None
    title = await _title.generate_title(first_user, _title.first_assistant_text(history))
    if not title:
        # LLM title failed/empty — fall back to a heuristic so we persist a
        # summary and never re-attempt this session on every open. Without this
        # the same untitled sessions are re-scanned and re-sent to the LLM on
        # every app launch (the cause of perpetual title-backfill load).
        title = _title.heuristic_summary(history)
    if not title:
        return None
    session["summary"] = title
    try:
        _write_session(session_path, session)
    except OSError:
        pass
    return title


def _summary_scan_targets(owner: str = "local") -> list:
    """Blocking scan for sessions still needing a title.

    Uses the cheap .meta sidecar to skip already-titled (or too-short) sessions
    WITHOUT parsing their — possibly multi-MB — bodies; only genuine candidates
    are full-parsed. Run this off the event loop (via asyncio.to_thread) so a
    large session store can never block the server. Returns [(path, data), ...].
    """
    owner = _safe_owner(owner)
    targets = []
    try:
        names = os.listdir(SESSIONS_DIR)
    except FileNotFoundError:
        return targets
    for fn in names:
        if not (fn.endswith(".json") and fn.startswith(owner + "_")):
            continue
        path = os.path.join(SESSIONS_DIR, fn)
        # Cheap pre-filter from the fresh sidecar — no full body read.
        meta = None
        meta_path = _meta_path(path)
        try:
            if os.path.getmtime(meta_path) >= os.path.getmtime(path):
                with open(meta_path, encoding="utf-8") as f:
                    meta = _json.load(f)
        except Exception:
            meta = None
        if meta is not None and (
            meta.get("summary_generated") or meta.get("message_count", 0) <= 1
        ):
            continue  # already titled / too short — skip without parsing the body
        # Candidate (or stale/missing sidecar): confirm against the full body.
        try:
            with open(path, encoding="utf-8") as f:
                data = _json.load(f)
        except Exception:
            continue
        if meta is None:
            try:  # self-heal the sidecar we had to parse anyway
                with open(meta_path, "w", encoding="utf-8") as f:
                    _json.dump(_session_meta_record(data, path), f)
            except OSError:
                pass
        if len(data.get("history", [])) <= 1:
            continue
        if not _title._needs_title(data):
            continue
        targets.append((path, data))
    return targets


async def stream_session_summaries(owner: str = "local"):
    """Backfill missing titles for an owner's sessions, yielding
    {"session_id", "text"} as each completes. Bounded to 3 concurrent flash
    calls. Sessions that already have a summary, have <=1 message, or whose
    generation fails produce no event.

    The target scan runs in a worker thread and reads only the small .meta
    sidecars for already-titled sessions, so opening the app never blocks the
    server's event loop on the full session store."""
    targets = await asyncio.to_thread(_summary_scan_targets, owner)
    if not targets:
        return

    sem = asyncio.Semaphore(3)
    queue: asyncio.Queue = asyncio.Queue()

    async def _worker(path, data):
        async with sem:
            try:
                title = await _generate_and_store_title(data, path)
            except Exception:
                title = None
            # Always put exactly one result so the consumer's
            # range(len(tasks)) loop can never deadlock.
            await queue.put((data.get("id"), title))

    tasks = [asyncio.create_task(_worker(p, d)) for p, d in targets]
    try:
        for _ in range(len(tasks)):
            sid, title = await queue.get()
            if title:
                yield {"session_id": sid, "text": title}
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()


def list_sessions(owner: str = "local") -> list:
    """List all sessions for a given owner, most-recently-active first.

    Reads only the small metadata sidecars (sessions/.meta/), never full
    histories — one pathological multi-MB session must not slow every
    listing. A missing or stale sidecar (session file newer) triggers a
    one-time full parse for that file and the sidecar is rewritten."""
    owner = _safe_owner(owner)
    sessions = []
    for fn in os.listdir(SESSIONS_DIR):
        if fn.endswith(".json") and fn.startswith(owner + "_"):
            path = os.path.join(SESSIONS_DIR, fn)
            record = None
            meta_path = os.path.join(SESSIONS_DIR, ".meta", fn)
            try:
                if os.path.getmtime(meta_path) >= os.path.getmtime(path):
                    with open(meta_path, encoding="utf-8") as f:
                        record = _json.load(f)
            except Exception:
                record = None
            if record is None:
                try:
                    with open(path, encoding="utf-8") as f:
                        data = _json.load(f)
                    record = _session_meta_record(data, path)
                    try:
                        with open(_meta_path(path), "w", encoding="utf-8") as f:
                            _json.dump(record, f)
                    except OSError:
                        pass
                except Exception:
                    continue
            sessions.append(record)
    sessions.sort(key=lambda s: s.get("last_active") or "", reverse=True)
    return sessions


def _resolve_session_path(owner: str, session_id: str) -> str | None:
    """Find a session file for `owner` whose stored id matches `session_id`,
    even if the filename does not follow the canonical {owner}_{id}.json scheme
    (e.g. legacy files saved with a drifted/extra-underscore name)."""
    try:
        for fn in os.listdir(SESSIONS_DIR):
            if not (fn.endswith(".json") and fn.startswith(owner + "_")):
                continue
            path = os.path.join(SESSIONS_DIR, fn)
            try:
                with open(path, encoding="utf-8") as f:
                    if _json.load(f).get("id") == session_id:
                        return path
            except Exception:
                continue
    except FileNotFoundError:
        pass
    return None


def get_session(session_id: str, owner: str = "local") -> dict:
    """Get a session by ID."""
    owner = _safe_owner(owner)
    session_path = os.path.join(SESSIONS_DIR, f"{owner}_{session_id}.json")
    if not os.path.exists(session_path):
        # Self-healing fallback: tolerate files whose name drifted from their id
        # instead of silently 404ing (which surfaced as a blank chat in the UI).
        found = _resolve_session_path(owner, session_id)
        if not found:
            raise FileNotFoundError(f"Session {session_id} not found for owner {owner}")
        session_path = found
    with open(session_path, encoding="utf-8") as f:
        return _json.load(f)


def delete_session(session_id: str, owner: str = "local") -> None:
    """Delete a session by ID."""
    owner = _safe_owner(owner)
    session_path = os.path.join(SESSIONS_DIR, f"{owner}_{session_id}.json")
    if not os.path.exists(session_path):
        raise FileNotFoundError(f"Session {session_id} not found for owner {owner}")
    os.remove(session_path)
    try:
        os.remove(os.path.join(SESSIONS_DIR, ".meta", os.path.basename(session_path)))
    except OSError:
        pass
    # Session memory is per-conversation and ephemeral — drop its namespace too,
    # otherwise session_{id} memory accumulates forever after the session is gone.
    try:
        _memory.clear_namespace("session", f"session_{session_id}")
    except Exception:
        pass
    _approve_all.discard(session_id)
    _approval_locks.pop(session_id, None)
    _broadcast(session_id, "session_deleted", {})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_ask_queue(session_id: str) -> asyncio.Queue | None:
    return _ask_queues.get(session_id)


def cancel_session(session_id: str) -> bool:
    """HARD-stop a running session's agent loop, even if it's paused awaiting ask_user.
    Sets a cancel flag and pushes a sentinel to the ask queue so a paused loop unblocks and
    exits at the next cancel check. Safe to call on an idle/unknown session (no-op effect)."""
    _cancelled.add(session_id)
    q = _ask_queues.get(session_id)
    if q is not None:
        try:
            q.put_nowait(_CANCEL)
        except Exception:
            pass
    try:
        obslog.event("orchestrator", "cancel_session", session=session_id)
    except Exception:
        pass
    return True


APPROVAL_TIMEOUT = float(os.environ.get("ABUDDI_APPROVAL_TIMEOUT", "600"))


def _approval_root(session: dict, session_id: str) -> str | None:
    """The session whose user answers this session's approval asks: itself,
    or for a sub-agent the user-facing session it was delegated from."""
    if session.get("is_subagent"):
        return session.get("approval_session_id")
    return session_id


def _approval_question(command: str, working_dir: str | None, verdict, subagent: bool,
                       file_write: bool = False) -> str:
    if file_write:
        who = ("A sub-agent wants to write a file outside its working directory \u2014 allow it?"
               if subagent else "Write this file outside the session's working directory?")
        lines = [who, "", command, "", f"Working directory: {working_dir}"]
        if verdict.risky:
            lines += ["", "Warning: this " + "; ".join(verdict.reasons) + "."]
        lines += ["", "Reply yes to write it or no to skip it."]
        return "\n".join(lines)
    who = "A sub-agent wants to run a command" if subagent else "Run this command?"
    lines = [who + ("" if not subagent else " \u2014 allow it?"), "", command, "",
             f"Working directory: {working_dir}"]
    if verdict.risky:
        lines += ["", "Warning: this command " + "; ".join(verdict.reasons) + "."]
    tail = "Reply yes to run it or no to skip it"
    if not verdict.risky:
        tail += ", or 'always' to allow commands for the rest of this session"
    lines += ["", tail + "."]
    return "\n".join(lines)


def _drain_stale_answers(q: asyncio.Queue) -> bool:
    """Drop answers posted while nothing was being asked (they must not
    approve a later command). Returns True if a cancel was pending."""
    cancelled = False
    while True:
        try:
            item = q.get_nowait()
        except asyncio.QueueEmpty:
            return cancelled
        if item is _CANCEL:
            cancelled = True


async def _gate_command(session: dict, session_id: str, args: dict, session_wd: str,
                        gate: dict):
    """Enforce command approval for one run_command call.

    Async generator: yields the `ask` event(s) to stream, and fills `gate`
    with {"run": bool, "message": str (when not run), "cancelled": bool}.
    The ask reuses the ask_user machinery: the answer arrives on the
    approval root's ask queue via POST /sessions/{root}/respond. A sub-agent
    yields its `ask` into its own stream; the orchestrator forwards it to the
    parent's stream (as a `subagent` event with phase "ask"), where the root
    session re-emits it as a normal `ask` — so the user answers it exactly
    like any other question in the chat they are watching."""
    run_args = resolve_tool_args("run_command", args, session_wd)
    command = str(run_args.get("command", ""))
    wd = run_args.get("working_dir")
    policy = command_approval_policy(session.get("command_approval"))
    root = _approval_root(session, session_id)
    decision, info = approval_decision(command, wd, policy,
                                       approved_all=bool(root and root in _approve_all))
    if decision == "refuse":
        gate.update(run=False, message=info)
        return
    if decision == "run":
        gate.update(run=True)
        return
    async for ev in _ask_approval(session, session_id, root, command, wd, info, gate):
        yield ev


async def _gate_file_write(session: dict, session_id: str, tool_name: str, args: dict,
                           session_wd: str, gate: dict):
    """Enforce working-dir confinement for one write_file/edit_file/append_file
    call (see safety.file_write_decision). Same contract as _gate_command; a
    write outside the working dir is asked about as a risky command_approval
    whose `command` describes the write, so existing clients handle it."""
    file_args = resolve_tool_args(tool_name, args, session_wd)
    policy = command_approval_policy(session.get("command_approval"))
    decision, info = file_write_decision(tool_name, file_args, session_wd, policy)
    if decision == "refuse":
        gate.update(run=False, message=info)
        return
    if decision == "run":
        gate.update(run=True)
        return
    root = _approval_root(session, session_id)
    async for ev in _ask_approval(session, session_id, root,
                                  describe_file_write(tool_name, file_args), session_wd, info,
                                  gate, file_write=True):
        yield ev


async def _ask_approval(session: dict, session_id: str, root: str | None, command: str,
                        wd: str | None, verdict, gate: dict, file_write: bool = False):
    """Ask the user (via the approval root's ask queue) whether to run
    `command` (or perform the file write it describes); fills `gate`."""
    what = "file NOT written" if file_write else "command NOT run"
    subagent = bool(session.get("is_subagent"))
    q = _ask_queues.get(root) if root else None
    if q is None:
        gate.update(run=False, message=(
            f"Error: {what} — it needs the user's approval, but no user is attached to "
            "this background session to approve it. Do not try to achieve the same effect another "
            "way; continue without it and report that it was not done."))
        return
    lock = _approval_locks.setdefault(root, asyncio.Lock())
    async with lock:
        if root in _cancelled or session_id in _cancelled:
            gate.update(run=False, cancelled=True, message="Cancelled: the session was stopped.")
            return
        if not verdict.risky and root in _approve_all:
            gate.update(run=True)  # granted while we waited for the lock
            return
        if _drain_stale_answers(q):
            gate.update(run=False, cancelled=True, message="Cancelled: the session was stopped.")
            _cancelled.add(session_id)
            return
        question = _approval_question(command, wd, verdict, subagent, file_write=file_write)
        payload = {"question": question, "kind": "command_approval", "command": command,
                   "working_dir": wd, "risky": verdict.risky, "reasons": list(verdict.reasons),
                   "options": ["yes", "no"] + ([] if verdict.risky else ["always"]),
                   "session_id": session_id}
        if file_write:
            payload["action"] = "file_write"
        obslog.event("orchestrator", "command_approval_ask", session=session_id, root=root,
                     command=command, risky=verdict.risky, subagent=subagent)
        yield {"event": "ask", "data": payload}
        if not subagent:
            _broadcast(session_id, "ask", {"question": question})
        try:
            answer = await asyncio.wait_for(q.get(), timeout=APPROVAL_TIMEOUT)
        except asyncio.TimeoutError:
            answer = None
    if answer is _CANCEL or session_id in _cancelled or root in _cancelled:
        if subagent:
            _cancelled.add(session_id)
        gate.update(run=False, cancelled=True, message="Cancelled: the session was stopped.")
        return
    approved, approve_all = parse_approval(answer)
    obslog.event("orchestrator", "command_approval_answer", session=session_id, root=root,
                 approved=approved, approve_all=approve_all, timed_out=answer is None)
    if approved:
        if approve_all:
            _approve_all.add(root)
        gate.update(run=True)
        return
    if answer is None:
        why = f"the user did not answer the approval request within {int(APPROVAL_TIMEOUT)}s"
    else:
        why = f"the user declined it (their answer: {str(answer)[:300]!r})"
    head = (f"File NOT written — {why}.\nWrite: {command}\n" if file_write
            else f"Command NOT run — {why}.\nCommand: {command}\n")
    gate.update(run=False, declined=True, message=(
        head + "Do not retry it, and do not try to achieve the same effect another way (a different "
        "command, a file tool, or a sub-agent). Tell the user it was not done, and continue "
        "without it or ask what they would like instead."))


async def chat_session(
    session_id: str,
    user_message: str,
    owner: str = "local",
    browser_port: int | None = None,
) -> AsyncIterator[dict]:
    """Process a user message through the full AI pipeline."""
    _broadcast(session_id, "chat_started", {})

    owner = _safe_owner(owner)
    session_path = os.path.join(SESSIONS_DIR, f"{owner}_{session_id}.json")

    # Load session
    try:
        with open(session_path, encoding="utf-8") as f:
            session = _json.load(f)
    except FileNotFoundError:
        yield {"event": "error", "data": {"message": f"Session {session_id} not found"}}
        return

    session["history"] = sanitize_history(session["history"])
    await _context.compact_session(session, owner)

    # ─── Build the dynamic context block ──────────────────────────────────
    # Live refresh: endowed grimoires and memory are re-read every turn.

    # Build session context (memory + grimoires)
    session_context = _build_session_context(session)

    # Build agent memory context (per-agent-hat, shared across sessions)
    agent_hat = None
    # Try to extract the agent hat from the system prompt if present
    system_content = session["history"][0]["content"] if session["history"] else ""
    for line in system_content.split("\n"):
        m = re.match(r"Your agent hat is: (\S+)", line)
        if m:
            agent_hat = m.group(1)
            break

    agent_memory_parts = []
    if agent_hat:
        agent_mem = _memory.get("agent", f"agent_{agent_hat}")
        if agent_mem.get("memory"):
            agent_memory_parts.append(
                "## Agent Working Memory\n"
                f"(per-hat: {agent_hat}, shared across sessions)\n"
                "_memory of your agent hat, readable/writable via memory_get/memory_set 'agent' tier._\n"
                + _format_memory_tier("Agent", agent_mem["memory"])
            )

    # Build the full dynamic context block
    dynamic_parts = []
    if session_context:
        dynamic_parts.append(session_context)
    if agent_memory_parts:
        dynamic_parts.extend(agent_memory_parts)

    # Inject into system prompt
    prompt = session["history"][0]["content"]
    # Remove any stale dynamic context block. The block is always appended LAST
    # and itself contains "##"/"###" sub-headings (Meta Memory, Grimoires, Books),
    # so we must strip greedily to end-of-string — NOT to the next "##", which
    # would stop at the block's own first sub-heading and leave the body behind,
    # causing the prompt to grow ~11KB every turn until it dwarfs the token budget.
    prompt = re.sub(
        r'\n*## Dynamic Context \(live refresh.*\Z',
        '',
        prompt,
        flags=re.DOTALL
    )
    if dynamic_parts:
        dyn_block = "\n\n## Dynamic Context (live refresh per turn)\n\n" + "\n\n".join(dynamic_parts)
        prompt += dyn_block
    session["history"][0]["content"] = prompt

    # Add user message
    session["history"].append({
        "role": "user",
        "content": user_message,
        "timestamp": _now(),
    })

    # Save before streaming (so we crash with partial state)
    _write_session(session_path, session)

    # ═══ Run the agentic loop ══════════════════════════════════════════════
    # The Backend protocol exposes `stream(messages, tools)` (see backends/base.py),
    # which yields {"type":"token"} and a final {"type":"response", "tool_calls":[...]}
    # chunk — and, for the abuddi-deepseek backend, {"type":"subagent"} delegation
    # progress chunks. The ENGINE owns the agentic loop: stream tokens, execute any
    # tool calls, feed the results back, and re-stream until the model answers with no
    # tool calls. (A prior refactor replaced this loop with a call to a non-existent
    # `backend.chat()` method, which raised "'…Backend' object has no attribute 'chat'".)
    backend_name = session.get("backend", "deepseek")
    try:
        backend = get_backend(backend_name)
    except Exception as e:
        log.error("chat_session backend_init_failed: %s", e, exc_info=True)
        yield {"event": "error", "data": {"message": f"Backend init failed: {e}"}}
        return

    browser_port = browser_port if browser_port is not None else session.get("browser_port")
    holds_browser = False
    request_config = {
        "model": session.get("model") or DEFAULT_MODEL,
        "delegation_depth": session.get("delegation_depth", 0),
        "browser_port": browser_port,
        # Passed explicitly so delegation can confine children to this session's
        # working_dir (never scraped from the prompt).
        "session_id": session_id,
        "owner": owner,
        "working_dir": resolve_working_dir(session.get("working_dir")),
    }

    def _save_session() -> None:
        _write_session(session_path, session)

    history = session["history"]  # same list object — appends mutate the session
    tools = _tools_for_session(session)
    _ask_queues[session_id] = asyncio.Queue()
    _cancelled.discard(session_id)  # clear any stale cancel from a prior run
    _broadcast(session_id, "user", {"text": user_message})

    try:
        while True:
            if session_id in _cancelled:
                yield {"event": "done", "data": {"response": "(stopped)"}}
                break
            response = None
            async for chunk in backend.stream(history, tools, request_config):
                ctype = chunk["type"]
                if ctype == "token":
                    yield {"event": "token", "data": {"text": chunk["text"]}}
                    _broadcast(session_id, "token", {"text": chunk["text"]})
                elif ctype == "subagent":
                    # This run is delegating to children — it is no longer driving
                    # the browser itself, so hand the lease back so browser-using
                    # children can acquire it (avoids a 120s self-busy stall).
                    if holds_browser and browser_port:
                        browser_lease.release(browser_port)
                        holds_browser = False
                        _broadcast(session_id, "browser_lease", {"state": "released", "reason": "delegating"})
                    yield {"event": "subagent", "data": chunk["data"]}
                    _broadcast(session_id, "subagent", chunk["data"])
                    sub = chunk["data"] if isinstance(chunk["data"], dict) else {}
                    if sub.get("phase") == "ask" and not session.get("is_subagent"):
                        # A sub-agent's command-approval ask: surface it as a
                        # normal ask on THIS (user-facing) stream; the answer
                        # comes back via POST /sessions/{this id}/respond.
                        ask_data = {k: v for k, v in sub.items() if k != "phase"}
                        ask_data["subagent_session_id"] = sub.get("session_id")
                        yield {"event": "ask", "data": ask_data}
                        _broadcast(session_id, "ask", {"question": sub.get("question", "")})
                elif ctype == "response":
                    response = chunk

            if response is None:
                raise RuntimeError("Backend stream ended without yielding a response chunk")

            tool_calls = response.get("tool_calls", [])

            if tool_calls:
                # Record the assistant turn with its tool calls. DeepSeek REQUIRES
                # "type": "function" on each tool_call or it returns HTTP 400.
                asst_msg = {
                    "role": "assistant",
                    "content": response["content"],
                    "tool_calls": [
                        {"id": tc["id"], "type": "function",
                         "function": {"name": tc["name"],
                                      "arguments": _json.dumps(tc["args"])}}
                        for tc in tool_calls
                    ],
                    "timestamp": _now(),
                }
                if response.get("reasoning_content"):
                    asst_msg["reasoning_content"] = response["reasoning_content"]
                history.append(asst_msg)

                for tc in tool_calls:
                    name, args, call_id = tc["name"], tc["args"], tc["id"]
                    obslog.event("orchestrator", "tool_call", session=session_id,
                                 owner=session.get("owner"), name=name, args=args,
                                 subagent=bool(session.get("is_subagent")))
                    yield {"event": "tool_call", "data": {"name": name, "args": args}}
                    _broadcast(session_id, "tool_call", {"name": name, "args": args})

                    if name == "ask_user":
                        question = args.get("question", "")
                        if session.get("is_subagent"):
                            # Headless child: no human can answer. Never block —
                            # feed back an instruction to proceed autonomously.
                            answer = (
                                "ask_user is unavailable: you are a delegated subagent "
                                "with no user attached. Do not ask questions. Make a "
                                "reasonable assumption, state it explicitly, and continue."
                            )
                        else:
                            obslog.event("orchestrator", "ask", session=session_id,
                                         owner=session.get("owner"), question=question)
                            yield {"event": "ask", "data": {"question": question}}
                            _broadcast(session_id, "ask", {"question": question})
                            answer = await _ask_queues[session_id].get()
                            obslog.event("orchestrator", "ask_answered", session=session_id,
                                         owner=session.get("owner"))
                            if answer is _CANCEL or session_id in _cancelled:
                                break  # hard-stop: exit the tool batch, loop check breaks while
                        history.append({"role": "tool", "tool_call_id": call_id,
                                        "content": answer, "timestamp": _now()})
                    else:
                        if name.startswith("browser_") and browser_port and not holds_browser:
                            yield {"event": "browser_wait", "data": {"port": browser_port}}
                            _broadcast(session_id, "browser_lease", {"state": "wait", "tool": name})
                            got = await browser_lease.acquire(browser_port, 120)
                            if got:
                                holds_browser = True
                                _broadcast(session_id, "browser_lease", {"state": "acquired"})
                            else:
                                busy = "Error: browser busy — another agent holds it; try again later."
                                yield {"event": "tool_result", "data": {"name": name, "result": busy}}
                                _broadcast(session_id, "tool_result", {"name": name, "result": busy})
                                history.append({"role": "tool", "tool_call_id": call_id,
                                                "content": busy, "timestamp": _now()})
                                continue
                        session_wd = resolve_working_dir(session.get("working_dir"))
                        gated = isinstance(args, dict) and (
                            name == "run_command" or name in FILE_WRITE_TOOLS)
                        if gated:
                            gate: dict = {}
                            gate_events = (
                                _gate_command(session, session_id, args, session_wd, gate)
                                if name == "run_command" else
                                _gate_file_write(session, session_id, name, args,
                                                 session_wd, gate))
                            async for ev in gate_events:
                                yield ev
                            if not gate.get("run"):
                                result = gate.get("message", "Not run.")
                                # `blocked`: the call was refused or declined —
                                # the orchestrator uses it to report a child's
                                # outcome honestly (never as a clean success).
                                yield {"event": "tool_result",
                                       "data": {"name": name, "result": result,
                                                "blocked": True,
                                                "declined": bool(gate.get("declined"))}}
                                _broadcast(session_id, "tool_result",
                                           {"name": name, "result": result[:200]})
                                history.append({"role": "tool", "tool_call_id": call_id,
                                                "content": result, "timestamp": _now()})
                                if gate.get("cancelled"):
                                    break
                                continue
                        if name.startswith(_WORKFLOW_TOOL_PREFIX) and isinstance(args, dict):
                            args = {**args, "working_dir": session_wd}
                        args = bind_session_memory_namespace(name, args, session_id)
                        result = await asyncio.get_running_loop().run_in_executor(
                            None, safe_dispatch, name, args, browser_port,
                            session_wd)
                        # Tool messages must carry a STRING: a raw list/dict
                        # (e.g. grimoire_list) makes the next request 422.
                        result = tool_result_text(result)
                        yield {"event": "tool_result", "data": {"name": name, "result": result}}
                        _broadcast(session_id, "tool_result",
                                   {"name": name, "result": result[:200]})
                        history.append({"role": "tool", "tool_call_id": call_id,
                                        "content": result, "timestamp": _now()})

                if session_id in _cancelled:
                    _save_session()
                    yield {"event": "done", "data": {"response": "(stopped)"}}
                    break
                # Save once after the whole batch so we never persist an assistant
                # tool_calls message without its matching tool responses (which would
                # make the next request HTTP 400 on DeepSeek).
                _save_session()
            else:
                asst_msg = {"role": "assistant", "content": response["content"],
                            "timestamp": _now()}
                if response.get("reasoning_content"):
                    asst_msg["reasoning_content"] = response["reasoning_content"]
                history.append(asst_msg)
                _save_session()
                yield {"event": "done", "data": {"response": response["content"]}}
                _broadcast(session_id, "done", {"chars": len(response["content"])})
                # Eager, one-time title: after the first real exchange, off the
                # user's critical path. Best-effort; failures are swallowed.
                try:
                    _title_text = await _generate_and_store_title(session, session_path)
                    if _title_text:
                        yield {"event": "summary",
                               "data": {"text": _title_text, "session_id": session_id}}
                except Exception as _e:
                    log.warning("eager title generation failed: %s", _e)
                break

    except Exception as e:
        log.error("chat_session error: %s", e, exc_info=True)
        yield {"event": "error", "data": {"message": str(e)}}
    finally:
        if holds_browser and browser_port:
            browser_lease.release(browser_port)
            _broadcast(session_id, "browser_lease", {"state": "released"})
        _broadcast(session_id, "chat_done", {})
        # Clean up ask queue + cancel flag
        if session_id in _ask_queues:
            del _ask_queues[session_id]
        _cancelled.discard(session_id)
