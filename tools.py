import json
import os
import shutil
import subprocess
import urllib.request
import urllib.error
import knowledge as _knowledge
import memory as _memory
import grimoire as _grimoire
import git_workflow as _gitwf
import obslog
from child_env import scrubbed_env


# ─── Safety: anti-truncation guard ──────────────────────────────────────────
# Files larger than this are protected from accidental shrinking overwrites.
_SHRINK_GUARD_MIN = 800
# An overwrite that drops a protected file below this fraction of its old size
# is treated as an accidental truncation and refused.
_SHRINK_GUARD_RATIO = 0.4


def _strip_bom(text: str) -> str:
    return text[1:] if text and text[0] == "﻿" else text


def _find_repo(start: str) -> str | None:
    base = start if os.path.isdir(start) else (os.path.dirname(os.path.abspath(start)) or ".")
    try:
        r = subprocess.run(
            ["git", "-C", base, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, env=scrubbed_env(),
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _within(path: str, root: str) -> bool:
    p = os.path.normcase(os.path.realpath(path))
    r = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:
        return False


def _git_commit(path: str, message: str) -> bool:
    """Best-effort commit of the changes UNDER directory `path` (an absolute,
    existing directory inside a git repo). Only paths inside `path` are staged
    and committed — never the rest of the repo. Never raises; True if a git
    commit was attempted."""
    try:
        if not path or not os.path.isabs(path) or not os.path.isdir(path):
            return False
        if not _find_repo(path):
            return False
        env = scrubbed_env()
        subprocess.run(["git", "-C", path, "add", "-A", "--", "."],
                       capture_output=True, text=True, env=env)
        subprocess.run(
            ["git", "-C", path, "commit", "-q", "-m", message,
             "--author=DeepSeek AI <ai@deepconsole.local>", "--", "."],
            capture_output=True, text=True, env=env,
        )
        return True
    except Exception:
        return False  # a commit failure must never break the actual tool


def git_checkpoint(working_dir: str | None, message: str,
                   session_root: str | None = None) -> bool:
    """Public: commit pending changes under the session's `working_dir`.

    Called after a sub-agent finishes so each unit of delegated work becomes a
    recoverable commit. Refuses (no-op, returns False) unless `working_dir` is
    an absolute, existing directory inside a git repo — a relative path such
    as "." would otherwise mean the BACKEND PROCESS cwd. If `session_root` is
    given, `working_dir` must also lie inside it.
    """
    if not working_dir or not os.path.isabs(working_dir) or not os.path.isdir(working_dir):
        if working_dir:
            obslog.event("tools", "git_checkpoint_refused", working_dir=working_dir,
                         reason="not an absolute existing directory")
        return False
    if session_root and not _within(working_dir, session_root):
        obslog.event("tools", "git_checkpoint_refused", working_dir=working_dir,
                     session_root=session_root, reason="outside session working dir")
        return False
    return _git_commit(working_dir, message)


def write_file(path: str, content: str) -> str:
    content = _strip_bom(content)
    existed = os.path.exists(path)
    if existed:
        try:
            old = open(path, "r", encoding="utf-8").read()
        except Exception:
            old = ""
        # Anti-truncation guard: refuse a write that shrinks a substantial file
        # to a fraction of its size — the classic "meant to append" disaster.
        if len(old) > _SHRINK_GUARD_MIN and len(content) < _SHRINK_GUARD_RATIO * len(old):
            shutil.copy2(path, path + ".bak")
            return (
                f"REFUSED: write_file would shrink {path} from {len(old)} to {len(content)} "
                f"chars (under {int(_SHRINK_GUARD_RATIO * 100)}% of the original) — this looks "
                f"like an accidental truncation, not an edit, so the file was left unchanged. To "
                f"ADD content use append_file; to change part of the file use edit_file. If the "
                f"user really wants the whole file replaced, ask them to confirm with ask_user "
                f"before doing anything else — do NOT delete, empty or overwrite the file another "
                f"way (run_command, edit_file of the whole content) to get around this check. "
                f"A backup was saved to {path}.bak."
            )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Written to {path}" + (" (overwrote existing)" if existed else "")


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace an exact occurrence of old_string with new_string in a file.

    Preferred over write_file for changing large files: you only send the
    snippet that changes, not the whole file, so the edit never risks being
    truncated by the model's output token limit. old_string must match exactly
    (including whitespace) and appear exactly once, or the edit is refused.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    count = content.count(old_string)
    if count == 0:
        return (
            f"Error: old_string not found in {path}. "
            "It must match the file exactly, including whitespace and indentation."
        )
    if count > 1:
        return (
            f"Error: old_string occurs {count} times in {path} — it must be unique. "
            "Include more surrounding context to make the match unambiguous."
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.replace(old_string, new_string, 1))
    return f"Edited {path} (1 replacement)"


def append_file(path: str, content: str) -> str:
    """Append text to the end of a file, creating it if it does not exist.

    Use this to add a block (e.g. new functions/styles) to a large existing
    file instead of rewriting the whole thing with write_file.
    """
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)
    return f"Appended {len(content)} chars to {path}"


RUN_COMMAND_TIMEOUT = 120  # seconds — hard ceiling so a blocking command can never softlock the agent turn


def _kill_tree(pid: int) -> None:
    """Kill a process AND all its descendants (Windows). Best-effort.

    proc.kill() only kills the direct child (PowerShell). Anything PowerShell
    spawned — e.g. `python -m pytest` — survives as an orphan, and crucially
    keeps the inherited stdout pipe open. taskkill /T walks the whole tree so
    those grandchildren die and the pipe reaches EOF.
    """
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True, timeout=10)
    except Exception:
        pass


def run_command(command: str, working_dir: str | None = None) -> str:
    print(f">> running: {command}")
    obslog.event("tools", "run_command", command=command, working_dir=working_dir)
    # Sessions always reach here with an absolute working_dir (safe_dispatch
    # resolves relative ones against the session workspace). A relative value
    # only arrives from direct callers and resolves against the server's CWD.
    # A missing directory is an error — silently running in the server's CWD
    # instead is how commands escaped the session's working directory.
    resolved_cwd = working_dir
    if resolved_cwd and not os.path.isabs(resolved_cwd):
        resolved_cwd = os.path.join(os.getcwd(), resolved_cwd)
    if resolved_cwd and not os.path.isdir(resolved_cwd):
        return (f"Error: working directory {resolved_cwd!r} does not exist. Create it "
                f"first (e.g. New-Item -ItemType Directory) or use an existing directory.")
    proc = subprocess.Popen(
        # -NonInteractive: cmdlets that would prompt (Remove-Item confirm,
        #   Get-Credential, Read-Host) error out instead of blocking forever.
        # -NoProfile: don't run the user profile (faster, no surprise prompts).
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # stdin=DEVNULL: anything that reads stdin gets immediate EOF and exits
        #   rather than waiting on input that will never come.
        stdin=subprocess.DEVNULL,
        text=True,
        cwd=resolved_cwd,
        # Never hand the model the backend's secrets (DEEPSEEK_API_KEY,
        # ABUDDI_AUTH_TOKEN, ...): see child_env.SECRET_ENV_PATTERNS.
        env=scrubbed_env(),
    )
    try:
        out, err = proc.communicate(timeout=RUN_COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        # Kill the WHOLE tree, not just PowerShell. A bare proc.kill() leaves any
        # grandchild (e.g. a hung `python -m pytest` or a dev server) running and
        # holding the stdout pipe — so a follow-up communicate() would block on
        # EOF forever, re-freezing the agent past the very timeout meant to stop
        # it (the bug this replaces). taskkill /T reaps the children, releasing
        # the pipe so the second communicate() returns promptly.
        _kill_tree(proc.pid)
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        partial = (out or "").strip()
        msg = (
            f"ERROR: command timed out after {RUN_COMMAND_TIMEOUT}s; the whole "
            f"process tree was killed. It likely blocked on interactive input, a "
            f"pager, or a long-running process (a dev server, or a test that reads "
            f"an unbounded stream). Re-run non-interactively, run servers in the "
            f"background, or bound any stream reads with a timeout."
        )
        if partial:
            msg += f"\nPARTIAL OUTPUT:\n{partial}"
        return msg
    output = (out or "").strip()
    if (err or "").strip():
        output += f"\nSTDERR: {err.strip()}"
    return output or "(no output)"


def list_directory(path: str = ".", working_dir: str | None = None) -> str:
    resolved = path if os.path.isabs(path) else os.path.join(working_dir or ".", path)
    entries = os.listdir(resolved)
    lines = []
    for entry in sorted(entries):
        full = os.path.join(resolved, entry)
        tag = "[dir] " if os.path.isdir(full) else "[file]"
        lines.append(f"{tag} {entry}")
    return "\n".join(lines) if lines else "(empty)"


# ─── Knowledge Base Tools ──────────────────────────────────────────────────


def knowledge_read() -> str:
    return _knowledge.read_knowledge()


def knowledge_fact(topic: str, fact: str) -> str:
    return _knowledge.record_fact(topic, fact)


def knowledge_learn(text: str) -> str:
    return _knowledge.record_learning(text)


def knowledge_question(question: str) -> str:
    return _knowledge.record_question(question)


def knowledge_resolve(question: str, answer: str) -> str:
    return _knowledge.resolve_question(question, answer)


def knowledge_delete(topic: str) -> str:
    """
    Delete a fact from the persistent knowledge base by its topic key.
    The fact text is archived as a learning entry so it's not completely lost.
    Returns a message indicating what happened.
    """
    return _knowledge.delete_fact(topic)


def knowledge_list() -> str:
    """
    List all facts in the persistent knowledge base with their metadata
    (created date, last validated, curator status).
    Returns a formatted list.
    """
    facts = _knowledge.list_facts()
    if not facts:
        return "(no facts recorded)"
    lines = [f"Knowledge Base — {len(facts)} fact(s):"]
    for f in facts:
        status_icon = {
            "verified": "✅", "stale": "🗑️", "updated": "🔄",
            "uncertain": "❓", "pending": "⏳", "deleted": "⚰️",
        }.get(f.get("curator_status", "pending"), "📄")
        created = (f.get("created") or "?")[:10]
        validated = (f.get("last_validated") or "never")[:10]
        lines.append(f"  {status_icon} **{f['topic']}**: {f['text'][:120]}")
        lines.append(f"     created: {created} | last validated: {validated} | status: {f.get('curator_status', 'pending')}")
    return "\n".join(lines)


def knowledge_revalidate(topic: str | None = None) -> str:
    """Re-verify knowledge fact(s) against the live codebase via the curator.
    Backed by the knowledge curator (brain_worms._curator_engine / curator.py).
    Pass a `topic` to re-check ONE fact you doubt (fast — one subagent); omit it
    to sweep all stale facts. Returns the verdict(s): VERIFIED / STALE / UPDATED /
    UNCERTAIN."""
    import asyncio
    import curator as _curator
    import knowledge as _knowledge
    import brain_worms as _bw

    engine = getattr(_bw, "_curator_engine", None)
    if engine is None:
        return "Error: curator engine unavailable (the brain-worm scheduler must be started first)."

    def _run(coro):
        # The tool runs in a worker thread (run_in_executor) with no running loop.
        try:
            return asyncio.run(coro)
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

    if topic:
        facts = _knowledge._load().get("facts", {})
        if topic not in facts:
            return f"Error: no fact named {topic!r}."
        v = _run(_curator._revalidate_one_fact(topic, facts[topic], engine))
        return f"{v.get('verdict', '?')}: '{topic}' — {v.get('evidence', '')}".strip()

    records = _run(_curator.revalidate_all_facts(engine))
    if not records:
        return "No facts needed revalidation."
    lines = [f"Revalidated {len(records)} fact(s):"]
    for r in records:
        lines.append(f"  {r.get('verdict', '?')}: '{r.get('topic', '?')}'")
    return "\n".join(lines)


# ─── 3-Tier Working Memory Tools ───────────────────────────────────────────
# Tiers: session (per-conversation), agent (per-hat), meta (global/shared)
# The AI can read, write, search, and append to any tier.


def memory_get(tier: str, namespace: str, key: str = "all") -> str:
    """
    Read memory from a given tier and namespace.
    - tier: 'session' | 'agent' | 'meta'
    - namespace: e.g. 'session_abc123' for sessions, 'agent_product-maestro' for agents, 'deepconsole' for meta
    - key: optional specific key, or 'all' for everything
    Returns a formatted string of all key-value pairs in that namespace.
    """
    result = _memory.get(tier, namespace, None if key == "all" else key)
    data = result.get("memory", {})
    if not data:
        return f"(empty — no memory in {tier}/{namespace})"
    lines = [f"Memory ({tier}/{namespace}):"]
    for k, v in data.items():
        val_str = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
        lines.append(f"  {k}: {val_str[:200]}")
    return "\n".join(lines)


def memory_set(tier: str, namespace: str, key: str, value: str) -> str:
    """
    Store a value in memory at a given tier, namespace, and key.
    Overwrites if the key already exists.
    """
    _memory.set_value(tier, namespace, key, value)
    return f"Stored in {tier}/{namespace}/{key}"


def memory_append(tier: str, namespace: str, key: str, value: str) -> str:
    """
    Append a value to a list at the given key in memory.
    Creates the list if it doesn't exist yet.
    """
    _memory.append_value(tier, namespace, key, value)
    return f"Appended to {tier}/{namespace}/{key}"


def memory_delete(tier: str, namespace: str, key: str) -> str:
    """
    Delete a specific key from memory in the given tier/namespace.
    """
    _memory.delete_key(tier, namespace, key)
    return f"Deleted {tier}/{namespace}/{key}"


def memory_search(tier: str, namespace: str, query: str) -> str:
    """
    Search memory keys and values for a term in the given tier/namespace.
    Returns matching entries.
    """
    result = _memory.search(tier, namespace, query)
    results = result.get("results", {})
    if not results:
        return f"No matches for '{query}' in {tier}/{namespace}"
    lines = [f"Search results in {tier}/{namespace} for '{query}':"]
    for k, v in results.items():
        val_str = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
        lines.append(f"  {k}: {val_str[:200]}")
    return "\n".join(lines)


def memory_clear(tier: str, namespace: str) -> str:
    """
    Clear all memory in the given tier/namespace. Use with caution!
    """
    _memory.clear_namespace(tier, namespace)
    return f"Cleared all memory in {tier}/{namespace}"


def memory_stats() -> str:
    """
    Get stats across all memory tiers — how many namespaces and keys in
    session, agent, and meta tiers.
    """
    stats = _memory.get_stats()
    lines = ["Memory Stats:"]
    for tier, info in stats.items():
        lines.append(f"  {tier}: {info['namespaces']} namespace(s), {info['keys']} key(s)")
    return "\n".join(lines)


# ─── Grimoire Tools ────────────────────────────────────────────────────────
# Persistent, structured knowledge documents the AI can create, read, update,
# delete, search, and endow/unequip for injection into the system prompt.


def grimoire_create(grimoire_id: str, title: str, chapters: list) -> str:
    """
    Create a new grimoire — a structured knowledge document with chapters.
    chapters must be a list of dicts with 'heading' and 'content' keys.
    """
    return _grimoire.create_grimoire(grimoire_id, title, chapters)


def grimoire_read(grimoire_id: str) -> str:
    """
    Read a formatted grimoire by its ID. Returns title, metadata, and all chapters.
    """
    return _grimoire.read_grimoire(grimoire_id)


def grimoire_write(grimoire_id: str, title: str = None, chapters: list = None) -> str:
    """
    Update an existing grimoire. Only provided fields (title, chapters) are updated.
    chapters must be a list of dicts with 'heading' and 'content' keys.
    """
    return _grimoire.write_grimoire(grimoire_id, title, chapters)


def grimoire_list() -> str:
    """
    List all grimoires with their IDs and titles.
    """
    return _grimoire.list_grimoires()


def grimoire_search(query: str) -> str:
    """
    Search all grimoires by title and chapter content. Returns matching grimoires.
    """
    return _grimoire.search_grimoires(query)


def grimoire_delete(grimoire_id: str) -> str:
    """
    Delete a grimoire by its ID. Also removes it from endowments if endowed.
    """
    return _grimoire.delete_grimoire(grimoire_id)


def grimoire_endow(grimoire_id: str) -> str:
    """
    Endow (equip) a grimoire so its content is injected into the AI's system prompt.
    """
    return _grimoire.endow_grimoire(grimoire_id)


def grimoire_unequip(grimoire_id: str) -> str:
    """
    Unequip a grimoire, removing it from the endowed list so it's no longer injected.
    """
    return _grimoire.unequip_grimoire(grimoire_id)


def grimoire_list_endowed() -> str:
    """
    List all currently endowed grimoires with their IDs and titles.
    """
    return _grimoire.list_endowed()


# ─── Git Workflow Tools (opt-in: branch → commit → optional review → merge) ─
# Only offered to the model when git_workflow.workflow_enabled() (see engine).
# engine.py injects the session's working_dir; every operation runs in the git
# repo containing it.


def code_workflow_start(task: str, working_dir: str | None = None) -> str:
    """
    Start a code workflow: creates a git feature branch in the git repo that
    contains the session's working directory.
    """
    result = _gitwf.start_workflow(task, working_dir=working_dir)
    if "error" in result:
        return f"Error: {result['error']}"
    nxt = ("When done, call code_workflow_submit() to commit and get an automated code review."
           if _gitwf.review_enabled() else
           "When done, call code_workflow_submit() to commit (automated review is not configured).")
    return (
        f"✅ Workflow started on branch '{result['branch']}' (base: {result['base']}) in {result.get('repo')}.\n"
        f"Task: {result['task']}\n\n"
        f"Now make your code changes. {nxt}"
    )


def code_workflow_submit(files: list[str], description: str, working_dir: str | None = None) -> str:
    """
    Stage and commit the given files on the workflow branch, then request an
    automated review if ABUDDI_CLAUDEPLUS_URL is configured (otherwise the
    review step is skipped and that is reported).

    files: list of file paths that were changed
    description: brief description of the changes
    """
    commit_result = _gitwf.stage_and_commit(files, description, working_dir=working_dir)
    if "error" in commit_result:
        return f"Error staging/committing: {commit_result['error']}"

    review_result = _gitwf.request_review(description, working_dir=working_dir)
    if "error" in review_result:
        return f"Committed, but the review failed: {review_result['error']}"

    status = review_result.get("review_status", "unknown")
    review_text = review_result.get("review_text", "(no text)")

    if status == "unavailable":
        return (
            f"✅ Committed on branch '{commit_result.get('branch')}'. "
            f"Code review is unavailable: {review_text}\n\n"
            f"Call `code_workflow_merge()` to merge the branch, or `code_workflow_abort()` to discard."
        )
    if status == "approved":
        return (
            f"✅ **Review APPROVED** your changes.\n\n"
            f"{review_text}\n\n"
            f"Call `code_workflow_merge()` to merge the branch, or `code_workflow_abort()` to discard."
        )
    if status == "changes_requested":
        return (
            f"🔴 **Review requests changes.**\n\n"
            f"{review_text}\n\n"
            f"Make the requested fixes, then call `code_workflow_submit()` again to re-review."
        )
    return f"⚠️ Review status: {status}\n\n{review_text}"


def code_workflow_status(working_dir: str | None = None) -> str:
    """
    Get the current git workflow status — active branch, review status, files changed.
    """
    status = _gitwf.get_workflow_status(working_dir=working_dir)
    if status.get("error") and not status.get("active"):
        return f"Git workflow unavailable: {status['error']}"
    if not status.get("active") and not status.get("is_in_workflow"):
        return "No active workflow. Call `code_workflow_start()` to begin."

    lines = ["📋 Git Workflow Status:"]
    lines.append(f"  Repo: {status.get('repo', '?')}")
    lines.append(f"  Branch: {status.get('branch', '?')}")
    lines.append(f"  Active: {status.get('active', False)}")
    lines.append(f"  On workflow branch: {status.get('is_in_workflow', False)}")
    lines.append(f"  Task: {status.get('task', '?')}")
    lines.append(f"  Files changed: {', '.join(status.get('files_changed', [])) or '(none)'}")
    lines.append(f"  Review status: {status.get('review_status', 'none')}"
                 + ("" if status.get("review_enabled") else " (automated review not configured)"))
    if status.get("started_at"):
        lines.append(f"  Started: {status['started_at']}")
    return "\n".join(lines)


def code_workflow_merge(working_dir: str | None = None) -> str:
    """
    Merge the feature branch back to main/master. This finalizes the changes.
    """
    result = _gitwf.merge_branch(working_dir=working_dir)
    if "error" in result:
        return f"Error merging: {result['error']}"
    return (
        f"✅ Merged branch '{result['branch']}' into '{result['merged_into']}'.\n"
        f"The feature branch has been deleted. You are now on {result['merged_into']}."
    )


def code_workflow_abort(working_dir: str | None = None) -> str:
    """
    Abandon the current feature branch and return to main/master.
    ALL uncommitted and committed changes on this branch will be lost.
    """
    result = _gitwf.abort_workflow(working_dir=working_dir)
    if "error" in result:
        return f"Error: {result['error']}"
    return (
        f"🗑️ Abandoned branch '{result['branch']}' and returned to '{result.get('base', 'main')}'.\n"
        f"All changes on that branch have been discarded."
    )


# ─── Browser tools ─────────────────────────────────────────────────────────
# The in-app agent controls the instance's integrated browser through these.
# The browser API port is OS-assigned per instance and injected per chat
# request as `_browser_port` — the LLM never supplies it.

BROWSER_RESULT_CAP = 20000

# Each DeepConsole instance protects its Browser API with its own bearer token,
# sent alongside browser_port on every chat request (see server.chat). Keyed by
# port; the LLM never sees or supplies it.
_BROWSER_TOKENS: dict[int, str] = {}


def register_browser_token(port, token) -> None:
    try:
        port = int(port)
    except (TypeError, ValueError):
        return
    if port > 0 and token:
        _BROWSER_TOKENS[port] = str(token)


def _cap(text: str) -> str:
    if len(text) <= BROWSER_RESULT_CAP:
        return text
    overflow = len(text) - BROWSER_RESULT_CAP
    return (
        text[:BROWSER_RESULT_CAP]
        + f"\n…[+{overflow} chars truncated — refine your selector or read in chunks]"
    )


def _browser_request(port, method, path, payload=None):
    """Call the instance's Browser API. Returns (ok, data, err)."""
    if not port:
        return False, None, "no integrated browser is available for this instance."
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    token = _BROWSER_TOKENS.get(int(port))
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        return False, None, f"browser API returned {e.code}: {detail[:500]}"
    except urllib.error.URLError as e:
        return False, None, (
            f"cannot reach the browser API: {e.reason}. Try browser_open first."
        )
    except OSError as e:
        return False, None, f"browser API request failed: {e}. Try browser_open first."
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return True, {"raw": body}, None
    if isinstance(parsed, dict) and parsed.get("error"):
        return False, None, str(parsed["error"])
    return True, parsed, None


def browser_open(_browser_port=0):
    ok, _data, err = _browser_request(_browser_port, "POST", "/browser/open", {})
    return "ok" if ok else f"Error: {err}"


def browser_navigate(url, _browser_port=0):
    ok, _data, err = _browser_request(_browser_port, "POST", "/browser/navigate", {"url": url})
    return "ok" if ok else f"Error: {err}"


def browser_execute(code, _browser_port=0):
    ok, data, err = _browser_request(_browser_port, "POST", "/browser/execute", {"code": code})
    if not ok:
        return f"Error: {err}"
    result = data.get("result") if isinstance(data, dict) else data
    return _cap("" if result is None else str(result))


def browser_url(_browser_port=0):
    ok, data, err = _browser_request(_browser_port, "GET", "/browser/url")
    if not ok:
        return f"Error: {err}"
    return str(data.get("url", data) if isinstance(data, dict) else data)


def browser_logs(_browser_port=0):
    ok, data, err = _browser_request(_browser_port, "GET", "/browser/logs")
    if not ok:
        return f"Error: {err}"
    # The /browser/logs route wraps the buffer in {"logs": [...]}; unwrap it so
    # the model sees the bare buffer, not the envelope.
    if isinstance(data, dict) and "logs" in data:
        data = data["logs"]
    return _cap(data if isinstance(data, str) else json.dumps(data))


def browser_logs_clear(_browser_port=0):
    ok, _data, err = _browser_request(_browser_port, "POST", "/browser/logs/clear", {})
    return "ok" if ok else f"Error: {err}"


def browser_screenshot(path=None, _browser_port=0):
    """Capture a PNG of the current integrated-browser page. Native — no puppeteer.
    DeepConsole confines output to its own screenshots folder; `path` only
    contributes a file name. The actual path written is returned."""
    ok, data, err = _browser_request(_browser_port, "POST", "/browser/screenshot",
                                     {"path": path} if path else {})
    if not ok:
        return f"Error: {err}"
    if isinstance(data, dict) and data.get("ok"):
        return f"screenshot saved to {data.get('path')}"
    return f"Error: {(data or {}).get('error', 'screenshot failed')}" if isinstance(data, dict) else str(data)


def create_agent(name: str, description: str, systemPrompt: str,
                 role: str = "", expertise=None, decisions=None,
                 outputFormat: str = "markdown") -> str:
    """Create a new agent hat. Returns a short status string."""
    import agent_orchestrator as _ao
    spec = {
        "name": name, "description": description, "systemPrompt": systemPrompt,
        "role": role, "expertise": expertise or [], "decisions": decisions or [],
        "outputFormat": outputFormat,
    }
    try:
        agent = _ao.create_agent(spec)
        return f"Created agent '{agent['id']}'. It is now selectable for delegation."
    except (ValueError, FileExistsError) as e:
        return f"Error creating agent: {e}"


# ─── Tool Registry ─────────────────────────────────────────────────────────

TOOLS = {
    # File & Shell
    "write_file": write_file,
    "edit_file": edit_file,
    "append_file": append_file,
    "read_file": read_file,
    "run_command": run_command,
    "list_directory": list_directory,
    # Integrated browser (per-instance window)
    "browser_open": browser_open,
    "browser_navigate": browser_navigate,
    "browser_execute": browser_execute,
    "browser_url": browser_url,
    "browser_logs": browser_logs,
    "browser_logs_clear": browser_logs_clear,
    "browser_screenshot": browser_screenshot,
    # Knowledge Base (agent-level persistent memory)
    "knowledge_read": knowledge_read,
    "knowledge_fact": knowledge_fact,
    "knowledge_delete": knowledge_delete,
    "knowledge_list": knowledge_list,
    "knowledge_learn": knowledge_learn,
    "knowledge_question": knowledge_question,
    "knowledge_resolve": knowledge_resolve,
    "knowledge_revalidate": knowledge_revalidate,
    # Working Memory (3-tier shared)
    "memory_get": memory_get,
    "memory_set": memory_set,
    "memory_append": memory_append,
    "memory_delete": memory_delete,
    "memory_search": memory_search,
    "memory_clear": memory_clear,
    "memory_stats": memory_stats,
    # Grimoires (structured knowledge documents)
    "grimoire_create": grimoire_create,
    "grimoire_read": grimoire_read,
    "grimoire_write": grimoire_write,
    "grimoire_list": grimoire_list,
    "grimoire_search": grimoire_search,
    "grimoire_delete": grimoire_delete,
    "grimoire_endow": grimoire_endow,
    "grimoire_unequip": grimoire_unequip,
    "grimoire_list_endowed": grimoire_list_endowed,
    # Git Workflow (branch → commit → Claude review → merge)
    "code_workflow_start": code_workflow_start,
    "code_workflow_submit": code_workflow_submit,
    "code_workflow_status": code_workflow_status,
    "code_workflow_merge": code_workflow_merge,
    "code_workflow_abort": code_workflow_abort,
    # Agent Management
    "create_agent": create_agent,
}

TOOL_SCHEMAS = [
    # ── File & Shell ─────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write text content to a file, REPLACING IT ENTIRELY. Creates the file if it "
                "does not exist. Use ONLY for brand-new files or small files. NEVER use write_file "
                "to add to or modify an existing file: to add a block (functions, styles, routes) "
                "use append_file; to change part of a file use edit_file. You must include the "
                "file's COMPLETE intended contents — write_file does not append, so any content "
                "you omit is destroyed. Overwrites that shrink a substantial existing file are "
                "rejected as accidental truncation, and a .bak copy is saved so the original can "
                "be recovered."
            ),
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
            "name": "edit_file",
            "description": (
                "Make a targeted edit to a file by replacing an exact string. PREFER THIS over "
                "write_file when modifying an existing file, especially a large one — you only "
                "send the changed snippet, so the edit can't be truncated by the token limit. "
                "old_string must match the file exactly (including whitespace/indentation) and "
                "appear exactly once; include surrounding context to make it unique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit"},
                    "old_string": {"type": "string", "description": "Exact text to find (must be unique in the file)"},
                    "new_string": {"type": "string", "description": "Text to replace it with"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_file",
            "description": (
                "Append text to the end of a file, creating it if needed. Use to add a block "
                "(new functions, styles, etc.) to a large existing file instead of rewriting "
                "the whole thing with write_file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to append to"},
                    "content": {"type": "string", "description": "Text content to append"},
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
            "description": (
                "Run a PowerShell command on the user's PC and return stdout and stderr. The user "
                "is automatically shown the exact command and asked to approve it before it runs "
                "(you don't need to ask first). If they decline, it is not run: do not retry it or "
                "achieve the same effect another way. Commands that target a drive root, the user "
                "profile or system folders are refused outright."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "PowerShell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and subdirectories at the given path. Defaults to current working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list. Defaults to '.'"},
                },
                "required": [],
            },
        },
    },
    # ── Knowledge Base (agent-level persistent memory) ──────────────────
    {
        "type": "function",
        "function": {
            "name": "knowledge_read",
            "description": "Read the full persistent knowledge base — facts, learnings, and open questions. Call this at the start of any non-trivial task.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_fact",
            "description": "Record a stable fact into the persistent knowledge base. Use when you establish something that should be remembered across all future sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Short label for this fact"},
                    "fact": {"type": "string", "description": "The fact to record"},
                },
                "required": ["topic", "fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_delete",
            "description": "Delete a fact from the persistent knowledge base by its topic key. The deleted text is archived in learnings. Use this when you encounter a fact that is definitively out of date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Topic key of the fact to delete (e.g. 'Memory system gap')"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_list",
            "description": "List all facts in the persistent knowledge base with their metadata (created date, last validated, curator status). Returns a formatted list with status icons.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_learn",
            "description": "Log a learning — something discovered, unexpected, or worth remembering after completing work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The learning to record"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_question",
            "description": "Capture an open question that needs future investigation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to record"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_resolve",
            "description": "Resolve an open question with its answer, and record the answer as a fact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question being resolved (partial match ok)"},
                    "answer": {"type": "string", "description": "The answer"},
                },
                "required": ["question", "answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_revalidate",
            "description": (
                "Re-verify a stored knowledge fact against the live codebase. Pass a "
                "topic to re-check one fact you doubt or that looks stale (fast); omit "
                "it to sweep all stale facts. Returns verdicts (VERIFIED/STALE/UPDATED/"
                "UNCERTAIN)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "The fact topic to re-verify (optional; omit to sweep all stale facts)"},
                },
                "required": [],
            },
        },
    },
    # ── 3-Tier Working Memory (shared across sessions/agents/meta) ──────
    {
        "type": "function",
        "function": {
            "name": "memory_get",
            "description": "Read working memory from a tier and namespace. Returns formatted key-value pairs. Pass key='all' (the default) to dump the entire namespace. Do NOT use 'all' as a namespace — it's not a valid namespace name; use real namespaces like 'session_abc123', 'agent_product-maestro', or 'deepconsole'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Real namespace name, e.g. 'session_<your session id>', 'agent_product-maestro', or 'deepconsole'. Do NOT use 'all' here. For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                    "key": {"type": "string", "description": "Specific key to read, or 'all' (default) for everything in the namespace"},
                },
                "required": ["tier", "namespace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_set",
            "description": "Store a value in working memory at a given tier, namespace, and key. Overwrites if key exists. Use for cross-session and cross-agent shared state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Namespace like 'session_<your session id>', 'agent_product-maestro', or 'deepconsole' For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                    "key": {"type": "string", "description": "Key to store under"},
                    "value": {"type": "string", "description": "Value to store (stringified)"},
                },
                "required": ["tier", "namespace", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_append",
            "description": "Append a value to a list at the given key in working memory. Creates the list if it doesn't exist. Useful for accumulating notes, steps, or events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Namespace like 'session_<your session id>', 'agent_product-maestro', or 'deepconsole' For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                    "key": {"type": "string", "description": "Key for the list to append to"},
                    "value": {"type": "string", "description": "Value to append"},
                },
                "required": ["tier", "namespace", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_delete",
            "description": "Delete a specific key from working memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Namespace like 'session_<your session id>', 'agent_product-maestro', or 'deepconsole' For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                    "key": {"type": "string", "description": "Key to delete"},
                },
                "required": ["tier", "namespace", "key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search working memory keys and values for a term in a given tier/namespace. Use a real namespace name (e.g. 'session_abc123', 'agent_product-maestro', 'deepconsole') — do NOT use 'all' as a namespace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Real namespace name, e.g. 'session_<your session id>', 'agent_product-maestro', or 'deepconsole'. Do NOT use 'all' here. For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                    "query": {"type": "string", "description": "Search term to match against keys and values"},
                },
                "required": ["tier", "namespace", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_clear",
            "description": "CAUTION: Clear ALL memory in the given tier/namespace. Use with care — this is irreversible.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "description": "Memory tier: 'session', 'agent', or 'meta'"},
                    "namespace": {"type": "string", "description": "Namespace to clear, e.g. 'session_<your session id>', 'agent_product-maestro', or 'deepconsole' For tier='session' it always resolves to this conversation's own namespace (see 'Session:' in your system prompt)."},
                },
                "required": ["tier", "namespace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_stats",
            "description": "Get stats across all memory tiers — namespace count and key count per tier (session, agent, meta).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # ── Grimoires (structured knowledge documents) ──────────────────────
    {
        "type": "function",
        "function": {
            "name": "grimoire_create",
            "description": "Create a new grimoire — a structured knowledge document with chapters. chapters must be a list of dicts with 'heading' and 'content' keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "Unique ID for the grimoire (used as filename)"},
                    "title": {"type": "string", "description": "Title of the grimoire"},
                    "chapters": {
                        "type": "array",
                        "description": "List of chapters, each with 'heading' (str) and 'content' (str)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string", "description": "Chapter heading/title"},
                                "content": {"type": "string", "description": "Chapter body text"},
                            },
                            "required": ["heading", "content"],
                        },
                    },
                },
                "required": ["grimoire_id", "title", "chapters"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_read",
            "description": "Read a formatted grimoire by its ID. Returns title, metadata, and all chapters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "ID of the grimoire to read"},
                },
                "required": ["grimoire_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_write",
            "description": "Update an existing grimoire. Only provided fields (title, chapters) are updated. chapters must be a list of dicts with 'heading' and 'content' keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "ID of the grimoire to update"},
                    "title": {"type": "string", "description": "New title (optional, leaves unchanged if omitted)"},
                    "chapters": {
                        "type": "array",
                        "description": "New list of chapters (optional, each with 'heading' and 'content')",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string", "description": "Chapter heading/title"},
                                "content": {"type": "string", "description": "Chapter body text"},
                            },
                            "required": ["heading", "content"],
                        },
                    },
                },
                "required": ["grimoire_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_list",
            "description": "List all grimoires with their IDs and titles.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_search",
            "description": "Search all grimoires by title and chapter content. Returns matching grimoires.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search term to match against grimoire titles and chapter content"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_delete",
            "description": "Delete a grimoire by its ID. Also removes it from endowments if endowed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "ID of the grimoire to delete"},
                },
                "required": ["grimoire_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_endow",
            "description": "Endow (equip) a grimoire so its content is injected into the AI's system prompt for every session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "ID of the grimoire to endow"},
                },
                "required": ["grimoire_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_unequip",
            "description": "Unequip a grimoire, removing it from the endowed list so it's no longer injected into the system prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "grimoire_id": {"type": "string", "description": "ID of the grimoire to unequip"},
                },
                "required": ["grimoire_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grimoire_list_endowed",
            "description": "List all currently endowed grimoires with their IDs and titles.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # ── Git Workflow (opt-in; engine hides these unless enabled) ────
    {
        "type": "function",
        "function": {
            "name": "code_workflow_start",
            "description": "Start a code workflow: creates a git feature branch in the git repo containing the session working directory. Call this before making the changes you want to put on that branch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Description of the task/changes to be made"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_workflow_submit",
            "description": "Stage and commit the specified files on the workflow branch, then request an automated code review if one is configured. Returns APPROVED, CHANGES_REQUESTED, or a note that review is unavailable.",
            "parameters": {
                "type": "object",
                "properties": {
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of file paths that were changed",
                    },
                    "description": {"type": "string", "description": "Brief description of the changes"},
                },
                "required": ["files", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_workflow_status",
            "description": "Get the current git workflow status — active branch, review status, files changed.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_workflow_merge",
            "description": "Merge the feature branch back to main/master (after review approval, when review is configured). This finalizes the changes.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_workflow_abort",
            "description": "Abandon the current feature branch and return to main/master. ALL uncommitted and committed changes on this branch will be lost.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # ── Integrated Browser (per-instance window) ────────────────────────
    {"type": "function", "function": {
        "name": "browser_open",
        "description": "Open the integrated browser window. Use this and the other browser_* tools to control the browser INSTEAD of run_command/curl.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "browser_navigate",
        "description": "Navigate the integrated browser to a URL. Use instead of run_command/curl.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "URL to navigate to"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "browser_execute",
        "description": "Run JavaScript in the integrated browser page and return its result (e.g. 'document.body.innerText'). Use instead of run_command/curl. Large results are truncated at 20k chars.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "JavaScript to evaluate in the page"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "browser_url",
        "description": "Return the integrated browser's current URL.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "browser_logs",
        "description": "Return the integrated browser's captured console log buffer (truncated at 20k chars).",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "browser_logs_clear",
        "description": "Clear the integrated browser's console log buffer.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "browser_screenshot",
        "description": "Capture a PNG screenshot of the current integrated-browser page. Use this to verify a page renders (screenshot-verify) or for user studies — native, no puppeteer/headless needed.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Optional file name for the PNG (e.g. page.png). Screenshots are always saved in DeepConsole's screenshots folder; the tool returns the full path written."}}, "required": []}}},
    {
        "type": "function",
        "function": {
            "name": "create_agent",
            "description": (
                "Create a new specialist agent ('hat') that can be delegated to. "
                "Use when the user asks you to make a new agent/role. The agent "
                "becomes selectable for delegation immediately."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Display name; its id is slugified from this"},
                    "description": {"type": "string", "description": "One-line 'use this agent when…' trigger that the orchestrator matches tasks against"},
                    "systemPrompt": {"type": "string", "description": "The agent's full system prompt / instructions"},
                    "role": {"type": "string", "description": "Short role label (optional)"},
                    "expertise": {"type": "array", "items": {"type": "string"}, "description": "Skill tags (optional)"},
                    "decisions": {"type": "array", "items": {"type": "string"}, "description": "Decision markers the agent may emit, e.g. IMPLEMENT (optional)"},
                    "outputFormat": {"type": "string", "description": "e.g. markdown or json (optional)"},
                },
                "required": ["name", "description", "systemPrompt"],
            },
        },
    },
]
