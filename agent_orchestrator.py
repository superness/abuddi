"""
Agent Orchestrator for the Abuddi-Maestro system.

Manages:
  - Agent registry (JSON hat definitions)
  - ABUDDI complexity scoring prompts
  - Sub-agent session creation and dispatch
  - Delegation marker parsing (MAESTRO_DECISION, SUBTASK)
  - Result collection and synthesis
"""

import asyncio
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from paths import data_path, resource_path

log = logging.getLogger("localllm.agent_orchestrator")

# Bundled (read-only) agent definitions ship in RESOURCE_DIR/agents. User-created
# or edited agents live in DATA_DIR/agents and override bundled ones by id. In a
# dev checkout both resolve to the same source folder.
BUNDLED_AGENTS_DIR = resource_path("agents")
AGENTS_DIR = data_path("agents")

# ─── Agent Registry ─────────────────────────────────────────────────────────

_agent_cache: dict[str, dict] | None = None


def _load_agent_dir(directory: str, agents: dict[str, dict], user: bool) -> None:
    if not os.path.isdir(directory):
        return
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(directory, fname)
        try:
            with open(fpath, encoding="utf-8") as f:
                agent = json.load(f)
            agent_id = agent.get("id", fname.replace(".json", ""))
            agent["_file"] = fname
            agent["_user"] = user
            agents[agent_id] = agent
        except Exception as e:
            log.warning("Failed to load agent %s: %s", fpath, e)


def reload_agents() -> dict[str, dict]:
    """Load bundled agent definitions, then user agents (which override by id)."""
    global _agent_cache
    agents: dict[str, dict] = {}
    same_dir = os.path.normcase(os.path.abspath(BUNDLED_AGENTS_DIR)) == os.path.normcase(os.path.abspath(AGENTS_DIR))
    if not same_dir:
        _load_agent_dir(BUNDLED_AGENTS_DIR, agents, user=False)
    _load_agent_dir(AGENTS_DIR, agents, user=True)
    _agent_cache = agents
    return agents


def get_agents() -> dict[str, dict]:
    """Return cached agent registry, refreshing if needed."""
    global _agent_cache
    if _agent_cache is None:
        reload_agents()
    return _agent_cache or {}


def get_agent(agent_id: str) -> dict | None:
    """Get a single agent definition by ID."""
    return get_agents().get(agent_id)


# ─── Agent CRUD ──────────────────────────────────────────────────────────────

BUILTIN_AGENT_IDS = {"sub-ic", "browser_commander", "feature-owner", "product-maestro"}


def slugify(name: str) -> str:
    """Derive an agent id from a display name: lowercase, non-alphanumeric runs
    collapsed to single hyphens, leading/trailing hyphens stripped."""
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower())
    return s.strip("-")


def validate_agent_spec(spec: dict) -> "str | None":
    """Return an error message if the spec is invalid, else None."""
    if not isinstance(spec, dict):
        return "spec must be an object"
    for field in ("name", "description", "systemPrompt"):
        v = spec.get(field)
        if not isinstance(v, str) or not v.strip():
            return f"{field} is required and must be a non-empty string"
    for field in ("expertise", "decisions"):
        v = spec.get(field)
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, str) for x in v)):
            return f"{field} must be a list of strings"
    if spec.get("outputFormat") is not None and not isinstance(spec.get("outputFormat"), str):
        return "outputFormat must be a string"
    return None


def _agent_from_spec(agent_id: str, spec: dict) -> dict:
    """Build the persisted agent dict from a validated spec (no internal keys)."""
    return {
        "id": agent_id,
        "name": spec["name"].strip(),
        "role": (spec.get("role") or "").strip(),
        "description": spec["description"].strip(),
        "systemPrompt": spec["systemPrompt"],
        "expertise": list(spec.get("expertise") or []),
        "decisions": list(spec.get("decisions") or []),
        "outputFormat": spec.get("outputFormat") or "markdown",
    }


def _write_agent_file(agent_id: str, agent: dict, fname=None) -> None:
    os.makedirs(AGENTS_DIR, exist_ok=True)
    clean = {k: v for k, v in agent.items() if not k.startswith("_")}
    with open(os.path.join(AGENTS_DIR, fname or f"{agent_id}.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


def create_agent(spec: dict) -> dict:
    """Validate + persist a new agent, then reload the registry. Raises
    ValueError (invalid / empty slug) or FileExistsError (id already taken)."""
    err = validate_agent_spec(spec)
    if err:
        raise ValueError(err)
    agent_id = slugify(spec["name"])
    if not agent_id:
        raise ValueError("name must contain at least one alphanumeric character")
    if agent_id in get_agents() or os.path.exists(os.path.join(AGENTS_DIR, f"{agent_id}.json")):
        raise FileExistsError(f"agent id {agent_id!r} already exists")
    _write_agent_file(agent_id, _agent_from_spec(agent_id, spec))
    reload_agents()
    return get_agent(agent_id)


def update_agent(agent_id: str, spec: dict) -> dict:
    """Rewrite an existing user agent (id immutable). Raises PermissionError
    (built-in), KeyError (missing), or ValueError (invalid spec)."""
    if agent_id in BUILTIN_AGENT_IDS:
        raise PermissionError(f"{agent_id!r} is a built-in agent and cannot be edited")
    existing = get_agents().get(agent_id)
    if existing is None:
        raise KeyError(agent_id)
    err = validate_agent_spec(spec)
    if err:
        raise ValueError(err)
    # id stays constant; write to the existing file name.
    _write_agent_file(agent_id, _agent_from_spec(agent_id, spec), fname=existing.get("_file"))
    reload_agents()
    return get_agent(agent_id)


def delete_agent(agent_id: str) -> None:
    """Delete a user agent. Raises PermissionError (built-in) or KeyError (missing)."""
    if agent_id in BUILTIN_AGENT_IDS:
        raise PermissionError(f"{agent_id!r} is a built-in agent and cannot be deleted")
    existing = get_agents().get(agent_id)
    if existing is None:
        raise KeyError(agent_id)
    if not existing.get("_user", True):
        raise PermissionError(f"{agent_id!r} is a bundled agent and cannot be deleted")
    fname = existing.get("_file") or f"{agent_id}.json"
    try:
        os.remove(os.path.join(AGENTS_DIR, fname))
    except FileNotFoundError:
        pass
    reload_agents()


def get_agent_system_prompt(agent_id: str, extra_context: str = "") -> str:
    """Build the full system prompt for an agent, including ABUDDI scaffolding."""
    agent = get_agent(agent_id)
    if not agent:
        return ""

    base = agent.get("systemPrompt", "")
    expertise = agent.get("expertise", [])
    decisions = agent.get("decisions", [])
    output_fmt = agent.get("outputFormat", "markdown")

    prompt_parts = [base]

    if extra_context:
        prompt_parts.append(f"\n## Additional Context\n{extra_context}\n")

    if expertise:
        prompt_parts.append(f"\n## Your Expertise\n- " + "\n- ".join(expertise))

    if decisions:
        prompt_parts.append(f"\n## Your Decisions\nYou may return one of: {', '.join(decisions)}")

    prompt_parts.append(f"\n## Output Format\n{output_fmt}")

    prompt_parts.append(
        "\n\n## Tool Protocol\n"
        "You have access to tools. Use them to complete your work. "
        "After finishing, output your decision marker as specified."
    )

    return "\n\n".join(prompt_parts)


def format_agent_menu() -> str:
    """Render the live hat registry as a selection menu the triage LLM can match
    a task against. One line per hat: '- <id>: <description>'. Falls back to the
    hat's `role` when it has no `description`, so the menu never has a blank line."""
    lines = []
    for agent_id, agent in get_agents().items():
        desc = agent.get("description") or agent.get("role") or ""
        lines.append(f"- {agent_id}: {desc}")
    return "\n".join(lines)


def resolve_hat(hat_id: str) -> str:
    """Return hat_id if it is a registered hat, else fall back to the safe leaf
    'sub-ic' (and log the bad pick so it is visible, not silently swallowed)."""
    if hat_id in get_agents():
        return hat_id
    log.warning("requested unknown hat %r — falling back to sub-ic", hat_id)
    return "sub-ic"


# ─── ABUDDI Complexity Scoring ──────────────────────────────────────────────

ABUDDI_SYSTEM_PROMPT = """
## ABUDDI Complexity Framework

Before starting ANY non-trivial task, score it across 6 dimensions (1-10 each):

- **A**tomic Scope: files/modules affected (1=single file, 10=cross-project)
- **B**readth: expertise domains required (1=one domain, 10=four+ domains)
- **U**ncertainty: unknowns to resolve (1=clear solution, 10=exploratory)
- **D**ependencies: integration points (1=standalone, 10=complex dependency graph)
- **D**epth: abstraction layers (1=surface UI change, 10=deep architecture)
- **I**mpact: blast radius (1=isolated, 10=system-wide breaking change)

## Decision Thresholds

- **Score < 20**: IMPLEMENT — do it yourself now.
- **Score >= 20**: DELEGATE — but ONLY by decomposing into 2 or more
  independent subtasks, each a NARROWER slice than the whole.

A delegation to a single agent is INVALID. If a task is complex enough to
delegate, it has separable parts by definition — find them. If you cannot break
it into 2+ genuinely independent parts, then it was NOT delegation-worthy:
re-score it lower and IMPLEMENT it yourself.

## CRITICAL: How to Act on Your Score

After scoring, you MUST emit the decision marker so the system can act on it.

### If score < 20 — proceed directly:
```
MAESTRO_DECISION: IMPLEMENT
```
Then do the work.

### If score >= 20 — decompose into 2+ subtasks and delegate:
```
MAESTRO_DECISION: DELEGATE

[SUBTASK]
{
  "name": "descriptive name for this subtask",
  "hat": "feature-owner",
  "priority": 1,
  "context": "Full description of what this agent should do, with all context needed to work independently.",
  "workingDirectory": "<working_dir>"
}
[/SUBTASK]

[SUBTASK]
{
  "name": "a second, independent subtask (narrower slice of the whole)",
  "hat": "feature-owner",
  "priority": 1,
  "context": "...",
  "workingDirectory": "<working_dir>"
}
[/SUBTASK]
```

Emit at least TWO `[SUBTASK]...[/SUBTASK]` blocks, each a narrower slice than the
parent task. Set "workingDirectory" to the absolute directory the subtask works in;
leave it as "<working_dir>" (or omit it) to use your own session's working directory. Use hat names like: `feature-owner`, `product-maestro`, `researcher`.

**A single SUBTASK block is not a valid delegation.** If you only have one piece
of work, that is an IMPLEMENT, not a DELEGATE — score it < 20 and do it yourself.
You MUST NOT do the work yourself once you emit DELEGATE; emit 2+ subtasks and stop.
"""

# ─── Thinking-mode decision (computed from ABUDDI complexity score) ──────────
# The ABUDDI score ranges 6-60 (six dimensions, 1-10 each). These constants gate
# thinking mode on the work pass. Tunable — Balanced cost posture defaults:
THINKING_THRESHOLD = 12      # score >= -> enable thinking on the work pass
DELEGATE_THRESHOLD = 20      # score >= -> delegate (existing ABUDDI behavior)
MAX_EFFORT_THRESHOLD = 30    # score >= -> reasoning_effort "max" (else "high")
                             # (only reachable on a forced-implement-at-max-depth
                             #  work pass, since score >= 20 normally delegates)
MAX_DELEGATION_DEPTH = 3      # delegated agents may occupy depths 1..3; a session
                             # at depth >= this MUST implement, never delegate.


def decide_thinking(score: "int | None") -> "tuple[bool, str | None]":
    """Map an ABUDDI complexity score (6-60, or None) to a thinking decision.

    Returns (thinking_enabled, reasoning_effort). reasoning_effort is None when
    thinking is disabled, else "high" or "max".
    """
    if score is None or score < THINKING_THRESHOLD:
        return (False, None)
    effort = "max" if score >= MAX_EFFORT_THRESHOLD else "high"
    return (True, effort)


def depth_exhausted(depth: int) -> bool:
    """True when a session at this delegation depth must IMPLEMENT rather than
    delegate further (bounds the product-maestro -> feature-owner -> sub-ic tree)."""
    return depth >= MAX_DELEGATION_DEPTH


def parse_complexity_response(response_text: str) -> dict | None:
    """Extract structured complexity score from LLM response."""
    # Try to extract JSON from code fence
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response_text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find JSON directly
    json_match = re.search(r'\{[\s\S]*"complexity_score"[\s\S]*\}', response_text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ─── Delegation Marker Parsing ──────────────────────────────────────────────

def parse_delegation_markers(response_text: str) -> dict:
    """
    Parse structured delegation markers from an agent's response.

    Returns:
      {
        "decision": "DELEGATE" | "IMPLEMENT" | "SYNTHESIZED" | None,
        "complexity_score": int | None,
        "complexity_breakdown": dict | None,
        "subtasks": [
          {
            "name": str,
            "hat": str,
            "priority": int,
            "context": str,
            "workingDirectory": str,
            "dependencies": list[str]
          }
        ],
        "result": dict | None,
        "raw_response": str
      }
    """
    result = {
        "decision": None,
        "complexity_score": None,
        "complexity_breakdown": None,
        "subtasks": [],
        "result": None,
        "raw_response": response_text,
    }

    # Extract decision
    decision_match = re.search(r'MAESTRO_DECISION:\s*(\w+)', response_text)
    if decision_match:
        result["decision"] = decision_match.group(1).upper()

    # Extract complexity score
    score_match = re.search(r'COMPLEXITY_SCORE:\s*(\d+)(?:/60)?', response_text)
    if score_match:
        result["complexity_score"] = int(score_match.group(1))

    # Extract complexity breakdown lines
    breakdown = {}
    for line in response_text.split('\n'):
        line = line.strip()
        for dim in ["Atomic Scope", "Breadth", "Uncertainty", "Dependencies", "Depth", "Impact"]:
            if line.startswith(f"- {dim}") or line.startswith(f"{dim}"):
                score_m = re.search(r'(\d+)', line)
                if score_m:
                    breakdown[dim.lower().replace(" ", "_")] = {
                        "score": int(score_m.group(1)),
                        "reasoning": line
                    }
    if breakdown:
        result["complexity_breakdown"] = breakdown

    # Extract subtasks
    subtask_pattern = re.compile(
        r'\[SUBTASK\]\s*(\{[\s\S]*?\})\s*\[/SUBTASK\]', re.MULTILINE
    )
    for match in subtask_pattern.finditer(response_text):
        try:
            subtask = json.loads(match.group(1))
            result["subtasks"].append(subtask)
        except json.JSONDecodeError:
            pass

    # Extract the RESULT JSON (the last parseable one). raw_decode handles
    # nested objects — the old non-greedy `\{...?\}` regex stopped at the
    # first `}` and silently returned None for any nested RESULT.
    decoder = json.JSONDecoder()
    for m in re.finditer(r'RESULT:\s*(?=\{)', response_text):
        try:
            obj, _end = decoder.raw_decode(response_text, m.end())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            result["result"] = obj

    return result


# ─── Child outcome classification ───────────────────────────────────────────
# A child's final answer saying it was BLOCKED / could not do the task is a
# failure even when its turn ended cleanly, and a child that had a command or
# file write refused or declined is at best partial.
_BLOCKED_RE = re.compile(r"\bBLOCKED\b")
_FAILURE_TEXT_RE = re.compile(
    r"\b(could ?not|couldn['\u2019]?t|unable to|was not able to|were not able to|"
    r"cannot (complete|proceed|continue)|can['\u2019]?t (complete|proceed|continue)|"
    r"was not run|were not run|not written|did not (run|complete|succeed))\b",
    re.IGNORECASE)
_FAILED_STATUSES = ("failed", "fail", "error", "blocked", "declined", "aborted", "cancelled")
_PARTIAL_STATUSES = ("partial", "partially", "incomplete")
CHILD_RESULT_TEXT_CAP = 4000


def classify_child_outcome(final_text: str, result: "dict | None",
                           blocked_calls: "list | None" = None) -> tuple[str, "str | None"]:
    """(status, reason) for a child that finished its turn without an error
    event. status is "completed", "partial" or "failed"; reason explains a
    non-completed status."""
    blocked_calls = blocked_calls or []
    status = str((result or {}).get("status", "")).strip().lower() if isinstance(result, dict) \
        else ""
    if status in _FAILED_STATUSES:
        return "failed", f"sub-agent reported status {status!r}"
    text = final_text or ""
    if _BLOCKED_RE.search(text):
        return "failed", "sub-agent reported it was BLOCKED"
    if status in _PARTIAL_STATUSES:
        return "partial", f"sub-agent reported status {status!r}"
    explicit_success = status in ("success", "succeeded", "completed", "complete", "done", "ok")
    if not explicit_success:
        m = _FAILURE_TEXT_RE.search(text)
        if m:
            return "failed", f"sub-agent reported it {m.group(0).lower()!r} do the task"
    if blocked_calls:
        return "partial", ("not everything was done: " + "; ".join(blocked_calls[:5]))
    return "completed", None


# ─── Child working-directory confinement ────────────────────────────────────

def _is_placeholder(value: str) -> bool:
    """True for template placeholders the model copies verbatim from a prompt
    example ("<working_dir>", "{working_dir}", "${cwd}", "[dir]")."""
    v = value.strip()
    return (len(v) >= 2 and (v[0], v[-1]) in (("<", ">"), ("{", "}"), ("[", "]"))) \
        or v.startswith("${") or v.startswith("$")


def _is_within(path: str, root: str) -> bool:
    """True if `path` is `root` or lies inside it (case-insensitive on Windows)."""
    p = os.path.normcase(os.path.realpath(path))
    r = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:  # different drives on Windows
        return False


def resolve_child_working_dir(requested: str | None, parent_working_dir: str) -> str:
    """Resolve a delegated subtask's `workingDirectory` against its parent's.

    A child may never work outside its parent session's working_dir:
      - missing / "" / "." / a placeholder ("<working_dir>") -> the parent's dir
      - a relative path -> resolved against the parent's dir (NOT the backend
        process cwd)
      - an absolute path inside the parent's dir -> that path
      - anything that resolves outside the parent's dir, or does not exist ->
        clamped to the parent's dir (logged)
    """
    parent = os.path.realpath(os.path.abspath(parent_working_dir))
    req = (requested or "").strip().strip("\"'")
    if not req or _is_placeholder(req):
        return parent
    candidate = req if os.path.isabs(req) else os.path.join(parent, req)
    candidate = os.path.realpath(os.path.abspath(candidate))
    if not _is_within(candidate, parent):
        log.warning("subtask workingDirectory %r is outside the parent session's "
                    "working dir %r — clamped to the parent's dir", requested, parent)
        return parent
    if not os.path.isdir(candidate):
        log.warning("subtask workingDirectory %r does not exist — using the parent's "
                    "working dir %r", requested, parent)
        return parent
    return candidate


# ─── Sub-Agent Dispatch (for creating child sessions) ───────────────────────

class SubAgentDispatch:
    """
    Manages the dispatching of work to sub-agents as child sessions.
    
    This is used by the abuddi-deepseek backend when a MAESTRO_DECISION: DELEGATE
    is detected. It creates sub-sessions, processes them, and collects results.
    """

    def __init__(self, engine_module):
        self._engine = engine_module
        self._active_dispatches: dict[str, dict] = {}

    async def dispatch_subtasks(
        self,
        parent_session_id: str,
        subtasks: list[dict],
        parent_owner: str = "local",
        max_parallel: int = 3,
        progress_queue=None,
        depth: int = 0,
        browser_port: int | None = None,
        parent_working_dir: str | None = None,
    ) -> list[dict]:
        """
        Dispatch subtasks as child sessions, respecting priority and dependencies.

        `parent_working_dir` is the delegating session's working_dir; every child
        is confined to it (see resolve_child_working_dir). When omitted it is
        looked up from the parent session.

        Returns list of results in subtask order.
        """
        dispatch_id = str(uuid.uuid4())[:8]
        parent_working_dir = self._parent_working_dir(
            parent_session_id, parent_owner, parent_working_dir)

        # Sort by priority (lower number = higher priority)
        sorted_tasks = sorted(subtasks, key=lambda t: t.get("priority", 99))

        # Group tasks by priority
        priority_groups: dict[int, list[dict]] = {}
        for task in sorted_tasks:
            pri = task.get("priority", 99)
            priority_groups.setdefault(pri, []).append(task)

        all_results = []
        dispatch_state = {
            "id": dispatch_id,
            "parent_session": parent_session_id,
            "status": "running",
            "children": [],
        }
        self._active_dispatches[dispatch_id] = dispatch_state

        try:
            for priority in sorted(priority_groups.keys()):
                group = priority_groups[priority]

                # Process in parallel up to max_parallel
                for i in range(0, len(group), max_parallel):
                    chunk = group[i:i + max_parallel]
                    chunk_tasks = []

                    for subtask in chunk:
                        task_info = await self._create_sub_agent_session(
                            parent_session_id=parent_session_id,
                            subtask=subtask,
                            owner=parent_owner,
                            dispatch_id=dispatch_id,
                            progress_queue=progress_queue,
                            depth=depth,
                            browser_port=browser_port,
                            parent_working_dir=parent_working_dir,
                        )
                        chunk_tasks.append(task_info)

                    # Execute chunk in parallel
                    chunk_results = await asyncio.gather(
                        *[t["future"] for t in chunk_tasks],
                        return_exceptions=True,
                    )

                    for task_info, chunk_result in zip(chunk_tasks, chunk_results):
                        if isinstance(chunk_result, Exception):
                            all_results.append({
                                "name": task_info["name"],
                                "status": "failed",
                                "error": str(chunk_result),
                                "session_id": task_info.get("session_id"),
                            })
                        else:
                            all_results.append(chunk_result)

            dispatch_state["status"] = "completed"
            return all_results

        except Exception as e:
            dispatch_state["status"] = "failed"
            dispatch_state["error"] = str(e)
            raise

        finally:
            # Clean up dispatch state after a delay
            async def _cleanup():
                await asyncio.sleep(60)
                self._active_dispatches.pop(dispatch_id, None)

            asyncio.create_task(_cleanup())

    def _parent_working_dir(self, parent_session_id: str | None, owner: str,
                            parent_working_dir: str | None = None) -> str | None:
        """The parent session's working_dir: the explicitly passed value, else
        looked up from the parent's stored session. None if neither is known."""
        if parent_working_dir:
            return parent_working_dir
        if parent_session_id:
            try:
                parent = self._engine.get_session(parent_session_id, owner=owner)
                if parent.get("working_dir"):
                    return parent["working_dir"]
            except Exception:
                pass
        return None

    def _approval_context(self, parent_session_id: str | None,
                          owner: str) -> tuple[str | None, str | None]:
        """(approval root, command_approval override) for a child of
        `parent_session_id`. The root is the user-facing session whose stream
        carries the child's command-approval asks and whose /respond answers
        them: the parent itself, or — for a nested child — the parent's own
        root. The child inherits the parent's per-session policy override."""
        if not parent_session_id:
            return None, None
        try:
            parent = self._engine.get_session(parent_session_id, owner=owner)
        except Exception:
            return parent_session_id, None
        root = (parent.get("approval_session_id") if parent.get("is_subagent")
                else parent_session_id)
        return root, parent.get("command_approval")

    def _subtask_working_dir(self, subtask: dict, parent_session_id: str | None, owner: str,
                             parent_working_dir: str | None = None) -> str | None:
        """The directory a delegated child works in — always the parent's
        working_dir or a directory inside it (see resolve_child_working_dir).

        Returns None only if the parent's working_dir is unknown, in which case
        the engine applies its own default (never the backend process cwd)."""
        parent_wd = self._parent_working_dir(parent_session_id, owner, parent_working_dir)
        if not parent_wd:
            log.warning("subtask %r: parent session %r has no known working_dir — "
                        "child gets the engine default", subtask.get("name"), parent_session_id)
            return None
        return resolve_child_working_dir(subtask.get("workingDirectory"), parent_wd)

    async def _create_sub_agent_session(
        self,
        parent_session_id: str,
        subtask: dict,
        owner: str,
        dispatch_id: str,
        progress_queue=None,
        depth: int = 0,
        browser_port: int | None = None,
        parent_working_dir: str | None = None,
    ) -> dict:
        """Create a sub-agent session and return its execution future."""
        hat_id = resolve_hat(subtask.get("hat", "sub-ic"))
        working_dir = self._subtask_working_dir(
            subtask, parent_session_id, owner, parent_working_dir)

        def _emit(phase: str, **extra):
            if progress_queue is None:
                return
            try:
                progress_queue.put_nowait({
                    "phase": phase,
                    "name": subtask.get("name", "Unnamed Task"),
                    "hat": hat_id,
                    "depth": depth,
                    **extra,
                })
            except Exception:
                pass  # never let UI plumbing break the actual dispatch

        agent_def = get_agent(hat_id)

        # Build system prompt with agent hat + subtask context
        system_prompt = get_agent_system_prompt(
            hat_id,
            extra_context=(
                f"This is a delegated subtask from parent session {parent_session_id}.\n\n"
                + (f"Working directory: {working_dir}\n\n" if working_dir else "")
                + subtask.get("context", "")
            ),
        )

        approval_root, approval_policy = self._approval_context(parent_session_id, owner)

        # Create child session via engine
        session = self._engine.create_session(
            system_prompt=system_prompt,
            backend="abuddi-deepseek",
            owner=owner,
            working_dir=working_dir,
            is_subagent=True,
            delegation_depth=depth + 1,
            browser_port=browser_port,
            approval_session_id=approval_root,
            command_approval=approval_policy,
        )
        child_session_id = session["id"]

        child_info = {
            "dispatch_id": dispatch_id,
            "parent_session_id": parent_session_id,
            "session_id": child_session_id,
            "name": subtask.get("name", "Unnamed Task"),
            "hat": hat_id,
            "status": "running",
        }

        dispatch_state = self._active_dispatches.get(dispatch_id)
        if dispatch_state:
            dispatch_state["children"].append(child_info)

        _emit("spawned", session_id=child_session_id)

        # Create async task to process this child
        async def _run_child():
            result_text = ""
            final_text = ""   # the child's final assistant answer (the `done` event)
            stopped = False
            errors: list[str] = []
            blocked_calls: list[str] = []  # tool calls refused/declined by the gate
            tool_calls = 0
            first_token = True
            try:
                async for event in self._engine.chat_session(
                    child_session_id, subtask.get("context", ""), owner=owner
                ):
                    ev = event["event"]
                    if ev == "token":
                        if first_token:
                            first_token = False
                            _emit("thinking", session_id=child_session_id)
                        text = event["data"]["text"]
                        result_text += text
                        _emit("token", session_id=child_session_id, text=text)
                    elif ev == "tool_call":
                        tool_calls += 1
                        _emit("tool", session_id=child_session_id,
                              tool=event["data"].get("name", "tool"))
                    elif ev == "ask":
                        # A command-approval ask: forward it up so the user-facing
                        # session re-emits it on its stream (engine.chat_session);
                        # the child is meanwhile waiting on that session's ask queue.
                        _emit("ask", **{**(event.get("data") or {}),
                                        "session_id": child_session_id})
                    elif (ev == "subagent" and isinstance(event.get("data"), dict)
                          and event["data"].get("phase") == "ask"):
                        # ...and from this child's own delegated children.
                        if progress_queue is not None:
                            try:
                                progress_queue.put_nowait(event["data"])
                            except Exception:
                                pass
                    elif ev == "tool_result":
                        data = event.get("data") or {}
                        if data.get("blocked"):
                            first = str(data.get("result") or "").strip().splitlines()
                            blocked_calls.append(
                                f"{data.get('name', 'tool')} "
                                f"{'declined' if data.get('declined') else 'refused'}"
                                + (f" ({first[0][:160]})" if first else ""))
                    elif ev == "error":
                        errors.append(str(event["data"].get("message", "error")))
                    elif ev == "done":
                        # The engine's done event carries `response` (the old
                        # code read `full_response`, which never exists).
                        data = event.get("data") or {}
                        final_text = str(data.get("response") or data.get("full_response") or "")
                        stopped = final_text == "(stopped)"

                # Commit this sub-agent's file work as a recoverable checkpoint
                # the moment it finishes. Confined to the child's own working_dir
                # (which is inside the parent's) — never the backend process cwd.
                try:
                    import tools as _tools
                    _tools.git_checkpoint(
                        session.get("working_dir"),
                        f"agent({hat_id}): {subtask.get('name', 'subtask')}",
                        session_root=parent_working_dir or session.get("working_dir"),
                    )
                except Exception:
                    pass  # checkpointing must never break dispatch

                if errors:
                    # The child's turn errored (backend failure, stalled stream,
                    # ...). Report it as failed — never as completed.
                    _emit("failed", session_id=child_session_id, error=errors[-1])
                    return {
                        "name": child_info["name"],
                        "status": "failed",
                        "error": "; ".join(errors),
                        "session_id": child_session_id,
                        "working_dir": session.get("working_dir"),
                    }
                if stopped:
                    _emit("failed", session_id=child_session_id, error="stopped")
                    return {
                        "name": child_info["name"],
                        "status": "failed",
                        "error": "sub-agent was stopped before it finished",
                        "session_id": child_session_id,
                        "working_dir": session.get("working_dir"),
                    }
                if not final_text.strip():
                    final_text = result_text
                if not result_text.strip() and not final_text.strip() and tool_calls == 0:
                    _emit("failed", session_id=child_session_id, error="no output")
                    return {
                        "name": child_info["name"],
                        "status": "failed",
                        "error": "sub-agent produced no output and made no tool calls",
                        "session_id": child_session_id,
                        "working_dir": session.get("working_dir"),
                    }

                parsed = parse_delegation_markers(result_text)

                # If child also delegates, recurse — but only on a valid (2+ subtask)
                # decomposition. A single-subtask "delegation" is treated as complete and
                # never re-dispatched, so scope strictly shrinks and the tree terminates.
                if parsed["decision"] == "DELEGATE" and len(parsed["subtasks"]) >= 2:
                    # (This passed `owner=` — not a parameter of dispatch_subtasks
                    # — so every nested delegation died with a TypeError.)
                    sub_results = await self.dispatch_subtasks(
                        child_session_id,
                        parsed["subtasks"],
                        parent_owner=owner,
                        progress_queue=progress_queue,
                        depth=depth + 1,
                        browser_port=browser_port,
                        parent_working_dir=session.get("working_dir"),
                    )
                    _emit("done", session_id=child_session_id,
                          result=f"delegated {len(parsed['subtasks'])} subtasks")
                    sub_failed = any(r.get("status") != "completed" for r in sub_results)
                    return {
                        "name": child_info["name"],
                        "status": "failed" if sub_failed else "completed",
                        "delegation": parsed,
                        "sub_results": sub_results,
                        "session_id": child_session_id,
                    }
                else:
                    # Prefer the RESULT block of the final answer; else of the
                    # whole transcript. Without one, the child's final text IS
                    # the result — never None (that is how an honest
                    # "BLOCKED" reply used to be recorded as a null success).
                    res = parse_delegation_markers(final_text).get("result") \
                        or parsed.get("result")
                    status, reason = classify_child_outcome(final_text, res, blocked_calls)
                    result_value = res if isinstance(res, dict) else (
                        final_text.strip()[:CHILD_RESULT_TEXT_CAP] or None)
                    summary = res.get("message") or res.get("status") or str(res) \
                        if isinstance(res, dict) else final_text.strip()
                    summary = str(summary)[:120] if summary else parsed.get("decision") or status
                    if status == "completed":
                        _emit("done", session_id=child_session_id, result=summary)
                    else:
                        _emit("failed", session_id=child_session_id,
                              error=f"{status}: {reason}", result=summary)
                    out = {
                        "name": child_info["name"],
                        "status": status,
                        "decision": parsed["decision"],
                        "result": result_value,
                        "session_id": child_session_id,
                        "working_dir": session.get("working_dir"),
                    }
                    if reason:
                        out["error"] = reason
                    if blocked_calls:
                        out["blocked_calls"] = blocked_calls
                    return out
            except Exception as e:
                _emit("failed", session_id=child_session_id, error=str(e))
                raise

        future = asyncio.create_task(_run_child())

        # Register the active child
        self._active_dispatches[dispatch_id] = dispatch_state

        return {
            **child_info,
            "future": future,
        }

    def get_dispatch_status(self, dispatch_id: str) -> dict | None:
        """Get the current status of a dispatch."""
        return self._active_dispatches.get(dispatch_id)


# ─── Singleton ──────────────────────────────────────────────────────────────

_orchestrator: SubAgentDispatch | None = None


def get_orchestrator(engine_module=None) -> SubAgentDispatch:
    """Get or create the global orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = SubAgentDispatch(engine_module)
    return _orchestrator


def set_orchestrator_engine(engine_module) -> None:
    """Set the engine module reference on the orchestrator."""
    orch = get_orchestrator()
    orch._engine = engine_module
