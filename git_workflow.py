"""
DeepConsole Git Workflow — enforces branch → commit → review → merge for all code changes.

Provides the backend logic for the Code Workflow system. All non-trivial code
changes go through: feature branch creation → staged commits → ClaudePlus review
→ approval/rejection → merge.

Dr. Claude style review uses the existing ClaudePlus proxy at port 8081.
"""
import asyncio
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime

log = logging.getLogger("localllm.gitworkflow")

# ─── Constants ──────────────────────────────────────────────────────────────
DEEPCONSOLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "deepconsole"))
REVIEW_TIMEOUT = 120  # seconds to wait for ClaudePlus review
CLAUDEPLUS_URL = "http://127.0.0.1:8081"

# ─── State ──────────────────────────────────────────────────────────────────
_active_workflow = {
    "active": False,
    "branch": None,
    "base_branch": "main",
    "started_at": None,
    "task": None,
    "files_changed": [],
    "review_status": "none",       # none | pending | approved | changes_requested
    "review_result": None,
    "review_request_id": None,
}


# ═══════════════════════════════════════════════════════════════════════════
# Git helpers (synchronous — run via subprocess)
# ═══════════════════════════════════════════════════════════════════════════

def _git(*args: str) -> str:
    """Run a git command in the deepconsole directory and return stdout."""
    cmd = ["git"] + list(args)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=DEEPCONSOLE_DIR)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        log.error("Git error: %s\nstderr: %s", " ".join(cmd), e.stderr)
        raise RuntimeError(f"Git command failed: {e.stderr.strip()}")


def _git_quiet(*args: str) -> bool:
    """Run a git command silently, return True on success."""
    cmd = ["git"] + list(args)
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=DEEPCONSOLE_DIR)
        return True
    except subprocess.CalledProcessError:
        return False


def _branch_exists(branch_name: str) -> bool:
    """Check if a branch already exists locally."""
    out = _git("branch", "--list", branch_name)
    return bool(out.strip())


def _sanitize_branch_name(task: str) -> str:
    """Convert a task description into a kebab-case branch name."""
    # Remove special chars, replace spaces with hyphens
    name = re.sub(r'[^a-zA-Z0-9\s-]', '', task.lower())
    name = re.sub(r'\s+', '-', name.strip())
    name = re.sub(r'-+', '-', name)
    name = name[:80].rstrip('-')
    return f"feature/{name}" if name else f"feature/change-{int(time.time())}"


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def get_current_branch() -> str:
    """Return the current git branch name."""
    try:
        return _git("rev-parse", "--abbrev-ref", "HEAD")
    except RuntimeError:
        return "main"


def is_in_workflow() -> bool:
    """Check if we are currently on a non-main, non-master branch (in a workflow)."""
    branch = get_current_branch()
    return branch not in ("main", "master")


def start_workflow(task: str) -> dict:
    """Start a new workflow: capture current state, create feature branch."""
    global _active_workflow

    # Already in a workflow?
    current = get_current_branch()
    if current not in ("main", "master") and _active_workflow.get("active"):
        return {
            "ok": True,
            "branch": _active_workflow["branch"],
            "message": f"Already in workflow on branch '{_active_workflow['branch']}'",
        }

    # Determine base branch
    base = "master" if _git_quiet("rev-parse", "--verify", "master") else "main"
    branch_name = _sanitize_branch_name(task)

    # Ensure we're on base
    _git("checkout", base)

    # Create and checkout new branch if it doesn't exist
    if _branch_exists(branch_name):
        _git("checkout", branch_name)
        log.info("Checked out existing branch %s", branch_name)
    else:
        _git("checkout", "-b", branch_name)
        log.info("Created and checked out branch %s", branch_name)

    _active_workflow = {
        "active": True,
        "branch": branch_name,
        "base_branch": base,
        "started_at": datetime.utcnow().isoformat(),
        "task": task,
        "files_changed": [],
        "review_status": "none",
        "review_result": None,
        "review_request_id": None,
    }

    return {
        "ok": True,
        "branch": branch_name,
        "base": base,
        "task": task,
        "message": f"Workflow started on branch '{branch_name}'",
    }


def stage_and_commit(files: list[str], message: str) -> dict:
    """Stage specific files and commit them with a message."""
    if not _active_workflow.get("active"):
        # Auto-start if files changed on a non-main branch
        branch = get_current_branch()
        if branch in ("main", "master"):
            return {"error": "No active workflow. Call start_workflow first."}
        _active_workflow["active"] = True
        _active_workflow["branch"] = branch
        _active_workflow["started_at"] = datetime.utcnow().isoformat()
        _active_workflow["task"] = f"Changes on {branch}"

    try:
        # Stage the files
        for f in files:
            full_path = f
            if not os.path.isabs(full_path):
                full_path = os.path.join(DEEPCONSOLE_DIR, f)
            if os.path.exists(full_path):
                _git("add", f)
            else:
                log.warning("File not found for staging: %s", f)

        # Commit
        _git("commit", "-m", message)

        # Track changes
        _active_workflow["files_changed"].extend(files)
        _active_workflow["files_changed"] = list(set(_active_workflow["files_changed"]))

        return {
            "ok": True,
            "branch": _active_workflow["branch"],
            "files": files,
            "message": message,
        }
    except RuntimeError as e:
        return {"error": str(e)}


def get_diff(branch: str | None = None) -> str:
    """Get the git diff between base branch and current branch."""
    base = _active_workflow.get("base_branch", "main")
    if not _git_quiet("rev-parse", "--verify", base):
        base = "master"
    current = branch or _active_workflow.get("branch") or get_current_branch()
    try:
        return _git("diff", f"{base}...{current}")
    except RuntimeError:
        try:
            return _git("diff", base)
        except RuntimeError:
            return "(no diff available)"


def request_review(description: str) -> dict:
    """
    Submit the current branch's diff to ClaudePlus for code review.
    Returns the review result synchronously (with timeout).
    """
    if not _active_workflow.get("active"):
        return {"error": "No active workflow. Call start_workflow first."}

    # Get the diff
    diff = get_diff()
    if not diff:
        return {"error": "No diff found — nothing to review."}

    files = _active_workflow.get("files_changed", [])

    # Build the review prompt (same style as Dr. Claude)
    prompt = f"""You are a senior code reviewer for DeepConsole. Review this diff carefully.

DeepConsole is an Electron app where an AI (DeepSeek via FastAPI on port 8000) chats with the user and uses tools.

## Changes
```diff
{diff[:8000]}
```

## Description
{description}

## Files Changed
{', '.join(files) if files else '(auto-detected from diff)'}

Review for:
1. **Correctness** - does the code do what it should?
2. **Safety** - could this break anything?
3. **Style** - does it follow existing patterns?
4. **Completeness** - are edge cases handled?

Respond with either:
- APPROVED: [reason]
- CHANGES_REQUESTED: [list what needs to change]"""

    # POST to ClaudePlus
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", 8081, timeout=15)
    body = json.dumps({"message": prompt, "workingDirectory": DEEPCONSOLE_DIR})
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    conn.request("POST", "/api/chat/send", body, headers)
    resp = conn.getresponse()
    data = json.loads(resp.read().decode())
    request_id = data.get("requestId")
    if not request_id:
        return {"error": f"ClaudePlus error: {data}"}
    conn.close()

    _active_workflow["review_request_id"] = request_id
    _active_workflow["review_status"] = "pending"

    # Stream the response
    review_text = ""
    timeout = REVIEW_TIMEOUT
    poll_interval = 0.5
    elapsed = 0
    while elapsed < timeout:
        try:
            conn2 = http.client.HTTPConnection("127.0.0.1", 8081, timeout=10)
            conn2.request("GET", f"/api/chat/stream/{request_id}")
            resp2 = conn2.getresponse()
            if resp2.status == 200:
                chunk = resp2.read().decode()
                conn2.close()
                # Parse SSE
                for line in chunk.split("\n"):
                    line = line.strip()
                    if line.startswith("data:"):
                        try:
                            payload = json.loads(line[5:].strip())
                            if "text" in payload:
                                review_text += payload["text"]
                            elif "response" in payload:
                                review_text = payload["response"]
                        except json.JSONDecodeError:
                            review_text += line[5:].strip() + "\n"
                if "APPROVED" in review_text.upper() or "CHANGES_REQUESTED" in review_text.upper() or "CHANGE" in review_text.upper():
                    break
            else:
                conn2.close()
                break
        except Exception as e:
            log.debug("Poll error: %s", e)
        time.sleep(poll_interval)
        elapsed += poll_interval

    # Determine verdict
    verdict = "changes_requested"
    if "APPROVED" in review_text.upper():
        verdict = "approved"
    elif "CHANGES_REQUESTED" in review_text.upper():
        verdict = "changes_requested"

    _active_workflow["review_status"] = verdict
    _active_workflow["review_result"] = review_text

    return {
        "ok": True,
        "review_status": verdict,
        "review_text": review_text[:2000],
        "request_id": request_id,
    }


def merge_branch() -> dict:
    """Merge the current feature branch back to base and clean up."""
    if not _active_workflow.get("active"):
        branch = get_current_branch()
        if branch in ("main", "master"):
            return {"error": "Not in a workflow branch."}

    branch = _active_workflow.get("branch") or get_current_branch()
    base = _active_workflow.get("base_branch", "main")

    if _active_workflow.get("review_status") not in ("approved", "none") and branch not in ("main", "master"):
        return {
            "error": "Review not approved (status: %s). Use force=True to merge anyway." % _active_workflow.get("review_status")
        }

    try:
        _git("checkout", base)
        _git("merge", branch)
        _git("branch", "-d", branch)

        result = {
            "ok": True,
            "branch": branch,
            "merged_into": base,
            "message": f"Merged '{branch}' into '{base}' and deleted branch.",
        }

        # Reset workflow state
        _active_workflow = {
            "active": False, "branch": None, "base_branch": "main",
            "started_at": None, "task": None, "files_changed": [],
            "review_status": "none", "review_result": None, "review_request_id": None,
        }

        return result
    except RuntimeError as e:
        return {"error": str(e)}


def abort_workflow() -> dict:
    """Abandon the feature branch and return to base."""
    branch = _active_workflow.get("branch") or get_current_branch()
    base = _active_workflow.get("base_branch", "main")

    if branch in ("main", "master"):
        return {"error": "Already on main/master. No workflow to abort."}

    try:
        _git("checkout", base)
        _git("branch", "-D", branch)

        result = {
            "ok": True,
            "branch": branch,
            "message": f"Abandoned branch '{branch}' and returned to '{base}'.",
        }

        # Reset workflow state
        _active_workflow = {
            "active": False, "branch": None, "base_branch": "main",
            "started_at": None, "task": None, "files_changed": [],
            "review_status": "none", "review_result": None, "review_request_id": None,
        }

        return result
    except RuntimeError as e:
        return {"error": str(e)}


def get_workflow_status() -> dict:
    """Get the current workflow status."""
    current_branch = get_current_branch()
    return {
        "active": _active_workflow.get("active", False),
        "branch": _active_workflow.get("branch") or current_branch,
        "base_branch": _active_workflow.get("base_branch", "main"),
        "is_in_workflow": current_branch not in ("main", "master"),
        "current_branch": current_branch,
        "task": _active_workflow.get("task"),
        "files_changed": _active_workflow.get("files_changed", []),
        "review_status": _active_workflow.get("review_status", "none"),
        "started_at": _active_workflow.get("started_at"),
    }
