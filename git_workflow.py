"""
abuddi Git Workflow — optional branch → commit → review → merge for code changes.

Opt-in. Nothing here runs unless the model (or the /workflow/* endpoints) call
it, and the model is only offered the code_workflow_* tools when the feature is
enabled (see `workflow_enabled`).

Environment:
  ABUDDI_GIT_WORKFLOW=1      offer the code_workflow_* tools and the
                             branch→review→merge policy in the system prompt.
  ABUDDI_CLAUDEPLUS_URL=...  base URL of a ClaudePlus proxy (e.g.
                             http://127.0.0.1:8081) used for the automated code
                             review step. Setting it also enables the workflow.
                             Unset → the review step is skipped with a clear
                             "review unavailable" result instead of hanging.
  ABUDDI_GIT_WORKFLOW_DIR    fallback repo for callers that pass no working_dir
                             (the /workflow/* HTTP endpoints). Optional.

Every operation runs in the git repository that contains the caller's
working_dir (the session's working directory). There is no built-in default
repo: if none is given, or it is not inside a git repo, a clear error is
returned.
"""
import http.client
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

from child_env import scrubbed_env

log = logging.getLogger("localllm.gitworkflow")

# ─── Constants ──────────────────────────────────────────────────────────────
REVIEW_TIMEOUT = 120  # seconds to wait for a ClaudePlus review once one is requested

_TRUTHY = ("1", "true", "yes", "on")


def claudeplus_url() -> str:
    """The configured ClaudePlus base URL, or '' when review is not configured."""
    return os.environ.get("ABUDDI_CLAUDEPLUS_URL", "").strip().rstrip("/")


def review_enabled() -> bool:
    return bool(claudeplus_url())


def workflow_enabled() -> bool:
    """True when the code_workflow_* tools should be offered to the model."""
    flag = os.environ.get("ABUDDI_GIT_WORKFLOW", "").strip().lower()
    return flag in _TRUTHY or review_enabled()


# ─── State ──────────────────────────────────────────────────────────────────
def _fresh_state() -> dict:
    return {
        "active": False,
        "repo": None,
        "branch": None,
        "base_branch": "main",
        "started_at": None,
        "task": None,
        "files_changed": [],
        "review_status": "none",       # none | pending | approved | changes_requested | unavailable
        "review_result": None,
        "review_request_id": None,
    }


_active_workflow = _fresh_state()


def _reset_state() -> None:
    global _active_workflow
    _active_workflow = _fresh_state()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# Repo resolution + git helpers (synchronous — run via subprocess)
# ═══════════════════════════════════════════════════════════════════════════

class NotARepoError(RuntimeError):
    pass


def resolve_repo(working_dir: str | None = None) -> str:
    """Return the top-level dir of the git repo containing `working_dir`.

    Falls back to the active workflow's repo, then $ABUDDI_GIT_WORKFLOW_DIR.
    Raises NotARepoError with a user-facing message when nothing usable is found.
    """
    candidate = (working_dir or _active_workflow.get("repo")
                 or os.environ.get("ABUDDI_GIT_WORKFLOW_DIR", "").strip() or None)
    if not candidate:
        raise NotARepoError(
            "No working directory for the git workflow. It runs in the session's "
            "working directory, which must be inside a git repository."
        )
    candidate = os.path.abspath(os.path.expanduser(candidate))
    if not os.path.isdir(candidate):
        raise NotARepoError(f"Working directory does not exist: {candidate}")
    try:
        r = subprocess.run(["git", "-C", candidate, "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True, env=scrubbed_env())
    except FileNotFoundError:
        raise NotARepoError("git is not installed or not on PATH; the git workflow is unavailable.")
    if r.returncode != 0 or not r.stdout.strip():
        raise NotARepoError(
            f"{candidate} is not inside a git repository. The code workflow only works "
            f"on a git repo — run `git init` there first, or edit files directly."
        )
    return os.path.normpath(r.stdout.strip())


def _git(repo: str, *args: str) -> str:
    """Run a git command in `repo` and return stdout."""
    cmd = ["git"] + list(args)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=repo,
                       env=scrubbed_env())
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        log.error("Git error: %s\nstderr: %s", " ".join(cmd), e.stderr)
        raise RuntimeError(f"Git command failed: {e.stderr.strip()}")


def _git_quiet(repo: str, *args: str) -> bool:
    """Run a git command silently, return True on success."""
    try:
        subprocess.run(["git"] + list(args), capture_output=True, text=True, check=True, cwd=repo,
                       env=scrubbed_env())
        return True
    except subprocess.CalledProcessError:
        return False


def _branch_exists(repo: str, branch_name: str) -> bool:
    return bool(_git(repo, "branch", "--list", branch_name).strip())


def _sanitize_branch_name(task: str) -> str:
    """Convert a task description into a kebab-case branch name."""
    name = re.sub(r'[^a-zA-Z0-9\s-]', '', task.lower())
    name = re.sub(r'\s+', '-', name.strip())
    name = re.sub(r'-+', '-', name)
    name = name[:80].rstrip('-')
    return f"feature/{name}" if name else f"feature/change-{int(time.time())}"


def _current_branch(repo: str) -> str:
    try:
        return _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    except RuntimeError:
        return "main"


# ═══════════════════════════════════════════════════════════════════════════
# Public API — every function takes the session's working_dir
# ═══════════════════════════════════════════════════════════════════════════

def get_current_branch(working_dir: str | None = None) -> str:
    """Return the current git branch name ('main' if unknown)."""
    try:
        return _current_branch(resolve_repo(working_dir))
    except NotARepoError:
        return "main"


def is_in_workflow(working_dir: str | None = None) -> bool:
    """True if the repo is on a non-main, non-master branch."""
    return get_current_branch(working_dir) not in ("main", "master")


def start_workflow(task: str, working_dir: str | None = None) -> dict:
    """Start a new workflow: create (or check out) a feature branch."""
    global _active_workflow
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        return {"error": str(e)}

    current = _current_branch(repo)
    if (current not in ("main", "master") and _active_workflow.get("active")
            and _active_workflow.get("repo") == repo):
        return {
            "ok": True,
            "branch": _active_workflow["branch"],
            "base": _active_workflow["base_branch"],
            "task": _active_workflow["task"],
            "repo": repo,
            "message": f"Already in workflow on branch '{_active_workflow['branch']}'",
        }

    base = "master" if _git_quiet(repo, "rev-parse", "--verify", "master") else "main"
    branch_name = _sanitize_branch_name(task)
    try:
        _git(repo, "checkout", base)
        if _branch_exists(repo, branch_name):
            _git(repo, "checkout", branch_name)
            log.info("Checked out existing branch %s in %s", branch_name, repo)
        else:
            _git(repo, "checkout", "-b", branch_name)
            log.info("Created and checked out branch %s in %s", branch_name, repo)
    except RuntimeError as e:
        return {"error": str(e)}

    _active_workflow = {
        **_fresh_state(),
        "active": True,
        "repo": repo,
        "branch": branch_name,
        "base_branch": base,
        "started_at": _now(),
        "task": task,
    }
    return {
        "ok": True,
        "branch": branch_name,
        "base": base,
        "task": task,
        "repo": repo,
        "message": f"Workflow started on branch '{branch_name}' in {repo}",
    }


def stage_and_commit(files: list[str], message: str, working_dir: str | None = None) -> dict:
    """Stage specific files and commit them with a message."""
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        return {"error": str(e)}

    if not _active_workflow.get("active") or _active_workflow.get("repo") != repo:
        branch = _current_branch(repo)
        if branch in ("main", "master"):
            return {"error": "No active workflow. Call code_workflow_start first."}
        _active_workflow.update({
            "active": True, "repo": repo, "branch": branch,
            "started_at": _now(), "task": f"Changes on {branch}",
        })

    try:
        for f in files:
            full_path = f if os.path.isabs(f) else os.path.join(repo, f)
            if os.path.exists(full_path):
                _git(repo, "add", full_path)
            else:
                log.warning("File not found for staging: %s", f)
        _git(repo, "commit", "-m", message)
        _active_workflow["files_changed"] = sorted(set(_active_workflow["files_changed"]) | set(files))
        return {"ok": True, "branch": _active_workflow["branch"], "files": files, "message": message}
    except RuntimeError as e:
        return {"error": str(e)}


def get_diff(branch: str | None = None, working_dir: str | None = None) -> str:
    """Get the git diff between base branch and current branch."""
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError:
        return ""
    base = _active_workflow.get("base_branch", "main")
    if not _git_quiet(repo, "rev-parse", "--verify", base):
        base = "master"
    current = branch or _active_workflow.get("branch") or _current_branch(repo)
    try:
        return _git(repo, "diff", f"{base}...{current}")
    except RuntimeError:
        try:
            return _git(repo, "diff", base)
        except RuntimeError:
            return "(no diff available)"


def request_review(description: str, working_dir: str | None = None) -> dict:
    """Submit the current branch's diff to ClaudePlus for code review.

    When ABUDDI_CLAUDEPLUS_URL is not set, returns immediately with
    review_status 'unavailable' (no network call, no wait).
    """
    if not _active_workflow.get("active"):
        return {"error": "No active workflow. Call code_workflow_start first."}

    base_url = claudeplus_url()
    if not base_url:
        _active_workflow["review_status"] = "unavailable"
        return {
            "ok": True,
            "review_status": "unavailable",
            "review_text": ("Automated code review is not configured (ABUDDI_CLAUDEPLUS_URL is "
                            "not set), so no review was run. The changes are committed on the "
                            "feature branch; merge or abort when ready."),
            "request_id": None,
        }

    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        return {"error": str(e)}

    diff = get_diff(working_dir=repo)
    if not diff:
        return {"error": "No diff found — nothing to review."}

    files = _active_workflow.get("files_changed", [])
    prompt = f"""You are a senior code reviewer. Review this diff carefully.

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

    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    prefix = parsed.path.rstrip("/")

    try:
        conn = conn_cls(host, port, timeout=15)
        body = json.dumps({"message": prompt, "workingDirectory": repo})
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        conn.request("POST", f"{prefix}/api/chat/send", body, headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode())
        conn.close()
    except (OSError, http.client.HTTPException, ValueError) as e:
        return {"error": f"Could not reach ClaudePlus at {base_url}: {e}"}
    request_id = data.get("requestId")
    if not request_id:
        return {"error": f"ClaudePlus error: {data}"}

    _active_workflow["review_request_id"] = request_id
    _active_workflow["review_status"] = "pending"

    review_text = ""
    poll_interval = 0.5
    deadline = time.monotonic() + REVIEW_TIMEOUT
    while time.monotonic() < deadline:
        try:
            conn2 = conn_cls(host, port, timeout=10)
            conn2.request("GET", f"{prefix}/api/chat/stream/{request_id}")
            resp2 = conn2.getresponse()
            if resp2.status == 200:
                chunk = resp2.read().decode()
                conn2.close()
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
                upper = review_text.upper()
                if "APPROVED" in upper or "CHANGES_REQUESTED" in upper or "CHANGE" in upper:
                    break
            else:
                conn2.close()
                break
        except Exception as e:
            log.debug("Poll error: %s", e)
        time.sleep(poll_interval)

    verdict = "approved" if "APPROVED" in review_text.upper() else "changes_requested"
    _active_workflow["review_status"] = verdict
    _active_workflow["review_result"] = review_text
    return {
        "ok": True,
        "review_status": verdict,
        "review_text": review_text[:2000],
        "request_id": request_id,
    }


def merge_branch(working_dir: str | None = None) -> dict:
    """Merge the current feature branch back to base and clean up."""
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        return {"error": str(e)}

    branch = _active_workflow.get("branch") or _current_branch(repo)
    base = _active_workflow.get("base_branch", "main")
    if branch in ("main", "master"):
        return {"error": "Not in a workflow branch."}

    if _active_workflow.get("review_status") not in ("approved", "none", "unavailable"):
        return {"error": "Review not approved (status: %s)." % _active_workflow.get("review_status")}

    try:
        _git(repo, "checkout", base)
        _git(repo, "merge", branch)
        _git(repo, "branch", "-d", branch)
    except RuntimeError as e:
        return {"error": str(e)}
    _reset_state()
    return {
        "ok": True,
        "branch": branch,
        "merged_into": base,
        "message": f"Merged '{branch}' into '{base}' and deleted branch.",
    }


def abort_workflow(working_dir: str | None = None) -> dict:
    """Abandon the feature branch and return to base."""
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        return {"error": str(e)}

    branch = _active_workflow.get("branch") or _current_branch(repo)
    base = _active_workflow.get("base_branch", "main")
    if branch in ("main", "master"):
        return {"error": "Already on main/master. No workflow to abort."}

    try:
        _git(repo, "checkout", base)
        _git(repo, "branch", "-D", branch)
    except RuntimeError as e:
        return {"error": str(e)}
    _reset_state()
    return {
        "ok": True,
        "branch": branch,
        "base": base,
        "message": f"Abandoned branch '{branch}' and returned to '{base}'.",
    }


def get_workflow_status(working_dir: str | None = None) -> dict:
    """Get the current workflow status. Never raises."""
    status = {
        "active": _active_workflow.get("active", False),
        "repo": _active_workflow.get("repo"),
        "branch": _active_workflow.get("branch"),
        "base_branch": _active_workflow.get("base_branch", "main"),
        "is_in_workflow": False,
        "current_branch": None,
        "task": _active_workflow.get("task"),
        "files_changed": _active_workflow.get("files_changed", []),
        "review_status": _active_workflow.get("review_status", "none"),
        "review_enabled": review_enabled(),
        "started_at": _active_workflow.get("started_at"),
    }
    try:
        repo = resolve_repo(working_dir)
    except NotARepoError as e:
        status["error"] = str(e)
        return status
    current = _current_branch(repo)
    status.update({
        "repo": repo,
        "current_branch": current,
        "branch": status["branch"] or current,
        "is_in_workflow": current not in ("main", "master"),
    })
    return status
