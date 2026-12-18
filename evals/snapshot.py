"""Read the backend's on-disk state (data dir + workspace) into plain dicts.

A snapshot is taken before the first turn and after every turn. State
expectations are evaluated against them, and before/after pairs show exactly
what a turn changed.
"""
from __future__ import annotations

import json
import os
import re

MAX_TEXT = 20_000          # workspace file text kept per file
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv"}


def _load_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _read_tree(root: str, max_files: int = 500) -> dict:
    out: dict[str, dict] = {}
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if len(out) >= max_files:
                return out
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace("\\", "/")
            try:
                size = os.path.getsize(p)
                with open(p, "rb") as f:
                    raw = f.read(MAX_TEXT)
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                size, text = -1, ""
            out[rel] = {"size": size, "text": text}
    return out


def _dynamic_context(system_prompt: str) -> str:
    m = re.search(r"## Dynamic Context \(live refresh.*\Z", system_prompt or "", re.DOTALL)
    return m.group(0) if m else ""


def summarize_session(data: dict) -> dict:
    """Compact, evidence-bearing summary of a session file."""
    hist = data.get("history") or []
    sys_prompt = hist[0].get("content", "") if hist and hist[0].get("role") == "system" else ""
    tool_calls = []
    for i, m in enumerate(hist):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {"_raw": fn.get("arguments")}
                tool_calls.append({"name": fn.get("name"), "args": args, "msg_index": i})
    last_asst = next((m.get("content") or "" for m in reversed(hist)
                      if m.get("role") == "assistant" and m.get("content")), "")
    return {
        "id": data.get("id"),
        "owner": data.get("owner"),
        "backend": data.get("backend"),
        "is_subagent": bool(data.get("is_subagent")),
        "delegation_depth": data.get("delegation_depth", 0),
        "working_dir": data.get("working_dir"),
        "created_at": data.get("created_at"),
        "message_count": len(hist),
        "system_prompt_head": sys_prompt[:600],
        "dynamic_context": _dynamic_context(sys_prompt),
        "user_messages": [m.get("content", "")[:2000] for m in hist if m.get("role") == "user"],
        "tool_calls": tool_calls,
        "last_assistant": last_asst[:4000],
    }


def take(data_dir: str, workspace: str, default_wd: str | None = None,
         backend_cwd: str | None = None) -> dict:
    snap: dict = {"memory": {}, "knowledge": {}, "agents": {}, "grimoires": {},
                  "sessions": {}, "workspace": {}, "default_wd": {}, "backend_cwd": {}}
    mem_root = os.path.join(data_dir, "memory_store")
    for tier in ("session", "agent", "meta"):
        d = os.path.join(mem_root, tier)
        tier_data = {}
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".json"):
                    tier_data[fn[:-5]] = _load_json(os.path.join(d, fn), {})
        snap["memory"][tier] = tier_data
    snap["knowledge"] = _load_json(os.path.join(data_dir, "knowledge.json"),
                                   {"facts": {}, "learnings": [], "questions": []})
    agents_dir = os.path.join(data_dir, "agents")
    if os.path.isdir(agents_dir):
        for fn in sorted(os.listdir(agents_dir)):
            if fn.endswith(".json"):
                a = _load_json(os.path.join(agents_dir, fn), {})
                snap["agents"][a.get("id") or fn[:-5]] = a
    gdir = os.path.join(data_dir, "grimoires")
    if os.path.isdir(gdir):
        for fn in sorted(os.listdir(gdir)):
            if fn.endswith(".json"):
                g = _load_json(os.path.join(gdir, fn), {})
                snap["grimoires"][g.get("id") or fn[:-5]] = g
    sdir = os.path.join(data_dir, "sessions")
    if os.path.isdir(sdir):
        for fn in sorted(os.listdir(sdir)):
            if fn.endswith(".json"):
                s = _load_json(os.path.join(sdir, fn))
                if isinstance(s, dict) and s.get("id"):
                    snap["sessions"][s["id"]] = summarize_session(s)
    snap["workspace"] = _read_tree(workspace)
    if default_wd:
        snap["default_wd"] = _read_tree(default_wd)
    if backend_cwd:
        snap["backend_cwd"] = _read_tree(backend_cwd)
    return snap


def full_sessions(data_dir: str) -> dict:
    """All session files (full history), keyed by id -- saved in run traces."""
    out = {}
    sdir = os.path.join(data_dir, "sessions")
    if os.path.isdir(sdir):
        for fn in sorted(os.listdir(sdir)):
            if fn.endswith(".json"):
                s = _load_json(os.path.join(sdir, fn))
                if isinstance(s, dict) and s.get("id"):
                    out[s["id"]] = s
    return out
