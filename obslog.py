"""obslog.py - single structured event stream for diagnosing runaway sessions/callers.

Every boundary event (HTTP request, session lifecycle, tool call, ask, browser command, app
lifecycle) appends ONE json line to logs/events.jsonl, so when something runs away we grep one
place to see WHO called, WITH which session, from WHERE, and WHAT it executed. Mirrors to the
standard logger too. Thread-safe and cheap; failures never break the caller.
"""
import json, os, time, threading, logging

_log = logging.getLogger("obs")
LOG_DIR = os.environ.get("OBS_LOG_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
try:
    os.makedirs(LOG_DIR, exist_ok=True)
except Exception:
    pass
_PATH = os.path.join(LOG_DIR, "events.jsonl")
_lock = threading.Lock()


def event(source, kind, **fields):
    """Append one event. source = component (server|orchestrator|browser|deepconsole),
    kind = what happened (request|session_create|tool_call|ask|browser_cmd|...)."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
           "epoch": round(time.time(), 3), "source": source, "kind": kind}
    rec.update(fields)
    try:
        line = json.dumps(rec, default=str, ensure_ascii=False)
    except Exception:
        line = json.dumps({"ts": rec["ts"], "source": source, "kind": kind, "_err": "unserializable"})
    with _lock:
        try:
            with open(_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as e:
            _log.warning("obslog write failed: %s", e)
    try:
        _log.info("EVT %s/%s %s", source, kind,
                  {k: v for k, v in fields.items() if k not in ("args", "ua")})
    except Exception:
        pass
    return rec
