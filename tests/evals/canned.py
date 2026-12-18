"""Builders for canned run evidence (no network, no backend)."""


def ev(event, data, t=0.0):
    return {"t": t, "event": event, "data": data}


def tc(name, **args):
    return ev("tool_call", {"name": name, "args": args})


def tr(name, result="ok"):
    return ev("tool_result", {"name": name, "result": result})


def done(text):
    return ev("done", {"response": text})


def snap(memory=None, knowledge=None, agents=None, grimoires=None, sessions=None,
         workspace=None, default_wd=None):
    return {
        "memory": memory or {"session": {}, "agent": {}, "meta": {}},
        "knowledge": knowledge or {"facts": {}, "learnings": [], "questions": []},
        "agents": agents or {}, "grimoires": grimoires or {},
        "sessions": sessions or {}, "workspace": workspace or {}, "default_wd": default_wd or {},
    }


def turn(events, answer=None, session="s1", session_id="p1", turn_index=0,
         snap_before=0, snap_after=1, duration=5.0, error=None, message="hi"):
    if answer is None:
        answer = next((e["data"]["response"] for e in events if e["event"] == "done"), None)
    return {"session": session, "session_id": session_id, "turn_index": turn_index,
            "message": message, "events": events, "answer": answer, "error": error,
            "timed_out": False, "duration": duration, "asks": [], "obslog": [],
            "snap_before": snap_before, "snap_after": snap_after}


def run(turns_by_session, snapshots, final_sessions=None, error=None):
    sessions = []
    for name, turns in turns_by_session:
        sessions.append({"name": name, "id": turns[0]["session_id"] if turns else name, "turns": turns})
    return {"scenario": "t/x", "run_index": 0, "sessions": sessions, "snapshots": snapshots,
            "final_sessions": final_sessions or {}, "obslog": [], "error": error, "duration": 10.0}
