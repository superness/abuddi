"""
HTTP/SSE scenario runner — hits the live service at localhost:8000.
Usage:
  python http_conversations.py              # run all
  python http_conversations.py greeting     # run specific by name
"""

import json
import os
import sys
import httpx

BASE_URL = os.environ.get("LOCALLLM_URL", "http://localhost:8000")
# Bearer token the backend was started with (ABUDDI_AUTH_TOKEN). See server._auth_guard.
_TOKEN = os.environ.get("LOCALLLM_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {_TOKEN}"} if _TOKEN else {}
SEP = "=" * 60
TIMEOUT = 120


def create_session() -> str:
    r = httpx.post(f"{BASE_URL}/sessions", headers=HEADERS, timeout=10)
    r.raise_for_status()
    sid = r.json()["id"]
    return sid


def chat(session_id: str, message: str) -> str:
    """Send a message, stream SSE, return the response text."""
    response_text = ""
    current_event = ""

    with httpx.Client(timeout=TIMEOUT, headers=HEADERS) as client:
        with client.stream(
            "POST",
            f"{BASE_URL}/sessions/{session_id}/chat",
            json={"message": message},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    try:
                        data = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if current_event == "tool_call":
                        args = data.get("args", {})
                        args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                        print(f"  >> calling {data['name']}({args_str})")
                    elif current_event == "tool_result":
                        pass
                    elif current_event == "warning":
                        print(f"  [warning] {data['message']}")
                    elif current_event == "done":
                        response_text = data.get("response", data.get("full_response", ""))
                    elif current_event == "error":
                        response_text = f"[error] {data.get('message', '')}"

    return response_text


def run_scenario(name: str, turns: list[str], session_id: str = None) -> str:
    if session_id is None:
        session_id = create_session()
    print(f"\n{SEP}")
    print(f"SCENARIO: {name}  (session: {session_id})")
    print(SEP)
    for message in turns:
        print(f"\nYou: {message}")
        response = chat(session_id, message)
        print(f"Assistant: {response}")
    return session_id


# -- Basic --

def scenario_greeting():
    run_scenario("greeting", ["Say hello and tell me what you can do."])


def scenario_write_file():
    run_scenario("write_file", [
        "Write a file called hello.txt with the content 'it works'",
    ])


def scenario_read_file():
    run_scenario("read_file", [
        "Write a file called hello.txt with the content 'it works'",
        "Read the file hello.txt",
    ])


def scenario_list_directory():
    run_scenario("list_directory", ["List the files in the current directory"])


def scenario_missing_file():
    run_scenario("missing_file", ["Read a file called this_does_not_exist.txt"])


def scenario_run_command():
    run_scenario("run_command", ["Run this command: echo it works"])


def scenario_multi_turn():
    sid = run_scenario("multi_turn (1/2) - write",
                       ["Write a file called memory.txt with the content 'remember this'"])
    run_scenario("multi_turn (2/2) - recall",
                 ["What did you just write into that file, and what was the filename?"],
                 session_id=sid)


def scenario_chained_tools():
    run_scenario("chained_tools", [
        "List this directory, then read the contents of engine.py and summarise what it does in one sentence.",
    ])


# -- Service-specific --

def scenario_session_persistence():
    """Create a session, write a file, then retrieve the history via GET and verify."""
    sid = create_session()
    print(f"\n{SEP}")
    print(f"SCENARIO: session_persistence  (session: {sid})")
    print(SEP)

    print("\nYou: Write a file called persist_test.txt with the content 'persisted'")
    response = chat(sid, "Write a file called persist_test.txt with the content 'persisted'")
    print(f"Assistant: {response}")

    # Now fetch history directly from the API
    r = httpx.get(f"{BASE_URL}/sessions/{sid}/history", headers=HEADERS, timeout=10)
    history = r.json()["history"]
    print(f"\n[API] GET /sessions/{sid}/history -> {len(history)} messages")
    for msg in history:
        role = msg.get("role", "?")
        content = str(msg.get("content", ""))[:80]
        print(f"  [{role}] {content}...")


def scenario_list_sessions_api():
    """Create two sessions and verify the list endpoint shows both."""
    print(f"\n{SEP}")
    print("SCENARIO: list_sessions_api")
    print(SEP)
    s1 = create_session()
    s2 = create_session()
    print(f"Created sessions: {s1}, {s2}")

    r = httpx.get(f"{BASE_URL}/sessions", headers=HEADERS, timeout=10)
    sessions = r.json()
    ids = [s["id"] for s in sessions]
    print(f"[API] GET /sessions -> {len(sessions)} sessions")
    for s in sessions:
        print(f"  id={s['id']}  messages={s['message_count']}  last_active={s['last_active'][:19]}")

    found = s1 in ids and s2 in ids
    print(f"Both sessions listed: {found}")


# -- Runner --

SCENARIOS = [
    scenario_greeting,
    scenario_write_file,
    scenario_read_file,
    scenario_list_directory,
    scenario_missing_file,
    scenario_run_command,
    scenario_multi_turn,
    scenario_chained_tools,
    scenario_session_persistence,
    scenario_list_sessions_api,
]

if __name__ == "__main__":
    names = set(sys.argv[1:])
    for fn in SCENARIOS:
        label = fn.__name__.replace("scenario_", "")
        if not names or label in names:
            try:
                fn()
            except Exception as e:
                print(f"\n[FAILED] {label}: {e}")

    print(f"\n{SEP}")
    print("Done.")
