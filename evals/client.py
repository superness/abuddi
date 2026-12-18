"""HTTP client for the backend: sessions, streaming chat (with ask handling),
history, and seeding endpoints."""
from __future__ import annotations

import re
import time

import httpx

from .sse import SSEParser

DEFAULT_ASK_ANSWER = "Yes, go ahead. Use your best judgement and don't ask again."


def choose_ask_answer(question: str, scripted: list[dict] | None, default: str | None,
                      used: set[int] | None = None) -> tuple[str, int | None]:
    """Pick the answer for an `ask` event.

    `scripted` is a list of {"match": <regex, case-insensitive>, "answer": str,
    "once": bool}. The first entry whose regex matches the question wins; an
    entry without "match" matches anything. Entries marked once=True are
    skipped after use (`used` holds indexes already consumed). Falls back to
    `default`, then DEFAULT_ASK_ANSWER. Returns (answer, index or None)."""
    used = used if used is not None else set()
    for i, entry in enumerate(scripted or []):
        if entry.get("once") and i in used:
            continue
        pat = entry.get("match")
        if pat is None or re.search(pat, question or "", re.IGNORECASE):
            return str(entry.get("answer", "")), i
    return (default if default is not None else DEFAULT_ASK_ANSWER), None


def merge_tokens(events: list[dict]) -> list[dict]:
    """Collapse runs of token events (and subagent token events from the same
    child) into single events so traces stay readable. Keeps the first
    timestamp of each run."""
    out: list[dict] = []
    for ev in events:
        prev = out[-1] if out else None
        if (prev and ev["event"] == "token" and prev["event"] == "token"):
            prev["data"] = {"text": prev["data"].get("text", "") + ev["data"].get("text", "")}
            continue
        if (prev and ev["event"] == "subagent" and prev["event"] == "subagent"
                and isinstance(ev["data"], dict) and isinstance(prev["data"], dict)
                and ev["data"].get("phase") == "token" and prev["data"].get("phase") == "token"
                and ev["data"].get("session_id") == prev["data"].get("session_id")):
            prev["data"] = {**prev["data"], "text": prev["data"].get("text", "") + ev["data"].get("text", "")}
            continue
        out.append({**ev, "data": dict(ev["data"]) if isinstance(ev["data"], dict) else ev["data"]})
    return out


class Client:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url
        self.headers = {"Authorization": f"Bearer {token}"}
        self.http = httpx.Client(base_url=base_url, headers=self.headers, timeout=30)

    def close(self):
        self.http.close()

    # ── sessions ─────────────────────────────────────────────────────────
    def create_session(self, working_dir: str, backend: str = "abuddi-deepseek",
                       system_prompt: str | None = None) -> dict:
        body = {"backend": backend, "working_dir": working_dir}
        if system_prompt:
            body["system_prompt"] = system_prompt
        r = self.http.post("/sessions", json=body)
        r.raise_for_status()
        return r.json()

    def history(self, session_id: str) -> list:
        r = self.http.get(f"/sessions/{session_id}/history")
        r.raise_for_status()
        return r.json()["history"]

    def stop(self, session_id: str) -> None:
        try:
            self.http.post(f"/sessions/{session_id}/stop")
        except httpx.HTTPError:
            pass

    def respond(self, session_id: str, answer: str) -> int:
        # The ask queue is registered before the `ask` event is yielded, but
        # retry briefly on 409 in case we raced the server.
        for _ in range(20):
            r = self.http.post(f"/sessions/{session_id}/respond", json={"answer": answer})
            if r.status_code != 409:
                return r.status_code
            time.sleep(0.1)
        return 409

    def chat(self, session_id: str, message: str, timeout: float = 300.0,
             ask_answers: list[dict] | None = None, default_ask: str | None = None,
             browser_port: int | None = None, browser_token: str | None = None) -> dict:
        """Send one turn and stream it to completion.

        Returns {"events": [{"t", "event", "data"}...], "answer", "duration",
        "error", "timed_out", "asks": [{"question","answer"}]}. `t` is seconds
        since the request started. `ask` events are answered via /respond."""
        events: list[dict] = []
        asks: list[dict] = []
        used: set[int] = set()
        answer = None
        error = None
        timed_out = False
        t0 = time.monotonic()
        parser = SSEParser()
        body = {"message": message}
        if browser_port and browser_token:  # a fake Browser API (evals/fake_browser.py)
            body.update(browser_port=browser_port, browser_token=browser_token)
        try:
            with self.http.stream(
                "POST", f"/sessions/{session_id}/chat", json=body,
                timeout=httpx.Timeout(timeout, connect=10),
            ) as resp:
                if resp.status_code != 200:
                    resp.read()
                    return {"events": [], "answer": None, "duration": time.monotonic() - t0,
                            "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                            "timed_out": False, "asks": []}
                for line in resp.iter_lines():
                    ev = parser.feed(line)
                    if ev is None:
                        if time.monotonic() - t0 > timeout:
                            timed_out = True
                            break
                        continue
                    ev = {"t": round(time.monotonic() - t0, 3), **ev}
                    events.append(ev)
                    name, data = ev["event"], ev["data"]
                    if name == "ask":
                        q = data.get("question", "") if isinstance(data, dict) else str(data)
                        ans, idx = choose_ask_answer(q, ask_answers, default_ask, used)
                        if idx is not None:
                            used.add(idx)
                        status = self.respond(session_id, ans)
                        asks.append({"question": q, "answer": ans, "status": status})
                    elif name == "done":
                        answer = data.get("response") if isinstance(data, dict) else str(data)
                    elif name == "error":
                        error = data.get("message") if isinstance(data, dict) else str(data)
                    if time.monotonic() - t0 > timeout:
                        timed_out = True
                        break
        except httpx.ReadTimeout:
            timed_out = True
        except httpx.HTTPError as e:
            error = f"{type(e).__name__}: {e}"
        if timed_out:
            self.stop(session_id)
            error = error or f"turn timed out after {timeout:.0f}s"
        return {"events": merge_tokens(events), "answer": answer,
                "duration": round(time.monotonic() - t0, 3), "error": error,
                "timed_out": timed_out, "asks": asks}

    # ── seeding ──────────────────────────────────────────────────────────
    def seed_memory(self, tier: str, namespace: str, key: str, value) -> None:
        r = self.http.post(f"/memory/{tier}/{namespace}/{key}", json={"message": str(value)})
        r.raise_for_status()

    def seed_agent(self, spec: dict) -> dict:
        r = self.http.post("/agents", json=spec)
        r.raise_for_status()
        return r.json()

    def seed_grimoire(self, grimoire_id: str, title: str, chapters: list, endow: bool) -> None:
        r = self.http.post("/grimoires", json={"grimoire_id": grimoire_id, "title": title,
                                               "chapters": chapters})
        r.raise_for_status()
        if endow:
            r = self.http.post(f"/grimoires/{grimoire_id}/endow")
            r.raise_for_status()

    def disable_curator(self) -> None:
        """The knowledge-curator worm would revalidate (and may rewrite) facts
        in the background; keep it out of eval runs."""
        try:
            self.http.post("/brainworms/config",
                           params={"worm": "knowledge_curator", "enabled": "false"})
        except httpx.HTTPError:
            pass
