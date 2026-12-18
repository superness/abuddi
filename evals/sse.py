"""Minimal Server-Sent-Events parser for abuddi's chat stream.

server._sse() writes ``event: <name>\\ndata: <json>\\n\\n``. The parser is fed one
line at a time (as httpx.iter_lines() yields them) and returns a completed
event when a blank line closes a block.
"""
from __future__ import annotations

import json


class SSEParser:
    def __init__(self) -> None:
        self._event: str | None = None
        self._data: list[str] = []

    def feed(self, line: str) -> dict | None:
        """Feed one line (without its newline). Returns {"event", "data"} when
        a block completes, else None. Non-JSON data is kept as a raw string."""
        line = line.rstrip("\r")
        if line == "":
            return self._flush()
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value.strip()
        elif field == "data":
            self._data.append(value)
        return None

    def close(self) -> dict | None:
        """Flush a trailing block that was not followed by a blank line."""
        return self._flush()

    def _flush(self) -> dict | None:
        if self._event is None and not self._data:
            return None
        raw = "\n".join(self._data)
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = raw
        ev = {"event": self._event or "message", "data": data}
        self._event, self._data = None, []
        return ev


def parse_lines(lines) -> list[dict]:
    """Parse an iterable of lines into a list of events (for tests/replays)."""
    p = SSEParser()
    out = []
    for line in lines:
        ev = p.feed(line)
        if ev is not None:
            out.append(ev)
    ev = p.close()
    if ev is not None:
        out.append(ev)
    return out
