"""Staged context compaction for session history.

Replaces blind FIFO eviction (safety.prune_history) with a staged reduction
that moves information into DeepConsole's durable stores instead of deleting it:
  Stage A — stub bulky old tool results (lossless for reasoning)
  Stage B — flash-summarize the evicted prefix into a running summary
  Stage C — record durable facts to the knowledge base (Ghost-on-evict)
See docs/superpowers/specs/2026-06-10-context-compaction-design.md
"""
import json as _json
import logging
import os
import re

import openai

import knowledge as _knowledge
from safety import _estimate_tokens, MAX_CONTEXT_TOKENS, prune_history, sanitize_history

log = logging.getLogger("localllm.context")

COMPACT_TARGET_TOKENS = int(os.environ.get("COMPACT_TARGET_TOKENS", "600000"))  # compact DOWN to this (hysteresis below MAX)
RECENCY_WINDOW = 6              # last N messages always kept verbatim
TOOL_STUB_THRESHOLD = 200       # only stub tool results larger than this

_COMPACT_MARK = "_compacted"


def _render_summary_message(summary: str) -> dict:
    """The single synthetic system message that holds the running summary."""
    return {
        "role": "system",
        "content": "## Earlier conversation (compacted)\n" + summary,
        _COMPACT_MARK: True,
    }


def _stub_old_tool_results(history: list) -> int:
    """Stage A: replace bulky old tool-result content with a stub, in place.

    Skips history[0], the compaction-summary message, and the recency window.
    Keeps tool_call_id so sanitize_history pairing stays valid.
    Returns the number of messages stubbed.
    """
    n = len(history)
    recency_start = max(1, n - RECENCY_WINDOW)
    stubbed = 0
    for i in range(1, recency_start):
        m = history[i]
        if m.get(_COMPACT_MARK):
            continue
        if m.get("role") == "tool":
            content = str(m.get("content", ""))
            if len(content) > TOOL_STUB_THRESHOLD and not content.startswith(
                "[tool result elided"
            ):
                m["content"] = f"[tool result elided — {len(content)} chars]"
                stubbed += 1
    return stubbed


SUMMARIZE_SYSTEM_PROMPT = (
    "You compress part of an AI assistant's conversation history into durable "
    "memory. Reply with ONLY a JSON object of the form "
    '{"summary": "<concise running summary: what happened, decisions made, '
    'files touched, current state>", "facts": ["<durable fact>", ...]}. '
    "The summary must be self-contained prose under 200 words. facts is a list "
    "of 0-8 stable, reusable facts worth remembering across sessions; omit "
    "ephemeral chatter. Output nothing but the JSON."
)


def _parse_summary_response(raw: str) -> dict | None:
    """Parse the flash summarizer's JSON reply. Returns None on any problem."""
    if not raw:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = _json.loads(cleaned)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    summary = str(data.get("summary") or "").strip()
    if not summary:
        return None
    facts_raw = data.get("facts")
    if not isinstance(facts_raw, list):
        facts_raw = []
    facts = [str(f).strip() for f in facts_raw if str(f).strip()]
    return {"summary": summary, "facts": facts}


def _make_client():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None
    return openai.AsyncOpenAI(api_key=api_key, base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))


async def _flash_summarize(text: str) -> dict | None:
    """One cheap flash summary. Best-effort: returns None on any failure."""
    try:
        client = _make_client()
        if client is None:
            return None
        resp = await client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[
                {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
                {"role": "user", "content": text[:24000]},
            ],
            max_tokens=600,
            stream=False,
        )
        return _parse_summary_response(resp.choices[0].message.content or "")
    except Exception as e:
        log.warning("_flash_summarize failed: %s", e)
        return None


def _render_prefix_for_summary(prior_summary: str, prefix_msgs: list) -> str:
    """Build the text blob handed to the flash summarizer from the evicted prefix."""
    parts = []
    if prior_summary:
        parts.append("Summary so far:\n" + prior_summary)
    parts.append("New conversation turns to fold in:")
    for m in prefix_msgs:
        role = m.get("role", "?")
        content = str(m.get("content", ""))
        if m.get("tool_calls"):
            names = ", ".join(
                tc.get("function", {}).get("name", "?") for tc in m["tool_calls"]
            )
            content = (content + f" [called tools: {names}]").strip()
        parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


async def compact_session(session: dict, owner: str | None = None,
                          *, summarize=_flash_summarize) -> bool:
    """Reduce session['history'] below the token budget via staged compaction.

    Mutates session in place (history + compaction_summary). The caller persists
    the session. Returns True if any compaction occurred.
    """
    history = session.get("history") or []
    if _estimate_tokens(history) <= MAX_CONTEXT_TOKENS:
        return False

    log.debug("compact_session: history over budget, owner=%s", owner)
    changed = False

    # Stage A: stub bulky old tool results
    if _stub_old_tool_results(history):
        changed = True
    if _estimate_tokens(history) <= COMPACT_TARGET_TOKENS:
        session["history"] = history
        return changed

    # Stage B: summarize + fold the evictable prefix
    n = len(history)
    recency_start = max(1, n - RECENCY_WINDOW)
    prefix_idx = [i for i in range(1, recency_start) if not history[i].get(_COMPACT_MARK)]
    if not prefix_idx:
        # Nothing evictable beyond the recency window — fall back to the
        # legacy FIFO trim so we never hand the backend an over-budget history.
        history, pruned = prune_history(history)
        session["history"] = sanitize_history(history)
        return changed or pruned

    prefix_msgs = [history[i] for i in prefix_idx]
    prior_summary = (session.get("compaction_summary") or "").strip()
    blob = _render_prefix_for_summary(prior_summary, prefix_msgs)

    result = await summarize(blob)

    prefix_set = set(prefix_idx)
    keep = [history[0]] + [
        m for i, m in enumerate(history)
        if i != 0 and i not in prefix_set and not m.get(_COMPACT_MARK)
    ]

    if result and result.get("summary"):
        session["compaction_summary"] = result["summary"]
        keep.insert(1, _render_summary_message(result["summary"]))
        # Stage C: Ghost-on-evict — record durable facts
        for fact in result.get("facts", []):
            try:
                _knowledge.record_learning(fact)
            except Exception as e:
                log.warning("record_learning failed: %s", e)
    else:
        # Flash failed -> plain FIFO drop of the prefix. Clear any prior
        # summary so a future refold doesn't reference a now-absent message.
        session.pop("compaction_summary", None)

    # Final backstop: guarantee we're under MAX even if the recency window
    # itself is pathologically large, and drop any tool message orphaned when
    # its assistant tool_calls turn fell in the evicted prefix (so we never
    # persist an orphan into the session JSON — the backends sanitize too, but
    # only at the API boundary on the next turn).
    keep, _ = prune_history(keep)
    session["history"] = sanitize_history(keep)
    return True
