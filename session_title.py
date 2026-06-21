import os
import re
import logging

import openai

log = logging.getLogger("localllm")

TITLE_SYSTEM_PROMPT = (
    "You write a terse title of at most 8 words capturing a conversation's topic. "
    "Reply with ONLY the title — no quotes, no surrounding punctuation, no preamble."
)


def clean_title(raw: str) -> str:
    if not raw:
        return ""
    t = re.sub(r"\s+", " ", raw.strip().strip('"').strip("'").strip())
    words = t.split(" ")
    if len(words) > 8:
        t = " ".join(words[:8])
    return t.rstrip(" .,:;!-")[:60].rstrip()


def heuristic_summary(history: list) -> str | None:
    for msg in history or []:
        if msg.get("role") == "user":
            c = (msg.get("content") or "").strip()
            if c:
                c = re.sub(r"\s+", " ", c)
                return c[:70].rstrip() + ("…" if len(c) > 70 else "")
    return None


def first_user_text(history: list) -> str | None:
    for msg in history or []:
        if msg.get("role") == "user" and (msg.get("content") or "").strip():
            return msg["content"].strip()
    return None


def first_assistant_text(history: list) -> str | None:
    for msg in history or []:
        if msg.get("role") == "assistant" and (msg.get("content") or "").strip():
            return msg["content"].strip()
    return None


def _needs_title(session: dict) -> bool:
    if (session.get("summary") or "").strip():
        return False
    history = session.get("history") or []
    has_user = any(m.get("role") == "user" for m in history)
    has_asst = any(m.get("role") == "assistant" for m in history)
    return has_user and has_asst


def _make_client():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None
    return openai.AsyncOpenAI(api_key=api_key, base_url="https://api.deepseek.com")


async def generate_title(first_user: str, first_assistant: str | None) -> str | None:
    """One cheap flash title. Best-effort: returns None on any failure."""
    try:
        client = _make_client()
        if client is None:
            return None
        blob = (first_user or "")[:1000]
        if first_assistant:
            blob += "\n\nAssistant replied:\n" + first_assistant[:500]
        resp = await client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[
                {"role": "system", "content": TITLE_SYSTEM_PROMPT},
                {"role": "user", "content": blob},
            ],
            max_tokens=24,
            stream=False,
        )
        return clean_title(resp.choices[0].message.content or "") or None
    except Exception as e:
        log.warning("generate_title failed: %s", e)
        return None
