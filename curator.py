"""
DeepConsole Knowledge Curator — autonomous stale-fact revalidation agent.

The Curator is a background agent that periodically inspects every fact in
knowledge.json, launches a curator subagent (a lightweight LLM session) that
uses inspection tools (read_file, run_command, memory_get) to verify the
fact is still accurate, and then updates/retires/confirms each fact.

This is the "meta-cognitive" layer — an agent that watches over the agent's
own knowledge base and cleans up stale claims automatically.

Design:
  - curator.revalidate_all_facts() is the entry point (called by a brain worm)
  - For each fact older than CURATOR_MIN_DAYS, it spawns a subagent session
  - The subagent receives: the fact text, and a prompt instructing it to:
      1. Read relevant files to verify the claim
      2. Run commands / check memory to cross-reference
      3. Return a structured JSON verdict
  - Verdicts are applied to knowledge.json via knowledge.py
  - Facts that are CONFIRMED get their timestamp reset
  - Facts that are STALE get deleted
  - Facts that are UPDATED get overwritten with new text
"""

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone, timedelta
from typing import AsyncIterator

import knowledge as _knowledge

log = logging.getLogger("localllm.curator")

# ─── Constants ──────────────────────────────────────────────────────────────

# How old a fact must be (in days) before the curator bothers revalidating it.
# Facts younger than this are assumed still current.
CURATOR_MIN_DAYS = 7

# Maximum facts to revalidate in a single curator sweep.
CURATOR_MAX_FACTS_PER_SWEEP = 10

# Concurrent subagent sessions (rate limit on LLM calls).
CURATOR_MAX_CONCURRENT = 3

# The DeepSeek model to use for curator subagents.
CURATOR_MODEL = "deepseek-chat"

# Timeout per fact revalidation (seconds).
CURATOR_FACT_TIMEOUT = 60

# ─── Verdict Model ──────────────────────────────────────────────────────────

# Each fact revalidation returns one of these verdicts:
#   VERIFIED:       Fact is still accurate. Reset its timestamp.
#   STALE:          Fact is no longer true. Delete it.
#   UPDATED:        Fact needs updating. Replace with new text.
#   UNCERTAIN:      Could not determine. Leave as-is but flag for review.

VERDICT_TYPES = {"VERIFIED", "STALE", "UPDATED", "UNCERTAIN"}


# ═══════════════════════════════════════════════════════════════════════════
# Knowledge Base Extensions
# ═══════════════════════════════════════════════════════════════════════════

def _fact_metadata() -> dict:
    """
    Load the fact metadata file that tracks timestamps and TTL per fact.
    Each fact in knowledge.json gets a companion entry here.
    
    Structure:
    {
        "fact_topic": {
            "created": "2026-06-10T12:00:00",
            "last_validated": "2026-06-10T12:00:00",
            "ttl_days": 30,
            "validation_count": 3,
            "source": "session_abc123",
            "curator_status": "verified" | "stale" | "uncertain"
        }
    }
    """
    meta_path = os.path.join(os.path.dirname(_knowledge.KNOWLEDGE_FILE), "knowledge_meta.json")
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        log.warning("curator: malformed knowledge_meta.json, resetting")
        return {}


def _save_fact_metadata(meta: dict) -> None:
    """Save the fact metadata file."""
    meta_path = os.path.join(os.path.dirname(_knowledge.KNOWLEDGE_FILE), "knowledge_meta.json")
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except OSError as e:
        log.error("curator: failed to save knowledge_meta.json: %s", e)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _days_ago(iso_str: str) -> float:
    """Return how many days ago this ISO timestamp was. Returns inf if unparseable."""
    if not iso_str:
        return float("inf")
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() / 86400
    except (ValueError, TypeError):
        return float("inf")


def _init_fact_metadata(topic: str) -> None:
    """Ensure a fact has metadata, initializing defaults if not present."""
    meta = _fact_metadata()
    if topic not in meta:
        meta[topic] = {
            "created": _now_iso(),
            "last_validated": "",
            "ttl_days": CURATOR_MIN_DAYS,
            "validation_count": 0,
            "source": "",
            "curator_status": "pending",
        }
    _save_fact_metadata(meta)


def _get_facts_needing_revalidation() -> list[str]:
    """
    Return a list of fact topics that are old enough to need revalidation.
    A fact needs revalidation if:
      - It has never been validated (last_validated is empty)
      - OR its last_validated is older than ttl_days
      - AND it's been at least CURATOR_MIN_DAYS since creation
    """
    meta = _fact_metadata()
    # Load all current fact topics from knowledge.json
    data = _knowledge._load()
    all_topics = list(data.get("facts", {}).keys())

    if not all_topics:
        return []

    needs_reval = []
    for topic in all_topics:
        # Ensure metadata exists
        if topic not in meta:
            _init_fact_metadata(topic)
            meta = _fact_metadata()  # reload

        entry = meta.get(topic, {})
        created_ago = _days_ago(entry.get("created", ""))
        last_validated = entry.get("last_validated", "")
        ttl_days = entry.get("ttl_days", CURATOR_MIN_DAYS)

        # New fact isn't old enough yet
        if created_ago < CURATOR_MIN_DAYS:
            continue

        # Never validated → needs revalidation
        if not last_validated:
            needs_reval.append(topic)
            continue

        # Check if TTL has expired
        days_since_validation = _days_ago(last_validated)
        if days_since_validation >= ttl_days:
            needs_reval.append(topic)

    return needs_reval


# ═══════════════════════════════════════════════════════════════════════════
# Subagent Prompt
# ═══════════════════════════════════════════════════════════════════════════

CURATOR_SYSTEM_PROMPT = """You are an AI Knowledge Curator. Your job is to verify whether a fact stored in the knowledge base is still accurate by inspecting the actual state of the codebase and system.

You have access to these tools:
- read_file(path): Read a file to check its current contents
- run_command(command): Run a PowerShell command to check system state
- memory_get(tier, namespace, key): Check working memory entries
- list_directory(path): List files in a directory
- knowledge_read(): See all current facts (to check for contradictions)

Given a fact, you must:
1. Inspect the actual files, code, and system state that the fact describes
2. Determine if the fact is STILL ACCURATE
3. Return a structured verdict

CRITICAL RULES:
- DO NOT write or modify anything. You are read-only.
- Use the inspection tools (read_file, run_command, memory_get) to verify claims
- If you can find concrete evidence the fact is still true → VERIFIED
- If you can find concrete evidence the fact is out of date → STALE
- If you can determine the NEW correct version → UPDATED with new text
- If you cannot determine either way → UNCERTAIN

IMPORTANT: Return your verdict as a SINGLE LINE at the end of your response in exactly this JSON format:
{"verdict": "VERIFIED|STALE|UPDATED|UNCERTAIN", "new_text": "optional updated text if UPDATED", "evidence": "brief reason"}

Do NOT wrap the JSON in markdown fences. Output it on its own line starting with "VERDICT:".

If your verdict is VERIFIED or UNCERTAIN, do NOT include new_text.
If your verdict is STALE, set new_text to empty string.
If your verdict is UPDATED, provide the replacement fact text in new_text.
"""


async def _revalidate_one_fact(topic: str, fact_text: str, engine) -> dict:
    """
    Spawn a curator subagent session to revalidate a single fact.
    
    Args:
        topic: The fact topic/key
        fact_text: The fact text/content
        engine: The engine module (to create sessions and chat)
    
    Returns:
        dict with verdict, topic, old_text, new_text, evidence
    """
    log.info("curator: revalidating fact '%s'", topic)

    prompt = CURATOR_SYSTEM_PROMPT + f"\n\nFact to verify: **{topic}**: {fact_text}"

    # Create a subagent session (headless — no ask_user allowed)
    session = engine.create_session(
        system_prompt=prompt,
        backend="deepseek",
        owner="curator",
        is_subagent=True,
    )
    session_id = session["id"]

    user_message = (
        f"Please verify this knowledge base fact by inspecting the system:\n\n"
        f"**{topic}**: {fact_text}\n\n"
        f"Read relevant files, check memory, run commands to determine if this is still accurate. "
        f"Then return your verdict in the required JSON format."
    )

    try:
        full_response = ""
        async for event in engine.chat_session(session_id, user_message, owner="curator"):
            if event["event"] == "token":
                full_response += event["data"]["text"]
            elif event["event"] == "done":
                pass
            elif event["event"] == "error":
                log.error("curator: subagent error for fact '%s': %s", topic, event["data"].get("message", ""))
                return _fail_verdict(topic, fact_text, f"Subagent error: {event['data'].get('message', 'unknown')}")

        # Parse the verdict from the response
        return _parse_verdict(topic, fact_text, full_response)

    except asyncio.TimeoutError:
        log.warning("curator: timed out revalidating fact '%s'", topic)
        return _fail_verdict(topic, fact_text, "Timed out")
    except Exception as e:
        log.error("curator: exception revalidating fact '%s': %s", topic, e, exc_info=True)
        return _fail_verdict(topic, fact_text, f"Exception: {e}")
    finally:
        try:
            engine.delete_session(session_id, owner="curator")
        except Exception:
            pass


def _parse_verdict(topic: str, old_text: str, response: str) -> dict:
    """
    Parse the JSON verdict from the subagent's response.
    
    Expected format: a line starting with VERDICT: followed by JSON:
    VERDICT: {"verdict": "VERIFIED|STALE|UPDATED|UNCERTAIN", "new_text": "...", "evidence": "..."}
    """
    # Try to find the VERDICT line
    verdict_pattern = re.compile(r'VERDICT:\s*(\{.*?\})', re.DOTALL)
    match = verdict_pattern.search(response)

    if match:
        try:
            result = json.loads(match.group(1))
            verdict = result.get("verdict", "UNCERTAIN").upper()
            if verdict not in VERDICT_TYPES:
                verdict = "UNCERTAIN"
            return {
                "verdict": verdict,
                "topic": topic,
                "old_text": old_text,
                "new_text": result.get("new_text", "") if verdict == "UPDATED" else "",
                "evidence": result.get("evidence", "No evidence provided"),
            }
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("curator: failed to parse verdict JSON for '%s': %s", topic, e)

    # Fallback: try to find any JSON object in the response
    json_pattern = re.compile(r'\{.*?"verdict".*?\}', re.DOTALL)
    fallback_match = json_pattern.search(response)
    if fallback_match:
        try:
            result = json.loads(fallback_match.group())
            verdict = result.get("verdict", "UNCERTAIN").upper()
            if verdict not in VERDICT_TYPES:
                verdict = "UNCERTAIN"
            return {
                "verdict": verdict,
                "topic": topic,
                "old_text": old_text,
                "new_text": result.get("new_text", "") if verdict == "UPDATED" else "",
                "evidence": result.get("evidence", "Parsed from fallback JSON match"),
            }
        except (json.JSONDecodeError, KeyError):
            pass

    # Could not parse → UNCERTAIN
    return {
        "verdict": "UNCERTAIN",
        "topic": topic,
        "old_text": old_text,
        "new_text": "",
        "evidence": "Could not parse verdict from subagent response",
    }


def _fail_verdict(topic: str, old_text: str, reason: str) -> dict:
    """Return an UNCERTAIN verdict for a failed revalidation."""
    return {
        "verdict": "UNCERTAIN",
        "topic": topic,
        "old_text": old_text,
        "new_text": "",
        "evidence": reason,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Applying Verdicts
# ═══════════════════════════════════════════════════════════════════════════

def _apply_verdict(verdict_result: dict) -> dict:
    """
    Apply a curator verdict to the knowledge base.
    
    Returns a record of what was done.
    """
    topic = verdict_result["topic"]
    verdict = verdict_result["verdict"]
    evidence = verdict_result.get("evidence", "")

    record = {
        "topic": topic,
        "verdict": verdict,
        "evidence": evidence,
        "old_text": verdict_result.get("old_text", ""),
        "new_text": "",
        "action": "",
    }

    if verdict == "VERIFIED":
        # Fact is confirmed — update its last_validated timestamp
        meta = _fact_metadata()
        if topic in meta:
            meta[topic]["last_validated"] = _now_iso()
            meta[topic]["validation_count"] = meta[topic].get("validation_count", 0) + 1
            meta[topic]["curator_status"] = "verified"
        _save_fact_metadata(meta)
        record["action"] = "confirmed"
        log.info("curator: CONFIRMED fact '%s' — still accurate", topic)

    elif verdict == "STALE":
        # Fact is outdated — delete it from knowledge.json
        data = _knowledge._load()
        if topic in data.get("facts", {}):
            # Retire: move to a learnings entry so it's not lost
            old_text = data["facts"].pop(topic)
            _knowledge._save(data)
            # Also remove metadata
            meta = _fact_metadata()
            if topic in meta:
                meta[topic]["curator_status"] = "stale"
                meta[topic]["retired_at"] = _now_iso()
            _save_fact_metadata(meta)
            # Record as a learning so it's not completely forgotten
            _knowledge.record_learning(
                f"[CURATOR] Retired stale fact '{topic}': {old_text[:200]}"
            )
            record["action"] = "retired"
            record["new_text"] = old_text
            log.info("curator: RETIRED stale fact '%s'", topic)
        else:
            record["action"] = "already_deleted"
            log.info("curator: fact '%s' already deleted from knowledge.json", topic)

    elif verdict == "UPDATED":
        # Fact needs updating — overwrite with new text
        new_text = verdict_result.get("new_text", "")
        if new_text:
            data = _knowledge._load()
            data["facts"][topic] = new_text
            _knowledge._save(data)
            meta = _fact_metadata()
            if topic in meta:
                meta[topic]["last_validated"] = _now_iso()
                meta[topic]["validation_count"] = meta[topic].get("validation_count", 0) + 1
                meta[topic]["curator_status"] = "updated"
            _save_fact_metadata(meta)
            record["action"] = "updated"
            record["new_text"] = new_text
            log.info("curator: UPDATED fact '%s'", topic)
        else:
            # UPDATED verdict but no new_text — treat as UNCERTAIN
            verdict_result["verdict"] = "UNCERTAIN"
            return _apply_verdict(verdict_result)

    elif verdict == "UNCERTAIN":
        # Could not determine — flag for human review
        meta = _fact_metadata()
        if topic in meta:
            meta[topic]["curator_status"] = "uncertain"
            meta[topic]["last_check_evidence"] = evidence
        _save_fact_metadata(meta)
        record["action"] = "flagged_uncertain"
        log.info("curator: UNCERTAIN about fact '%s' — needs human review", topic)

    return record


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════

async def revalidate_all_facts(engine) -> list[dict]:
    """
    Main curator entry point.
    
    1. Loads knowledge.json and identifies facts needing revalidation
    2. For each eligible fact, spawns a curator subagent
    3. Applies verdicts to the knowledge base
    4. Returns a summary of what happened
    
    engine: the engine module (passed in to break circular import)
    
    Returns a list of verdict records.
    """
    topics = _get_facts_needing_revalidation()
    if not topics:
        log.info("curator: no facts need revalidation")
        return []

    # Load the current facts
    data = _knowledge._load()
    facts = data.get("facts", {})

    # Cap the number of facts we process per sweep
    topics_to_process = topics[:CURATOR_MAX_FACTS_PER_SWEEP]

    log.info("curator: revalidating %d/%d facts that need checking",
             len(topics_to_process), len(topics))

    # Process with concurrency limit
    sem = asyncio.Semaphore(CURATOR_MAX_CONCURRENT)

    async def _process(topic: str) -> dict:
        async with sem:
            fact_text = facts.get(topic, "")
            if not fact_text:
                log.warning("curator: fact '%s' has empty text, skipping", topic)
                return {
                    "verdict": "UNCERTAIN",
                    "topic": topic,
                    "old_text": "",
                    "new_text": "",
                    "evidence": "Fact has empty text in knowledge.json",
                }
            result = await _revalidate_one_fact(topic, fact_text, engine)
            return result

    results = await asyncio.gather(*[_process(t) for t in topics_to_process])

    # Apply verdicts
    records = []
    for result in results:
        record = _apply_verdict(result)
        records.append(record)

    return records


# ═══════════════════════════════════════════════════════════════════════════
# Utility: Get curator status for the UI / API
# ═══════════════════════════════════════════════════════════════════════════

def get_curator_status() -> dict:
    """
    Return the current curator status:
    - Total facts tracked
    - Facts by curator_status
    - Facts needing revalidation
    - Timestamp of last sweep
    """
    meta = _fact_metadata()
    all_data = _knowledge._load()
    all_topics = set(all_data.get("facts", {}).keys())
    meta_topics = set(meta.keys())

    # Count stats
    status_counts = {}
    for topic, entry in meta.items():
        status = entry.get("curator_status", "pending")
        status_counts[status] = status_counts.get(status, 0) + 1

    needs_reval = _get_facts_needing_revalidation()

    return {
        "total_facts_in_knowledge": len(all_topics),
        "total_facts_tracked": len(meta_topics),
        "statuses": status_counts,
        "needs_revalidation": len(needs_reval),
        "needs_revalidation_topics": needs_reval[:20],  # cap for API response
        "curator_min_days": CURATOR_MIN_DAYS,
        "max_per_sweep": CURATOR_MAX_FACTS_PER_SWEEP,
    }


def reset_fact_validation(topic: str) -> dict:
    """
    Reset a fact's validation state so it will be re-checked on the next sweep.
    Useful if a human wants to force re-validation of a specific fact.
    """
    meta = _fact_metadata()
    if topic in meta:
        meta[topic]["last_validated"] = ""
        meta[topic]["curator_status"] = "pending"
        _save_fact_metadata(meta)
        return {"ok": True, "topic": topic, "action": "reset_for_revalidation"}
    else:
        _init_fact_metadata(topic)
        return {"ok": True, "topic": topic, "action": "initialized"}


