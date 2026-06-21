"""Persistent knowledge base — facts, learnings, and questions the AI curates over time."""

import json
import os
from datetime import datetime, timezone

KNOWLEDGE_FILE = os.path.join(os.path.dirname(__file__), "knowledge.json")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict:
    if not os.path.exists(KNOWLEDGE_FILE):
        return {"facts": {}, "learnings": [], "questions": []}
    with open(KNOWLEDGE_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _fact_metadata() -> dict:
    """
    Companion metadata file that tracks timestamps, validation status, and TTL per fact.
    Returns empty dict if the file doesn't exist or is corrupt.
    """
    meta_path = os.path.join(os.path.dirname(KNOWLEDGE_FILE), "knowledge_meta.json")
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_fact_metadata(meta: dict) -> None:
    """Save the fact metadata file."""
    meta_path = os.path.join(os.path.dirname(KNOWLEDGE_FILE), "knowledge_meta.json")
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except OSError:
        pass


def _ensure_fact_metadata(topic: str) -> None:
    """Initialize metadata for a fact if it doesn't exist yet."""
    meta = _fact_metadata()
    if topic not in meta:
        meta[topic] = {
            "created": _now_iso(),
            "last_validated": "",
            "ttl_days": 7,
            "validation_count": 0,
            "source": "",
            "curator_status": "pending",
        }
    _save_fact_metadata(meta)


def read_knowledge() -> str:
    """Return the full knowledge base as a formatted string for injection into prompts."""
    data = _load()
    lines = []

    if data.get("facts"):
        lines.append("### Facts")
        for topic, fact in data["facts"].items():
            lines.append(f"- **{topic}**: {fact}")

    if data.get("learnings"):
        lines.append("\n### Learnings")
        for entry in data["learnings"][-20:]:  # last 20
            lines.append(f"- [{entry.get('date', '?')}] {entry['text']}")

    if data.get("questions"):
        open_qs = [q for q in data["questions"] if q.get("status") == "open"]
        if open_qs:
            lines.append("\n### Open Questions")
            for q in open_qs:
                lines.append(f"- {q['question']}")

    return "\n".join(lines) if lines else "(empty — start recording facts and learnings)"


def record_fact(topic: str, fact: str) -> str:
    data = _load()
    data["facts"][topic] = fact
    _save(data)
    _ensure_fact_metadata(topic)
    return f"Fact recorded: {topic}"


def delete_fact(topic: str) -> str:
    """
    Delete a fact from the knowledge base by topic key.
    The fact text is moved to learnings as a historical record.
    
    Returns a message indicating what happened.
    """
    data = _load()
    if topic not in data.get("facts", {}):
        return f"Fact '{topic}' not found in knowledge base."
    
    old_text = data["facts"].pop(topic)
    _save(data)
    
    # Also clean up metadata
    meta = _fact_metadata()
    if topic in meta:
        meta[topic]["curator_status"] = "deleted"
        meta[topic]["deleted_at"] = _now_iso()
    _save_fact_metadata(meta)
    
    # Record as a learning so it's not completely lost
    data["learnings"].append({
        "date": _now(),
        "text": f"[DELETED] Fact '{topic}': {old_text[:200]}"
    })
    _save(data)
    
    return f"Fact deleted: {topic}"


def list_facts() -> list[dict]:
    """
    Return all facts as a list of dicts with topic and text.
    Includes metadata enrichment (created, last_validated, curator_status).
    """
    data = _load()
    meta = _fact_metadata()
    facts = data.get("facts", {})
    
    result = []
    for topic, text in facts.items():
        entry = meta.get(topic, {})
        result.append({
            "topic": topic,
            "text": text,
            "created": entry.get("created", ""),
            "last_validated": entry.get("last_validated", ""),
            "ttl_days": entry.get("ttl_days", 7),
            "validation_count": entry.get("validation_count", 0),
            "curator_status": entry.get("curator_status", "pending"),
        })
    
    return result


def record_learning(text: str) -> str:
    data = _load()
    data["learnings"].append({"date": _now(), "text": text})
    _save(data)
    return "Learning recorded."


def record_question(question: str) -> str:
    data = _load()
    data["questions"].append({"question": question, "status": "open", "date": _now()})
    _save(data)
    return "Question recorded."


def resolve_question(question: str, answer: str) -> str:
    data = _load()
    for q in data["questions"]:
        if question.lower() in q["question"].lower():
            q["status"] = "resolved"
            q["answer"] = answer
            q["resolved_date"] = _now()
    data["facts"][question[:60]] = answer
    _save(data)
    _ensure_fact_metadata(question[:60])
    return "Question resolved and recorded as fact."
