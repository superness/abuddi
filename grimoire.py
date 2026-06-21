"""
DeepConsole Grimoire System — persistent reference books for AI.

Each grimoire is a structured book stored as a JSON file in the grimoires/
directory. A grimoire has chapters with headings and content. Grimoires can be
"endowed" (marked active), which causes their contents to be injected into
the AI's system prompt, giving it specialized knowledge at runtime.

Complementary to the skill system:
  - Skills = Agent's innate capabilities (list in agent JSON)
  - Grimoires = External reference knowledge (persistent books with chapters)
"""
import json
import os
import re
from datetime import datetime, timezone

GRIMOIRE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grimoires")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir():
    os.makedirs(GRIMOIRE_DIR, exist_ok=True)


def _path(grimoire_id: str) -> str:
    """Get filesystem path for a grimoire. Sanitizes the ID for safe filenames."""
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in grimoire_id)
    return os.path.join(GRIMOIRE_DIR, f"{safe}.json")


def _load(grimoire_id: str) -> dict | None:
    """Load a grimoire from disk, or None if not found."""
    path = _path(grimoire_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    """Save a grimoire to disk, updating its updated_at timestamp."""
    _ensure_dir()
    path = _path(data["id"])
    data["updated_at"] = _now()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _make_chapter_id(heading: str) -> str:
    """Convert a heading string to a URL-safe chapter ID."""
    safe = heading.lower().strip()
    safe = re.sub(r'[^a-z0-9\s-]', '', safe)
    safe = safe.replace(' ', '-')
    return safe[:50]


# ═══════════════════════════════════════════════════════════════════════════
# Public API — called by tools.py and server.py
# ═══════════════════════════════════════════════════════════════════════════

def create_grimoire(grimoire_id: str, title: str, chapters: list) -> str:
    """
    Create a new grimoire with the given id, title, and chapters.
    chapters must be a list of dicts with 'heading' and 'content' keys.
    Returns a human-readable result string.
    """
    existing = _load(grimoire_id)
    if existing:
        return f"Error: Grimoire '{grimoire_id}' already exists"

    if not isinstance(chapters, list):
        return "Error: chapters must be a list of dicts with 'heading' and 'content'"

    formatted_chapters = []
    for ch in chapters:
        if not isinstance(ch, dict) or 'heading' not in ch or 'content' not in ch:
            return "Error: Each chapter must be a dict with 'heading' and 'content'"
        formatted_chapters.append({
            "id": _make_chapter_id(ch['heading']),
            "title": ch['heading'],
            "content": ch['content'],
            "updated_at": _now(),
        })

    grimoire = {
        "id": grimoire_id,
        "title": title,
        "description": "",
        "created_at": _now(),
        "updated_at": _now(),
        "chapters": formatted_chapters,
        "tags": [],
        "endowed": False,
    }
    _save(grimoire)
    return f"Created grimoire '{grimoire_id}' with {len(formatted_chapters)} chapter(s)"


def read_grimoire(grimoire_id: str) -> str:
    """
    Read a grimoire by its ID. Returns a formatted string for the AI tool.
    """
    grimoire = _load(grimoire_id)
    if not grimoire:
        return f"Error: Grimoire '{grimoire_id}' not found"

    lines = [
        f"Book: {grimoire.get('title', grimoire['id'])}",
    ]
    if grimoire.get('description'):
        lines.append(f"  {grimoire['description']}")
    lines.append(f"  ID: {grimoire['id']}")
    lines.append(f"  Chapters: {len(grimoire.get('chapters', []))}")
    lines.append(f"  Tags: {', '.join(grimoire.get('tags', [])) or '(none)'}")
    lines.append(f"  Endowed: {'YES' if grimoire.get('endowed') else 'NO'}")
    lines.append(f"  Created: {grimoire.get('created_at', '?')}")
    lines.append(f"  Updated: {grimoire.get('updated_at', '?')}")
    lines.append("")

    for i, ch in enumerate(grimoire.get('chapters', []), 1):
        content = ch.get('content', '')
        if len(content) > 1000:
            content = content[:1000] + "\n  ...(truncated)..."
        lines.append(f"  [{i}] {ch.get('title', ch.get('id', '?'))}")
        lines.append(f"      {content}")

    return "\n".join(lines)


def get_grimoire(grimoire_id: str) -> dict | None:
    """
    Read a grimoire returning raw JSON data. Used by server.py endpoints.
    Returns None if not found.
    """
    return _load(grimoire_id)


def write_grimoire(grimoire_id: str, title: str = None, chapters: list = None) -> str:
    """
    Update an existing grimoire. Only provided fields are updated.
    """
    grimoire = _load(grimoire_id)
    if not grimoire:
        return f"Error: Grimoire '{grimoire_id}' not found"

    if title is not None:
        grimoire['title'] = title

    if chapters is not None:
        if not isinstance(chapters, list):
            return "Error: chapters must be a list of dicts with 'heading' and 'content'"
        formatted = []
        for ch in chapters:
            if not isinstance(ch, dict) or 'heading' not in ch or 'content' not in ch:
                return "Error: Each chapter must be a dict with 'heading' and 'content'"
            formatted.append({
                "id": ch['heading'].lower().replace(' ', '-'),
                "title": ch['heading'],
                "content": ch['content'],
                "updated_at": _now(),
            })
        grimoire['chapters'] = formatted

    _save(grimoire)
    return f"Updated grimoire '{grimoire_id}'"


def list_grimoires() -> list:
    """
    List all grimoires returning metadata (no chapter content).
    Returns a list of dicts.
    """
    _ensure_dir()
    result = []
    for filename in sorted(os.listdir(GRIMOIRE_DIR)):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(GRIMOIRE_DIR, filename)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            result.append({
                "id": data["id"],
                "title": data.get("title", data["id"]),
                "description": data.get("description", ""),
                "chapters": len(data.get("chapters", [])),
                "tags": data.get("tags", []),
                "endowed": data.get("endowed", False),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
            })
        except Exception:
            pass
    return result


def search_grimoires(query: str) -> list:
    """
    Search across all grimoires by title and chapter content.
    Returns a list of matching grimoires with match context.
    """
    _ensure_dir()
    q = query.lower()
    results = []
    for filename in sorted(os.listdir(GRIMOIRE_DIR)):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(GRIMOIRE_DIR, filename)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        matches = []
        if q in data.get("title", "").lower():
            matches.append("title")
        if q in data.get("description", "").lower():
            matches.append("description")
        for ch in data.get("chapters", []):
            if q in ch.get("title", "").lower():
                matches.append(f"chapter:{ch['id']}")
            elif q in ch.get("content", "").lower():
                matches.append(f"content:{ch['id']}")

        if matches:
            results.append({
                "id": data["id"],
                "title": data.get("title", data["id"]),
                "matches": matches,
                "endowed": data.get("endowed", False),
            })

    return results


def delete_grimoire(grimoire_id: str) -> str:
    """
    Delete a grimoire by its ID.
    """
    path = _path(grimoire_id)
    if not os.path.exists(path):
        return f"Error: Grimoire '{grimoire_id}' not found"
    os.remove(path)
    return f"Deleted grimoire '{grimoire_id}'"


def endow_grimoire(grimoire_id: str) -> str:
    """
    Endow (equip) a grimoire so its content is injected into the AI's
    system prompt for every session.
    """
    grimoire = _load(grimoire_id)
    if not grimoire:
        return f"Error: Grimoire '{grimoire_id}' not found"
    grimoire["endowed"] = True
    _save(grimoire)
    return f"Endowed grimoire '{grimoire_id}'"


def unequip_grimoire(grimoire_id: str) -> str:
    """
    Unequip a grimoire, removing it from the endowed list so it's no
    longer injected into the system prompt.
    """
    grimoire = _load(grimoire_id)
    if not grimoire:
        return f"Error: Grimoire '{grimoire_id}' not found"
    grimoire["endowed"] = False
    _save(grimoire)
    return f"Unequipped grimoire '{grimoire_id}'"


def list_endowed() -> list:
    """
    List all currently endowed grimoires with their IDs and titles.
    Returns a list of dicts.
    """
    _ensure_dir()
    result = []
    for filename in sorted(os.listdir(GRIMOIRE_DIR)):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(GRIMOIRE_DIR, filename)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("endowed", False):
                result.append({
                    "id": data["id"],
                    "title": data.get("title", data["id"]),
                    "description": data.get("description", ""),
                    "chapters": len(data.get("chapters", [])),
                    "tags": data.get("tags", []),
                })
        except Exception:
            pass
    return result


def format_endowed_for_prompt() -> str:
    """
    Format all endowed grimoires as a readable prompt section.
    Called by engine.py to inject into system prompts.
    """
    endowed = list_endowed()
    if not endowed:
        return ""

    sections = []
    for info in endowed:
        grimoire = _load(info["id"])
        if not grimoire:
            continue
        lines = [f"### Book: {grimoire.get('title', grimoire['id'])}"]
        if grimoire.get("description"):
            lines.append(f"*{grimoire['description']}*")
        lines.append(f"(id: {grimoire['id']}, {len(grimoire.get('chapters', []))} chapters)\n")
        for ch in grimoire.get("chapters", []):
            content = ch.get("content", "")
            if len(content) > 5000:
                content = content[:5000] + "\n...(truncated)..."
            lines.append(f"**{ch.get('title', ch.get('id', 'Chapter'))}:**")
            lines.append(content)
            lines.append("")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def set_tags(grimoire_id: str, tags: list) -> str:
    """Set tags on a grimoire for search/filter."""
    grimoire = _load(grimoire_id)
    if not grimoire:
        return f"Error: Grimoire '{grimoire_id}' not found"
    grimoire["tags"] = tags
    _save(grimoire)
    return f"Set tags for '{grimoire_id}': {', '.join(tags)}"
