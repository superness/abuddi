"""
DeepConsole 3-tier shared working memory.
Tiers: session (ephemeral), agent (per-hat), meta (global)
"""
import json
import os

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_store")


def _ns_path(tier: str, namespace: str) -> str:
    d = os.path.join(MEMORY_DIR, tier)
    os.makedirs(d, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in namespace)
    return os.path.join(d, f"{safe}.json")


def _load(tier: str, namespace: str) -> dict:
    path = _ns_path(tier, namespace)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(tier: str, namespace: str, data: dict) -> None:
    with open(_ns_path(tier, namespace), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get(tier: str, namespace: str, key: str | None = None) -> dict:
    data = _load(tier, namespace)
    if key:
        return {"memory": {key: data[key]}} if key in data else {"memory": {}}
    return {"memory": data}


def set_value(tier: str, namespace: str, key: str, value: str) -> dict:
    data = _load(tier, namespace)
    data[key] = value
    _save(tier, namespace, data)
    return {"ok": True}


def append_value(tier: str, namespace: str, key: str, value: str) -> dict:
    data = _load(tier, namespace)
    existing = data.get(key, [])
    if not isinstance(existing, list):
        existing = [existing]
    existing.append(value)
    data[key] = existing
    _save(tier, namespace, data)
    return {"ok": True}


def delete_key(tier: str, namespace: str, key: str) -> dict:
    data = _load(tier, namespace)
    data.pop(key, None)
    _save(tier, namespace, data)
    return {"ok": True}


def clear_namespace(tier: str, namespace: str) -> dict:
    path = _ns_path(tier, namespace)
    if os.path.exists(path):
        os.remove(path)
    return {"ok": True}


def search(tier: str, namespace: str, query: str) -> dict:
    data = _load(tier, namespace)
    q = query.lower()
    results = {k: v for k, v in data.items()
               if q in k.lower() or q in (v if isinstance(v, str) else json.dumps(v)).lower()}
    return {"results": results}


def list_namespaces(tier: str | None = None) -> dict:
    """List all namespaces across tiers, optionally filtered by tier."""
    result = {}
    tiers = [tier] if tier else ("session", "agent", "meta")
    for t in tiers:
        d = os.path.join(MEMORY_DIR, t)
        if not os.path.exists(d):
            result[t] = []
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
        result[t] = [f.replace(".json", "") for f in files]
    return result


def get_stats() -> dict:
    stats = {}
    for tier in ("session", "agent", "meta"):
        d = os.path.join(MEMORY_DIR, tier)
        if not os.path.exists(d):
            stats[tier] = {"namespaces": 0, "keys": 0}
            continue
        files = [f for f in os.listdir(d) if f.endswith(".json")]
        keys = 0
        for f in files:
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    keys += len(json.load(fh))
            except Exception:
                pass
        stats[tier] = {"namespaces": len(files), "keys": keys}
    return stats


def inject_session_memory(session_id: str, system_prompt: str) -> str:
    data = _load("session", f"session_{session_id}")
    if not data:
        return system_prompt
    lines = "\n".join(f"  {k}: {v}" for k, v in data.items())
    return system_prompt + f"\n\n## Working Memory (this session)\n{lines}"
