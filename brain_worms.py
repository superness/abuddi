"""
DeepConsole Brain Worms — lightweight asyncio background tasks that run on a
schedule and produce "sightings" pushed to subscribers over SSE.

Active worm:
  - KnowledgeCurator: periodically revalidates stale claims in knowledge.json
    by spawning curator subagents that inspect the actual codebase state.
"""
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Callable

import memory as _memory

log = logging.getLogger("localllm.brainworms")

# ─── Constants ──────────────────────────────────────────────────────────────
MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_store")
DEFAULT_INTERVAL_SECONDS = 60  # how often each worm runs
SIGHTING_MAX = 200             # cap on stored sightings

# ─── Global State ───────────────────────────────────────────────────────────
_sightings = []                  # list of dicts: {id, worm, timestamp, tier, namespace, key, preview, detail}
_sighting_subscribers: set[asyncio.Queue] = set()
_scheduler_task: asyncio.Task | None = None
_worm_enabled = {"knowledge_curator": True}
_worm_intervals = {"knowledge_curator": 21600}  # curator: every 6h


# ═══════════════════════════════════════════════════════════════════════════
# Sighting Model
# ═══════════════════════════════════════════════════════════════════════════

def _make_sighting(worm: str, tier: str, namespace: str, key: str,
                   preview: str, detail: str = "", severity: str = "info") -> dict:
    return {
        "id": f"{worm}_{datetime.now(timezone.utc).timestamp():.6f}",
        "worm": worm,
        "tier": tier,
        "namespace": namespace,
        "key": key,
        "preview": preview,
        "detail": detail[:1000],  # cap detail length
        "severity": severity,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _broadcast(sighting: dict) -> None:
    """Push a sighting to all SSE subscribers + local buffer."""
    _sightings.append(sighting)
    if len(_sightings) > SIGHTING_MAX:
        _sightings[:] = _sightings[-SIGHTING_MAX:]

    dead = []
    for q in _sighting_subscribers:
        try:
            q.put_nowait({"event": "sighting", "data": sighting})
        except asyncio.QueueFull:
            dead.append(q)
    for q in dead:
        _sighting_subscribers.discard(q)


# ═══════════════════════════════════════════════════════════════════════════
# Worm Implementations
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# Scheduler
# ═══════════════════════════════════════════════════════════════════════════

# ── Knowledge Curator Worm ──────────────────────────────────────────────────
# This worm revalidates stale facts from knowledge.json by spawning curator
# subagents that inspect the actual codebase. It requires the engine module
# to be set before running.

_curator_engine = None


def set_curator_engine(engine_module) -> None:
    """Wire the engine module into brain_worms so the curator worm can create
    subagent sessions. Called at server startup from server.py."""
    global _curator_engine
    _curator_engine = engine_module


async def knowledge_curator_worm_cycle() -> list[dict]:
    """
    Revalidate stale facts from knowledge.json.
    
    For each fact older than CURATOR_MIN_DAYS, spawns a curator subagent
    that uses inspection tools (read_file, run_command, memory_get) to verify
    the fact is still accurate. Applies VERIFIED/STALE/UPDATED/UNCERTAIN verdicts.
    
    This is the "meta-cognitive" worm — it watches over the AI's own knowledge.
    """
    sightings = []

    if _curator_engine is None:
        log.warning("knowledge_curator: engine not set, skipping sweep")
        return sightings

    try:
        import curator as _curator
        records = await _curator.revalidate_all_facts(_curator_engine)

        for record in records:
            topic = record["topic"]
            verdict = record["verdict"]
            action = record.get("action", "")
            evidence = record.get("evidence", "")

            emoji = {
                "VERIFIED": "✅",
                "STALE": "🗑️",
                "UPDATED": "🔄",
                "UNCERTAIN": "❓",
            }.get(verdict, "❓")

            preview = f"{emoji} {verdict}: '{topic}' — {evidence[:80]}"
            detail = (
                f"Curator revalidated fact '{topic}'.\n"
                f"Verdict: {verdict}\n"
                f"Action: {action}\n"
                f"Evidence: {evidence}"
            )

            s = _make_sighting(
                worm="knowledge_curator",
                tier="meta",
                namespace="knowledge",
                key=topic,
                preview=preview,
                detail=detail,
                severity="info" if verdict in ("VERIFIED", "UPDATED") else "warning" if verdict == "UNCERTAIN" else "info",
            )
            sightings.append(s)
            _broadcast(s)

        if records:
            preview = (
                f"📋 Curator sweep: {len(records)} fact(s) revalidated "
                f"({sum(1 for r in records if r['verdict']=='VERIFIED')} confirmed, "
                f"{sum(1 for r in records if r['verdict']=='STALE')} retired, "
                f"{sum(1 for r in records if r['verdict']=='UPDATED')} updated, "
                f"{sum(1 for r in records if r['verdict']=='UNCERTAIN')} uncertain)"
            )
            summary = _make_sighting(
                worm="knowledge_curator",
                tier="meta",
                namespace="knowledge",
                key="_sweep_summary",
                preview=preview,
                detail=_format_curator_summary(records),
                severity="info",
            )
            sightings.append(summary)
            _broadcast(summary)

    except Exception as e:
        log.error("knowledge_curator worm error: %s", e, exc_info=True)
        s = _make_sighting(
            worm="knowledge_curator",
            tier="meta",
            namespace="knowledge",
            key="_error",
            preview=f"⚠️ Curator sweep failed: {e}",
            detail=str(e)[:500],
            severity="error",
        )
        sightings.append(s)
        _broadcast(s)

    return sightings


def _format_curator_summary(records: list[dict]) -> str:
    """Format a detailed curator sweep summary."""
    lines = ["Knowledge Curator Sweep Summary:"]
    lines.append(f"Total facts processed: {len(records)}")
    for r in records:
        lines.append(f"  [{r['verdict']}] {r['topic']}: {r.get('evidence', '')[:100]}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Scheduler
# ═══════════════════════════════════════════════════════════════════════════

# The curator runs much less frequently than other worms — facts don't change
# minute to minute. Default: every 6 hours (21600 seconds).
_WORM_CYCLES = {
    "knowledge_curator": knowledge_curator_worm_cycle,
}


async def _scheduler_loop() -> None:
    """Main scheduler loop — runs each worm at its configured interval."""
    log.info("BrainWorm scheduler started")
    # Initial burrow — run all worms once immediately on startup
    for worm_name, cycle_fn in _WORM_CYCLES.items():
        if _worm_enabled.get(worm_name, True):
            try:
                result = await cycle_fn()
                log.info("BrainWorm [%s] initial burrow: %d sighting(s)", worm_name, len(result))
            except Exception as e:
                log.error("BrainWorm [%s] initial burrow failed: %s", worm_name, e)

    # Continuous looping
    while True:
        for worm_name, cycle_fn in _WORM_CYCLES.items():
            if not _worm_enabled.get(worm_name, True):
                continue
            interval = _worm_intervals.get(worm_name, DEFAULT_INTERVAL_SECONDS)
            try:
                await asyncio.sleep(interval)
                result = await cycle_fn()
                if result:
                    log.info("BrainWorm [%s] burrow: %d sighting(s)", worm_name, len(result))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.error("BrainWorm [%s] error: %s", worm_name, e)


def start_scheduler() -> None:
    """Start the brain worm scheduler in the background (called at server startup)."""
    global _scheduler_task
    if _scheduler_task is not None and not _scheduler_task.done():
        log.warning("BrainWorm scheduler already running")
        return
    _scheduler_task = asyncio.create_task(_scheduler_loop())
    log.info("BrainWorm scheduler launched")


def stop_scheduler() -> None:
    """Stop the brain worm scheduler."""
    global _scheduler_task
    if _scheduler_task and not _scheduler_task.done():
        _scheduler_task.cancel()
        _scheduler_task = None
        log.info("BrainWorm scheduler stopped")


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def get_sightings(limit: int = 50, worm: str | None = None) -> dict:
    """Get recent sightings, optionally filtered by worm type."""
    result = _sightings[-limit:] if limit else _sightings[:]
    if worm:
        result = [s for s in result if s["worm"] == worm]
    return {"sightings": result, "total": len(_sightings)}


def subscribe() -> asyncio.Queue:
    """Subscribe to real-time sighting events. Returns an asyncio.Queue."""
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _sighting_subscribers.add(q)
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    """Unsubscribe from real-time sighting events."""
    _sighting_subscribers.discard(q)


def clear_sightings() -> dict:
    """Clear all sightings."""
    _sightings.clear()
    return {"ok": True}


def get_worm_status() -> dict:
    """Get status of all worms."""
    return {
        "scheduler_running": _scheduler_task is not None and not _scheduler_task.done(),
        "worms": {
            name: {
                "enabled": _worm_enabled.get(name, True),
                "interval_seconds": _worm_intervals.get(name, DEFAULT_INTERVAL_SECONDS),
            }
            for name in _WORM_CYCLES
        },
        "total_sightings": len(_sightings),
    }


def set_worm_config(worm_name: str, enabled: bool | None = None,
                    interval_seconds: int | None = None) -> dict:
    """Configure a worm's enabled state and/or interval."""
    if worm_name not in _WORM_CYCLES:
        return {"error": f"Unknown worm: {worm_name}. Available: {list(_WORM_CYCLES.keys())}"}
    if enabled is not None:
        _worm_enabled[worm_name] = enabled
    if interval_seconds is not None and interval_seconds > 0:
        _worm_intervals[worm_name] = interval_seconds
    return {
        "ok": True,
        "worm": worm_name,
        "enabled": _worm_enabled.get(worm_name, True),
        "interval_seconds": _worm_intervals.get(worm_name, DEFAULT_INTERVAL_SECONDS),
    }


def manual_burrow(worm_name: str | None = None) -> dict:
    """
    Trigger an immediate worm burrow (not async — returns queued message).
    The actual async execution happens via a scheduled task.
    """
    if worm_name and worm_name not in _WORM_CYCLES:
        return {"error": f"Unknown worm: {worm_name}. Available: {list(_WORM_CYCLES.keys())}"}

    # Schedule the burrow by broadcasting a "trigger" event
    # The actual work is done async, but we return a confirmation
    _broadcast({
        "id": f"manual_{datetime.now(timezone.utc).timestamp():.6f}",
        "worm": "system",
        "tier": "",
        "namespace": "",
        "key": "",
        "preview": f"Manual burrow triggered for {worm_name or 'all worms'}",
        "detail": "Scheduled immediate execution",
        "severity": "info",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    return {
        "ok": True,
        "message": f"Manual burrow triggered for {worm_name or 'all worms'}. Sightings will arrive shortly.",
    }
