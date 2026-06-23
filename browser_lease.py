"""Per-window (per browser_port) exclusive lease for the AI-controlled browser.

There is one webview per Electron window; concurrent delegated agents must not
drive it simultaneously. An agent acquires the lease on its first browser tool
call and holds it until its run ends (release is the caller's responsibility,
done in chat_session's finally). asyncio.Lock has no task-ownership, which is
fine here: only the holding run ever calls release(), in its own finally.
"""
import asyncio

# Single event loop assumed (true for the shared :8000 backend); Lock objects bind to
# the loop that first awaits them, so don't mix loops across processes.
_locks: dict[int, asyncio.Lock] = {}


def _lock(port: int) -> asyncio.Lock:
    lk = _locks.get(port)
    if lk is None:
        lk = asyncio.Lock()
        _locks[port] = lk
    return lk


async def acquire(port: int, timeout: float = 120.0) -> bool:
    """Acquire the lease for `port`, waiting at most `timeout` seconds."""
    try:
        # Safe on Python 3.12+: wait_for releases the lock if acquire wins on the
        # same tick the timeout fires (the pre-3.12 double-release race is fixed).
        await asyncio.wait_for(_lock(port).acquire(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False


def release(port: int) -> None:
    """Release the lease for `port` if it is currently held."""
    lk = _locks.get(port)
    if lk is not None and lk.locked():
        lk.release()


def is_held(port: int) -> bool:
    lk = _locks.get(port)
    return bool(lk is not None and lk.locked())
