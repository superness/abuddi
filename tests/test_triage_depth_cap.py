"""
Synchronous tests (plain def + asyncio.run) for the depth-cap wiring in
AbuddiDeepSeekBackend._triage.

Approach
--------
- AbuddiDeepSeekBackend.__new__ bypasses __init__ (which needs DEEPSEEK_API_KEY).
- We set backend._client to a fake async client whose
  chat.completions.create() is an async function returning a canned response
  that the real parse_delegation_markers understands.
- sanitize_history (from safety) is patched so it is a no-op passthrough,
  avoiding the indirect tools/knowledge chain during the test run.
- asyncio.run() bridges the sync test to the async _triage coroutine.

Canned response format (matches parse_delegation_markers expectations):
  COMPLEXITY_SCORE: 25
  CODE_WORK: YES
  MAESTRO_DECISION: DELEGATE
  [SUBTASK]
  {"name": "...", "hat": "sub-ic", "priority": 1, ...}
  [/SUBTASK]
  [SUBTASK]
  {"name": "...", "hat": "sub-ic", "priority": 2, ...}
  [/SUBTASK]
"""

import asyncio
import sys
import os
from unittest.mock import patch, MagicMock

# Make sure the parent directory is on the path so imports resolve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backends.abuddi_deepseek import AbuddiDeepSeekBackend

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

CANNED_DELEGATE_RESPONSE = """\
COMPLEXITY_SCORE: 25
CODE_WORK: YES
MAESTRO_DECISION: DELEGATE

[SUBTASK]
{"name": "Part A", "hat": "sub-ic", "priority": 1, "context": "implement part A", "workingDirectory": "C:/github/deepconsole"}
[/SUBTASK]

[SUBTASK]
{"name": "Part B", "hat": "sub-ic", "priority": 2, "context": "implement part B", "workingDirectory": "C:/github/deepconsole"}
[/SUBTASK]
"""

MESSAGES = [{"role": "user", "content": "build a big multi-file feature"}]


def _make_fake_client(response_text: str):
    """Build a fake openai async client whose chat.completions.create
    returns a response object with choices[0].message.content set."""
    choice = MagicMock()
    choice.message.content = response_text

    response = MagicMock()
    response.choices = [choice]

    # create() must be async so `await self._client.chat.completions.create(...)`
    # works correctly inside _triage.
    async def _fake_create(**kwargs):
        return response

    completions = MagicMock()
    completions.create = _fake_create

    chat = MagicMock()
    chat.completions = completions

    client = MagicMock()
    client.chat = chat
    return client


def _run_triage(messages, depth: int) -> dict:
    """Run _triage synchronously via asyncio.run, with sanitize_history patched
    to a passthrough so the safety → tools import chain is not exercised."""
    backend = AbuddiDeepSeekBackend.__new__(AbuddiDeepSeekBackend)
    backend._client = _make_fake_client(CANNED_DELEGATE_RESPONSE)

    # Patch sanitize_history inside the backends.abuddi_deepseek module's local
    # import so we don't need the full tools/knowledge dependency chain.
    with patch("backends.abuddi_deepseek.AbuddiDeepSeekBackend._triage",
               wraps=backend._triage):
        # We can't patch the local `from safety import sanitize_history` directly,
        # so we inject a patched 'safety' module into sys.modules before calling.
        fake_safety = MagicMock()
        fake_safety.sanitize_history = lambda msgs: msgs  # passthrough

        original_safety = sys.modules.get("safety")
        sys.modules["safety"] = fake_safety
        try:
            result = asyncio.run(backend._triage(messages, depth=depth))
        finally:
            if original_safety is None:
                sys.modules.pop("safety", None)
            else:
                sys.modules["safety"] = original_safety

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_triage_depth0_returns_delegate():
    """Test A: depth=0, below cap → DELEGATE (LLM says DELEGATE, cap not triggered)."""
    result = _run_triage(MESSAGES, depth=0)
    assert result["decision"] == "DELEGATE", (
        f"Expected DELEGATE at depth=0 but got {result['decision']!r}; full={result}"
    )
    assert result["score"] == 25
    assert len(result["subtasks"]) == 2


def test_triage_depth3_forces_implement():
    """Test B: depth=3, cap exhausted → decision forced to IMPLEMENT even though
    the LLM returned DELEGATE in the canned response."""
    result = _run_triage(MESSAGES, depth=3)
    assert result["decision"] == "IMPLEMENT", (
        f"Expected IMPLEMENT (forced by depth cap) at depth=3 but got "
        f"{result['decision']!r}; full={result}"
    )


def test_triage_depth2_still_delegates():
    """Test C: depth=2, one below the cap → DELEGATE passes through unchanged."""
    result = _run_triage(MESSAGES, depth=2)
    assert result["decision"] == "DELEGATE", (
        f"Expected DELEGATE at depth=2 (below cap) but got {result['decision']!r}; full={result}"
    )
