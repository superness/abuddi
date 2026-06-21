import pytest
from agent_orchestrator import (
    decide_thinking,
    THINKING_THRESHOLD,
    MAX_EFFORT_THRESHOLD,
    DELEGATE_THRESHOLD,
)


def test_thresholds_are_ordered():
    assert THINKING_THRESHOLD < DELEGATE_THRESHOLD < MAX_EFFORT_THRESHOLD


@pytest.mark.parametrize("score,expected", [
    (None, (False, None)),
    (0, (False, None)),
    (11, (False, None)),
    (12, (True, "high")),
    (19, (True, "high")),
    (29, (True, "high")),
    (30, (True, "max")),
    (45, (True, "max")),
])
def test_decide_thinking(score, expected):
    assert decide_thinking(score) == expected
