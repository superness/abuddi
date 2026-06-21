from typing import AsyncIterator, Protocol


class Backend(Protocol):
    MODEL: str

    def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        config: dict | None = None,
    ) -> AsyncIterator[dict]:
        """
        Async generator yielding per-turn events:
          {"type": "token",    "text": str}
          {"type": "response", "content": str,
                               "reasoning_content": str | None,
                               "tool_calls": list[dict]}

        config (optional): {"model": str, "thinking": bool,
                            "reasoning_effort": "high"|"max"|None}.
        Backends that don't support it ignore the argument.

        tool_calls items: {"name": str, "args": dict, "id": str}
        """
        ...
