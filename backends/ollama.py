import json
import uuid
import ollama


def _prepare_messages(messages: list[dict]) -> list[dict]:
    """Strip tool_call_id and deserialize function.arguments strings for Ollama."""
    result = []
    for msg in messages:
        if msg.get("role") == "tool" and "tool_call_id" in msg:
            msg = {k: v for k, v in msg.items() if k != "tool_call_id"}
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                args = tc.get("function", {}).get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                fixed_calls.append({**tc, "function": {**tc["function"], "arguments": args}})
            msg = {**msg, "tool_calls": fixed_calls}
        result.append(msg)
    return result


class OllamaBackend:
    MODEL = "qwen2.5:14b"

    async def stream(self, messages: list[dict], tools: list[dict]):
        client = ollama.AsyncClient()
        clean = _prepare_messages(messages)
        full_content = ""
        raw_tool_calls = []

        async for chunk in await client.chat(
            model=self.MODEL,
            messages=clean,
            tools=tools,
            options={"num_ctx": 32768},
            stream=True,
        ):
            if chunk.message.content:
                full_content += chunk.message.content
                yield {"type": "token", "text": chunk.message.content}
            if chunk.message.tool_calls:
                raw_tool_calls.extend(chunk.message.tool_calls)

        yield {
            "type": "response",
            "content": full_content,
            "tool_calls": [
                {
                    "name": tc.function.name,
                    "args": tc.function.arguments,
                    "id": f"call_{str(uuid.uuid4())[:8]}",
                }
                for tc in raw_tool_calls
            ],
        }
