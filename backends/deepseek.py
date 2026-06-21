import json
import logging
import os
import openai

log = logging.getLogger("localllm.backend.deepseek")


class DeepSeekBackend:
    MODEL = "deepseek-v4-flash"

    def __init__(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            log.error("DeepSeekBackend init failed: DEEPSEEK_API_KEY not set")
            raise RuntimeError(
                "DEEPSEEK_API_KEY environment variable is not set. "
                "Set it to your DeepSeek API key before using the deepseek backend."
            )
        masked = api_key[:8] + "..." + api_key[-4:]
        log.info("DeepSeekBackend initialized key=%s", masked)
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

    async def stream(self, messages: list[dict], tools: list[dict], config: dict | None = None):
        # Defense in depth: strip any orphaned tool messages (a `tool` message not
        # preceded by an assistant `tool_calls`). Context pruning upstream can drop a
        # leading assistant+tool_calls message and strand its tool response, which
        # DeepSeek rejects with HTTP 400. Guarantee a valid request at the API boundary.
        from safety import sanitize_history
        messages = sanitize_history(messages)

        config = config or {}
        model = config.get("model") or self.MODEL
        thinking = bool(config.get("thinking"))
        effort = config.get("reasoning_effort")

        full_content = ""
        full_reasoning = ""
        tool_calls_map: dict[int, dict] = {}

        create_kwargs = dict(
            model=model,
            messages=messages,
            tools=tools if tools else openai.NOT_GIVEN,
            stream=True,
            # V4 supports a far larger window; 16384 gives headroom for big
            # write_file payloads + reasoning without runaway Balanced-posture cost.
            max_tokens=16384,
            extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        )
        if thinking and effort:
            create_kwargs["reasoning_effort"] = effort

        log.debug("stream calling DeepSeek model=%s thinking=%s msgs=%d tools=%d",
                  model, thinking, len(messages), len(tools) if tools else 0)
        try:
            raw_stream = await self._client.chat.completions.create(**create_kwargs)
        except Exception as e:
            log.error("stream API call failed: %s", e, exc_info=True)
            raise

        async for chunk in raw_stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            rc = getattr(delta, "reasoning_content", None)
            if rc:
                full_reasoning += rc

            if delta.content:
                full_content += delta.content
                yield {"type": "token", "text": delta.content}

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"id": "", "name": "", "args": ""}
                    if tc_delta.id:
                        tool_calls_map[idx]["id"] = tc_delta.id
                    if tc_delta.function.name:
                        tool_calls_map[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_map[idx]["args"] += tc_delta.function.arguments

        normalized = []
        for tc in tool_calls_map.values():
            raw = tc["args"]
            try:
                args = json.loads(raw) if raw else {}
            except json.JSONDecodeError as e:
                log.warning(
                    "tool_call %r: could not parse arguments JSON (%s) — "
                    "%d chars received, likely truncated by output token limit. "
                    "head=%r tail=%r",
                    tc["name"], e, len(raw), raw[:120], raw[-120:],
                )
                args = {}
            normalized.append({"name": tc["name"], "args": args, "id": tc["id"]})

        yield {"type": "response", "content": full_content,
               "reasoning_content": full_reasoning or None,
               "tool_calls": normalized}
