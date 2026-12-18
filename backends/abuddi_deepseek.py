"""
abuddi-deepseek: An intelligent backend that layers ABUDDI complexity scoring
and Maestro-style agent delegation on top of the DeepSeek API.

When the agent returns a MAESTRO_DECISION: DELEGATE marker, this backend:
  1. Parses the subtask definitions
  2. Creates child sessions with appropriate agent hats
  3. Executes them (potentially in parallel)
  4. Collects results and feeds them back to the parent
"""

import asyncio
import json
import logging
import os
import re

import httpx
import openai
from agent_orchestrator import (
    get_agent,
    get_agent_system_prompt,
    format_agent_menu,
    resolve_hat,
    ABUDDI_SYSTEM_PROMPT,
    parse_delegation_markers,
    get_orchestrator,
    parse_complexity_response,
    decide_thinking,
    DELEGATE_THRESHOLD,
    depth_exhausted,
)

TRIAGE_PROMPT_TEMPLATE = """You are a task-triage classifier. Score the user's LATEST request
using the ABUDDI complexity framework, then decide IMPLEMENT or DELEGATE. Do NOT do
the work and do NOT call tools.

Score six dimensions (1-10 each): Atomic Scope, Breadth, Uncertainty, Dependencies,
Depth, Impact. Their sum is the complexity score (range 6-60).

Output ONLY these three lines:
COMPLEXITY_SCORE: <integer 6-60>
CODE_WORK: <YES if the request involves writing, editing, refactoring, or debugging code or files; NO for explanations, questions, or general chat>
MAESTRO_DECISION: <IMPLEMENT if score < 20, else DELEGATE>

If and only if DELEGATE, append two or more blocks (one per agent). Choose each
agent's "hat" from this roster, picking the best fit for that slice of work:

{menu}

Use a leaf hat (sub-ic, browser_commander) for work that can be done directly; use
feature-owner or product-maestro only for a slice that itself needs further
decomposition.

[SUBTASK]
{{"name": "short name", "hat": "<id from the roster above>", "priority": 1, "context": "everything the agent needs to work independently", "workingDirectory": "<working_dir>"}}
[/SUBTASK]
"""

TRIAGE_WORKING_DIR_NOTE = """
The session's working directory is: {working_dir}
Every subtask runs inside this directory. Set "workingDirectory" to this exact
path, or to an absolute sub-directory of it that already exists. Never use ".",
a relative path, or a directory outside it. In each "context", say which files
to create or change (paths relative to the working directory are fine).
"""


def build_triage_prompt(working_dir: str | None = None) -> str:
    """Build the triage system prompt with the live hat menu injected, so the
    classifier picks a fit hat per subtask instead of a hardcoded default.
    With `working_dir`, the session's real directory is stated so subtasks
    stop inventing "." (which the orchestrator would resolve anyway)."""
    prompt = TRIAGE_PROMPT_TEMPLATE.format(menu=format_agent_menu())
    if working_dir:
        prompt = prompt.replace('"workingDirectory": "<working_dir>"',
                                f'"workingDirectory": {json.dumps(working_dir)}')
        prompt += TRIAGE_WORKING_DIR_NOTE.format(working_dir=working_dir)
    return prompt

log = logging.getLogger("localllm.backends.abuddi_deepseek")


# ── DeepSeek network timeouts ──────────────────────────────────────────────
# Without these the openai SDK uses its ~600s default, so a slow/stalled DeepSeek
# upstream freezes the whole agent turn (and, for an autonomous arm, holds a
# blackboard claim) for up to ten minutes. Each call now fails fast instead, and
# the failure propagates to engine.py's loop, which turns it into an `error`
# event and ends the turn — so an autonomous worker releases its claim rather
# than wedging.
LLM_CONNECT_TIMEOUT = 15.0    # connect ceiling
LLM_REQUEST_TIMEOUT = 120.0   # overall per-request ceiling (read/write/pool)
TRIAGE_TIMEOUT = 30.0         # the triage/parse passes are short — fail fast
STREAM_STALL_TIMEOUT = 60.0   # max gap between streamed chunks before we treat
                              # the work-pass stream as stalled and abort the turn


async def _close_stream(stream) -> None:
    """Best-effort close of an LLM stream (openai AsyncStream or async generator)."""
    for name in ("aclose", "close"):
        fn = getattr(stream, name, None)
        if fn is None:
            continue
        try:
            await fn()
        except Exception:
            pass
        return


def _resolve_thinking(messages, thinking, effort):
    """Reconcile the per-iteration thinking decision against the messages we are
    about to send, so the request honours DeepSeek's thinking-mode contract.

    DeepSeek requires that, when thinking is enabled, EVERY assistant message
    bearing tool_calls carries its reasoning_content. The engine drives the
    agentic loop by calling stream() once per tool-call iteration, and each call
    re-runs triage — so the thinking decision can flip mid-loop, leaving earlier
    assistant tool_calls turns without reasoning_content. Enabling thinking on a
    later pass then 400s: "The reasoning_content in the thinking mode must be
    passed back to the API."

    Resolution, keyed off the in-flight tool-call chain already in history:
      - no prior tool_calls turn  -> use the fresh decision (free choice).
      - all such turns have reasoning_content -> the loop is coherently in
        thinking mode; keep thinking ON (preserving that context) even if this
        iteration scored low. Reuse the fresh effort, defaulting to "high".
      - any such turn lacks reasoning_content -> only a non-thinking request is
        valid; force thinking OFF.
    """
    tool_asst = [m for m in messages
                 if m.get("role") == "assistant" and m.get("tool_calls")]
    if not tool_asst:
        return thinking, effort
    if all(m.get("reasoning_content") for m in tool_asst):
        return True, (effort or "high")
    return False, None


class AbuddiDeepSeekBackend:
    MODEL = "abuddi-deepseek"

    def __init__(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY environment variable is not set. "
                "Set it to your DeepSeek API key before using the abuddi-deepseek backend."
            )
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            timeout=httpx.Timeout(LLM_REQUEST_TIMEOUT, connect=LLM_CONNECT_TIMEOUT),
        )

    async def stream(self, messages: list[dict], tools: list[dict], config: dict | None = None):
        """Two-phase flow: triage (flash/no-think) -> delegate or work pass.

        The triage pass is the single authority for BOTH the model (code work ->
        pro, else flash) and the thinking decision (computed from the score). The
        caller does not pick a model — there is no manual selection.
        """
        config = config or {}
        depth = config.get("delegation_depth", 0)
        browser_port = config.get("browser_port")
        working_dir = config.get("working_dir")

        # Phase 1: triage
        triage = await self._triage(messages, depth, working_dir=working_dir)
        score = triage["score"]

        # Phase 2a: delegate (score >= DELEGATE_THRESHOLD).
        # A valid delegation MUST decompose into 2+ independent subtasks. A single
        # subtask is a no-op that just re-evaluates the same complexity one level
        # down (the cause of runaway delegation chains), so we require >= 2 and
        # otherwise fall through to implement the work here.
        if (triage["decision"] == "DELEGATE"
                and len(triage["subtasks"]) >= 2
                and score >= DELEGATE_THRESHOLD):
            async for ev in self._run_delegation(
                    messages, triage["subtasks"], depth, browser_port,
                    parent_session_id=config.get("session_id"),
                    parent_working_dir=working_dir,
                    owner=config.get("owner") or "local"):
                yield ev
            return

        # Phase 2b: work pass — model and thinking are BOTH computed from triage.
        # Code work -> pro; everything else -> flash. Thinking from the score.
        work_model = "deepseek-v4-pro" if triage["is_code"] else "deepseek-v4-flash"
        thinking, effort = decide_thinking(score)
        async for ev in self._work_pass(messages, tools, work_model, thinking, effort):
            yield ev

    async def _triage(self, messages: list[dict], depth: int = 0,
                      working_dir: str | None = None) -> dict:
        """Phase 1: a cheap flash, non-thinking, tool-free scoring pass.

        Returns {"score": int, "decision": "IMPLEMENT"|"DELEGATE",
                 "subtasks": list, "is_code": bool}.
        On any failure, falls back to score 0 / IMPLEMENT / non-code so the work
        pass still runs (on cheap flash).
        """
        from safety import sanitize_history
        convo = sanitize_history([m for m in messages if m.get("role") != "system"])
        triage_messages = [{"role": "system", "content": build_triage_prompt(working_dir)}] + convo
        try:
            resp = await self._client.chat.completions.create(
                model="deepseek-v4-flash",
                messages=triage_messages,
                stream=False,
                max_tokens=700,
                extra_body={"thinking": {"type": "disabled"}},
                timeout=TRIAGE_TIMEOUT,
            )
            text = resp.choices[0].message.content or ""
        except Exception as e:
            log.warning("triage failed (%s) — defaulting to score 0 / IMPLEMENT / non-code", e)
            return {"score": 0, "decision": "IMPLEMENT", "subtasks": [], "is_code": False}

        parsed = parse_delegation_markers(text)
        score = parsed.get("complexity_score")
        decision = parsed.get("decision") or "IMPLEMENT"
        code_match = re.search(r"CODE_WORK:\s*(YES|NO)", text, re.IGNORECASE)
        is_code = bool(code_match and code_match.group(1).upper() == "YES")
        if depth_exhausted(depth) and decision == "DELEGATE":
            log.info("delegation depth %d reached cap — forcing IMPLEMENT", depth)
            decision = "IMPLEMENT"
        return {
            "score": score if score is not None else 0,
            "decision": decision,
            "subtasks": parsed.get("subtasks", []),
            "is_code": is_code,
        }

    def _inject_work_prompt(self, messages: list[dict]) -> list[dict]:
        """For the work pass: apply the agent-hat prompt if this session has one,
        but NOT the ABUDDI scoring/delegation machinery (triage already decided)."""
        modified = list(messages)
        agent_id = self._detect_agent_from_history(modified)
        if agent_id and agent_id != "product-maestro":
            agent_prompt = get_agent_system_prompt(agent_id)
            if agent_prompt:
                for i, msg in enumerate(modified):
                    if msg.get("role") == "system":
                        modified[i] = {**msg, "content": agent_prompt + "\n\n" + msg["content"]}
                        break
        return modified

    async def _work_pass(self, messages, tools, model, thinking, effort):
        """Phase 2b: the real implementation pass. Streams tokens, captures
        reasoning_content, and yields the final response chunk."""
        from safety import sanitize_history
        messages = self._inject_work_prompt(messages)
        messages = sanitize_history(messages)

        # Make the outgoing request internally consistent with DeepSeek's
        # thinking-mode contract (see _resolve_thinking). A non-thinking request
        # must also carry NO reasoning_content, so strip it when thinking is off.
        thinking, effort = _resolve_thinking(messages, thinking, effort)
        if not thinking:
            messages = [
                {k: v for k, v in m.items() if k != "reasoning_content"}
                for m in messages
            ]

        full_content = ""
        full_reasoning = ""
        tool_calls_map: dict[int, dict] = {}

        create_kwargs = dict(
            model=model,
            messages=messages,
            tools=tools if tools else openai.NOT_GIVEN,
            stream=True,
            max_tokens=16384,
            extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        )
        if thinking and effort:
            create_kwargs["reasoning_effort"] = effort

        raw_stream = await self._client.chat.completions.create(**create_kwargs)
        # Per-chunk watchdog: the client-level timeout covers connect + total
        # request, but a stream that opens and then goes silent mid-flight would
        # still hang. Bound the gap between chunks so a stalled stream aborts the
        # turn (raises -> engine yields an `error` event) instead of freezing.
        stream_iter = raw_stream.__aiter__()
        while True:
            try:
                chunk = await asyncio.wait_for(
                    stream_iter.__anext__(), timeout=STREAM_STALL_TIMEOUT)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                await _close_stream(raw_stream)
                log.error("work-pass stream stalled: no chunk for %.0fs — aborting turn",
                          STREAM_STALL_TIMEOUT)
                raise TimeoutError(
                    f"DeepSeek stream stalled (no data for {STREAM_STALL_TIMEOUT:.0f}s)")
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
                    "%d chars received, likely truncated. head=%r tail=%r",
                    tc["name"], e, len(raw), raw[:120], raw[-120:],
                )
                args = {}
            normalized.append({"name": tc["name"], "args": args, "id": tc["id"]})

        yield {"type": "response", "content": full_content,
               "reasoning_content": full_reasoning or None,
               "tool_calls": normalized}

    async def _run_delegation(self, messages, subtasks, depth=0, browser_port=None,
                              parent_session_id=None, parent_working_dir=None,
                              owner="local"):
        """Phase 2a: dispatch sub-agents for the triage-selected subtasks and
        stream their progress + a synthesis. Mirrors the prior inline path.

        The parent session id / working_dir / owner come from the engine's
        request config — children are confined to `parent_working_dir`."""
        yield {"type": "token", "text": "\n\n[ABUDDI] Delegating to sub-agents...\n"}
        try:
            import engine
            orchestrator = get_orchestrator(engine)
            queue: asyncio.Queue = asyncio.Queue()

            yield {
                "type": "subagent",
                "data": {
                    "phase": "start",
                    "subtasks": [
                        {"name": st.get("name", "Unnamed Task"),
                         "hat": resolve_hat(st.get("hat", "sub-ic"))}
                        for st in subtasks
                    ],
                },
            }

            dispatch_task = asyncio.create_task(
                orchestrator.dispatch_subtasks(
                    parent_session_id=parent_session_id or self._get_session_id(messages),
                    subtasks=subtasks,
                    parent_owner=owner,
                    progress_queue=queue,
                    depth=depth,
                    browser_port=browser_port,
                    parent_working_dir=parent_working_dir,
                )
            )

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.1)
                    yield {"type": "subagent", "data": event}
                except asyncio.TimeoutError:
                    if dispatch_task.done():
                        while not queue.empty():
                            yield {"type": "subagent", "data": queue.get_nowait()}
                        break

            results = dispatch_task.result()
            synthesis = self._synthesize_results({"subtasks": subtasks}, results)
            yield {"type": "token", "text": synthesis}
            yield {"type": "response", "content": synthesis,
                   "reasoning_content": None, "tool_calls": []}
        except Exception as e:
            error_msg = (
                f"\n\n[ABUDDI ERROR] Delegation failed: {e}\n"
                "Falling back to direct implementation.\n\n"
                f"MAESTRO_DECISION: IMPLEMENT\n\nRESULT: {{\"status\": \"error\", \"message\": \"{e}\"}}"
            )
            yield {"type": "token", "text": error_msg}
            yield {"type": "response", "content": error_msg,
                   "reasoning_content": None, "tool_calls": []}

    def _inject_abuddi_prompt(self, messages: list[dict]) -> list[dict]:
        """
        Inject ABUDDI complexity scoring context into the system prompt.
        If an agent hat is requested, use its specific prompt.
        """
        modified = list(messages)

        # Check if there's already a system prompt with agent context
        has_agent_prompt = False
        for msg in modified:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                if "ABUDDI" in content or "MAESTRO_DECISION" in content:
                    has_agent_prompt = True
                    break

        if not has_agent_prompt:
            # Inject ABUDDI framework into the system prompt
            for i, msg in enumerate(modified):
                if msg.get("role") == "system":
                    # Check if this session has a specific hat agent
                    agent_id = self._detect_agent_from_history(modified)
                    if agent_id and agent_id != "product-maestro":
                        # Use agent-specific prompt
                        agent_prompt = get_agent_system_prompt(agent_id)
                        if agent_prompt:
                            modified[i] = {
                                **msg,
                                "content": agent_prompt + "\n\n" + msg["content"]
                            }
                    else:
                        # Inject ABUDDI into generic prompt
                        modified[i] = {
                            **msg,
                            "content": msg["content"] + "\n\n" + ABUDDI_SYSTEM_PROMPT
                        }
                    break

        return modified

    def _detect_agent_from_history(self, messages: list[dict]) -> str | None:
        """Try to detect which agent hat this session should use."""
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                # Look for agent hat specification in system prompt
                m = re.search(r'agent:\s*(\S+)', content)
                if m:
                    return m.group(1)
        return None

    def _get_session_id(self, messages: list[dict]) -> str:
        """Fallback only (the engine passes the id in the request config):
        extract the session id from the system prompt's 'Session: <id>' line."""
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                m = re.search(r'Session:\s*(\S+)', content)
                if m:
                    return m.group(1)
        return "unknown"

    async def _llm_parse_decision(self, response_text: str) -> dict:
        """Fallback: ask the LLM to extract delegation intent when marker parsing fails."""
        try:
            resp = await self._client.chat.completions.create(
                model="deepseek-v4-flash",
                messages=[
                    {"role": "system", "content": (
                        "You extract structured decisions from AI responses. "
                        "Return ONLY valid JSON, no other text."
                    )},
                    {"role": "user", "content": (
                        f"The following AI response discusses a task complexity evaluation. "
                        f"Extract: did it decide to DELEGATE or IMPLEMENT? "
                        f"If DELEGATE, what are the subtasks (name, hat, context, workingDirectory)?\n\n"
                        f"Response:\n{response_text[:3000]}\n\n"
                        f'Return JSON: {{"decision": "DELEGATE"|"IMPLEMENT", "subtasks": ['
                        f'{{"name":"...","hat":"feature-owner","priority":1,"context":"...","workingDirectory":"<working_dir>"}}]}}'
                    )},
                ],
                stream=False,
                max_tokens=800,
                timeout=TRIAGE_TIMEOUT,
            )
            import json as _json
            content = resp.choices[0].message.content.strip()
            # Strip code fences if present
            content = content.strip("` \n")
            if content.startswith("json"):
                content = content[4:].strip()
            data = _json.loads(content)
            return {
                "decision": data.get("decision", "IMPLEMENT").upper(),
                "subtasks": data.get("subtasks", []),
                "complexity_score": None,
                "complexity_breakdown": None,
                "result": None,
                "raw_response": response_text,
            }
        except Exception:
            return {"decision": None, "subtasks": [], "complexity_score": None,
                    "complexity_breakdown": None, "result": None, "raw_response": response_text}

    def _synthesize_results(
        self, parsed_delegation: dict, sub_results: list[dict]
    ) -> str:
        """Build a synthesis response from sub-agent results."""
        parts = ["\n\n---\n## ABUDDI Delegation Results\n"]

        for i, result in enumerate(sub_results):
            name = result.get("name", f"Subtask {i+1}")
            status = result.get("status", "unknown")
            parts.append(f"\n### {name} [{status}]")

            if result.get("result"):
                r = result["result"]
                if isinstance(r, dict):
                    for k, v in r.items():
                        parts.append(f"- **{k}**: {v}")
                else:
                    # Defang protocol markers so a quoted child answer can
                    # never be re-parsed as this synthesis's own decision /
                    # subtasks / RESULT (that would re-dispatch work).
                    text = (str(r).strip().replace("MAESTRO_DECISION", "MAESTRO-DECISION")
                            .replace("[SUBTASK]", "(SUBTASK)").replace("[/SUBTASK]", "(/SUBTASK)")
                            .replace("RESULT:", "Result:"))
                    if len(text) > 1500:
                        text = text[:1500] + " …[truncated]"
                    parts.append("- Result:\n  " + text.replace("\n", "\n  "))
            elif status == "completed":
                parts.append("- Result: (the sub-agent returned no final text)")

            if result.get("error"):
                label = "Reason" if status == "partial" else "Error"
                parts.append(f"- **{label}**: {result['error']}")
            for call in result.get("blocked_calls") or []:
                parts.append(f"- **Not done**: {call}")

            if result.get("sub_results"):
                done = sum(1 for r in result["sub_results"] if r.get("status") == "completed")
                parts.append(f"- **Sub-delegations**: {done} of {len(result['sub_results'])} completed")

        successful = sum(1 for r in sub_results if r.get("status") == "completed")
        partial = sum(1 for r in sub_results if r.get("status") == "partial")
        failed = len(sub_results) - successful - partial
        not_done = failed + partial
        if not sub_results or (successful == 0 and partial == 0):
            status = "failed"
        elif not_done:
            status = "partial"
        else:
            status = "success"

        if status == "success":
            parts.append("\n\n---\n### Synthesis Complete")
        else:
            detail = ", ".join(x for x in (f"{failed} failed" if failed else "",
                                           f"{partial} only partly done" if partial else "") if x)
            parts.append(f"\n\n---\n### Delegation {'FAILED' if status == 'failed' else 'PARTIALLY FAILED'}"
                         f": {not_done} of {len(sub_results)} subtask(s) did not complete"
                         + (f" ({detail})" if detail else ""))
        parts.append("\n\nMAESTRO_DECISION: SYNTHESIZED")

        synthesis = {
            "status": status,
            "total_subtasks": len(sub_results),
            "successful": successful,
            "failed": failed,
        }
        if partial:
            synthesis["partial"] = partial

        # Check if any sub-agent also delegated
        sub_delegations = sum(
            1 for r in sub_results if r.get("sub_results")
        )
        if sub_delegations:
            synthesis["sub_delegations"] = sub_delegations

        parts.append(f"\n\nRESULT: {json.dumps(synthesis, indent=2)}")

        return "\n".join(parts)
