"""
LocalLLM MCP Server

Exposes localllm-abuddi (http://localhost:8000) as MCP tools:
  ask               — one-shot question to DeepSeek (ephemeral session)
  ask_reasoning     — same but abuddi-deepseek backend (structured synthesis)
  score_complexity  — ABUDDI complexity score for a task description
  dispatch          — send a task to Maestro agent orchestrator
  list_agents       — list available agent hats
"""

import asyncio
import os
from typing import Optional

import httpx
from httpx_sse import aconnect_sse
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

LOCALLLM_URL = os.getenv("LOCALLLM_URL", "http://localhost:8000")
# Bearer token the backend was started with (ABUDDI_AUTH_TOKEN; DeepConsole records it
# in <userData>/backend.json). Unset only works against an unauthenticated dev backend.
LOCALLLM_TOKEN = os.getenv("LOCALLLM_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {LOCALLLM_TOKEN}"} if LOCALLLM_TOKEN else {}

app = Server("localllm-abuddi")


# ── Helpers ────────────────────────────────────────────────────────────────────

async def _create_session(client: httpx.AsyncClient, backend: str = "deepseek") -> str:
    r = await client.post("/sessions", json={"backend": backend})
    r.raise_for_status()
    return r.json()["id"]


async def _chat_collect(client: httpx.AsyncClient, session_id: str, message: str) -> str:
    """POST /sessions/{id}/chat and collect the full SSE stream into a string."""
    chunks = []
    async with aconnect_sse(
        client, "POST", f"/sessions/{session_id}/chat", json={"message": message}
    ) as event_source:
        async for event in event_source.aiter_sse():
            if event.data and event.data != "[DONE]":
                chunks.append(event.data)
    return "".join(chunks)


async def _delete_session(client: httpx.AsyncClient, session_id: str) -> None:
    try:
        await client.delete(f"/sessions/{session_id}")
    except Exception:
        pass


async def _ask(message: str, backend: str = "deepseek") -> str:
    async with httpx.AsyncClient(base_url=LOCALLLM_URL, headers=HEADERS, timeout=120) as client:
        session_id = await _create_session(client, backend)
        try:
            return await _chat_collect(client, session_id, message)
        finally:
            await _delete_session(client, session_id)


# ── Tool definitions ───────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="ask",
            description=(
                "Ask DeepSeek a question and get a full response. "
                "Creates an ephemeral session, streams the answer, returns it as text. "
                "Good for one-shot questions, code review, analysis, drafting."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The question or prompt"},
                },
                "required": ["message"],
            },
        ),
        Tool(
            name="ask_reasoning",
            description=(
                "Ask DeepSeek using the ABUDDI reasoning backend. "
                "Slower but produces structured, higher-quality synthesis. "
                "Use for complex analysis, architecture decisions, multi-step reasoning."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The question or prompt"},
                },
                "required": ["message"],
            },
        ),
        Tool(
            name="score_complexity",
            description=(
                "Score a task using the ABUDDI complexity framework. "
                "Returns a T1–T5 complexity tier and reasoning. "
                "Useful for deciding how much effort a task needs before starting."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Description of the task to score"},
                },
                "required": ["task"],
            },
        ),
        Tool(
            name="dispatch",
            description=(
                "Dispatch a complex task to the Maestro agent orchestrator. "
                "Maestro breaks the task into sub-agents and runs them in parallel. "
                "Returns a session_id — check status with dispatch_status if needed. "
                "Use for large multi-part tasks: research, implementation plans, analysis suites."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The task to dispatch"},
                    "hat": {
                        "type": "string",
                        "description": "Agent hat to use (default: product-maestro)",
                        "default": "product-maestro",
                    },
                    "working_directory": {
                        "type": "string",
                        "description": "Working directory context for the agents",
                    },
                },
                "required": ["message"],
            },
        ),
        Tool(
            name="list_agents",
            description="List all available agent hats registered in localllm-abuddi.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


# ── Tool handlers ──────────────────────────────────────────────────────────────

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "ask":
        result = await _ask(arguments["message"], backend="deepseek")
        return [TextContent(type="text", text=result)]

    if name == "ask_reasoning":
        result = await _ask(arguments["message"], backend="abuddi-deepseek")
        return [TextContent(type="text", text=result)]

    if name == "score_complexity":
        async with httpx.AsyncClient(base_url=LOCALLLM_URL, headers=HEADERS, timeout=60) as client:
            r = await client.post("/abuddi/score", json={"message": arguments["task"]})
            r.raise_for_status()
            data = r.json()
        text = data.get("response") or data.get("result") or str(data)
        return [TextContent(type="text", text=text)]

    if name == "dispatch":
        payload = {
            "message": arguments["message"],
            "hat": arguments.get("hat", "product-maestro"),
        }
        if arguments.get("working_directory"):
            payload["working_directory"] = arguments["working_directory"]

        async with httpx.AsyncClient(base_url=LOCALLLM_URL, headers=HEADERS, timeout=120) as client:
            r = await client.post("/maestro/dispatch", json=payload)
            r.raise_for_status()
            data = r.json()

        session_id = data.get("session_id", "unknown")
        summary = data.get("response") or data.get("result") or str(data)
        text = f"Dispatched. session_id: {session_id}\n\n{summary}"
        return [TextContent(type="text", text=text)]

    if name == "list_agents":
        async with httpx.AsyncClient(base_url=LOCALLLM_URL, headers=HEADERS, timeout=10) as client:
            r = await client.get("/agents")
            r.raise_for_status()
            agents = r.json()
        lines = [f"- {a['id']}: {a.get('description', a.get('name', ''))}" for a in agents]
        return [TextContent(type="text", text="\n".join(lines) if lines else "No agents found")]

    raise ValueError(f"Unknown tool: {name}")


# ── Entrypoint ─────────────────────────────────────────────────────────────────

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
