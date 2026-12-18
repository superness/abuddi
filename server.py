import asyncio
import json
import logging
import sys
import traceback as _tb
from dotenv import load_dotenv
from collections import Counter
import re
import httpx
import os

import paths

# .env lookup is cwd-independent: DATA_DIR first (user config for installed
# builds), then the source folder (dev). Existing env vars always win.
load_dotenv(paths.data_path(".env"))
if paths.SOURCE_DIR != paths.DATA_DIR and not paths.FROZEN:
    load_dotenv(os.path.join(paths.SOURCE_DIR, ".env"))

logging.basicConfig(
    # INFO, not DEBUG: DEBUG logged one line PER STREAMED TOKEN straight to
    # localllm-abuddi.log and ballooned it to ~8GB. Override via LOG_LEVEL env.
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(paths.data_path("localllm-abuddi.log"), encoding="utf-8"),
    ],
)
log = logging.getLogger("localllm")

from fastapi import Depends, FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, field_validator
import engine
import memory as _memory
import grimoire as _grimoire
import brain_worms as _brainworms
import curator as _curator
import terminal_api as _terminal
from backends import BACKENDS, ALLOWED_MODELS
import obslog

# ─── Agent Orchestrator ──────────────────────────────────────────────────────
from agent_orchestrator import (
    get_agents,
    get_agent,
    reload_agents,
    create_agent,
    update_agent,
    delete_agent,
    BUILTIN_AGENT_IDS,
    get_orchestrator,
    set_orchestrator_engine,
    ABUDDI_SYSTEM_PROMPT,
    parse_delegation_markers,
    parse_complexity_response,
)

# Wire the orchestrator to use this engine module
set_orchestrator_engine(engine)

app = FastAPI(title="LocalLLM Service (Abuddi)")

# ─── Auth ────────────────────────────────────────────────────────────────────
# DeepConsole generates a random per-backend-lifetime token and passes it in
# ABUDDI_AUTH_TOKEN. When set, every route except GET /health requires
# `Authorization: Bearer <token>`. The value is removed from os.environ so
# commands the agent runs (run_command etc.) don't inherit it.
# No CORS: DeepConsole talks to this server from its main process, never from
# a browser page, and any request carrying a foreign Origin header (i.e. a web
# page in some browser) is refused outright. Same-origin requests from this
# server's own dev pages (/, /monitor) are allowed through the Origin check but
# still need the token when auth is on.
_AUTH_TOKEN = os.environ.pop("ABUDDI_AUTH_TOKEN", "") or None
_AUTH_OPEN_PATHS = {"/health"}
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
if _AUTH_TOKEN is None:
    log.warning("ABUDDI_AUTH_TOKEN is not set: the API is UNAUTHENTICATED (dev mode). "
                "Any local process can drive it. DeepConsole always sets a token.")


def _origin_allowed(origin: str, request: Request) -> bool:
    """Only this server's own origin (loopback host, same listening port)."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(origin)
        port = u.port
    except ValueError:
        return False
    server = request.scope.get("server") or (None, None)
    return u.scheme == "http" and u.hostname in _LOOPBACK_HOSTS and port is not None and port == server[1]


def _bearer_ok(request: Request) -> bool:
    import hmac
    scheme, _, tok = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not tok:
        return False
    return hmac.compare_digest(tok.strip().encode("utf-8"), _AUTH_TOKEN.encode("utf-8"))


@app.middleware("http")
async def _auth_guard(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin is not None and not _origin_allowed(origin, request):
        return JSONResponse(status_code=403, content={"detail": "cross-origin requests are not allowed"})
    if _AUTH_TOKEN and request.url.path not in _AUTH_OPEN_PATHS and not _bearer_ok(request):
        return JSONResponse(status_code=401, content={"detail": "unauthorized"},
                            headers={"WWW-Authenticate": "Bearer"})
    return await call_next(request)


_SESS_RE = re.compile(r"/sessions/([0-9a-fA-F]+)")


@app.middleware("http")
async def _access_log(request: Request, call_next):
    """Log every inbound call: who (owner + client host:port + UA), which session, what path.
    This is the line that answers 'what is calling in with the old session id?'."""
    path = request.url.path
    m = _SESS_RE.search(path)
    sess = m.group(1) if m else None
    client = f"{request.client.host}:{request.client.port}" if request.client else None
    owner = request.headers.get("x-rapidapi-user", "local")
    ua = request.headers.get("user-agent", "")
    obslog.event("server", "request", method=request.method, path=path,
                 session=sess, client=client, owner=owner, ua=ua)
    try:
        resp = await call_next(request)
    except Exception as e:
        obslog.event("server", "request_error", method=request.method, path=path,
                     session=sess, client=client, owner=owner, error=str(e))
        raise
    obslog.event("server", "response", method=request.method, path=path,
                 session=sess, client=client, owner=owner, status=resp.status_code)
    return resp


def get_owner(request: Request) -> str:
    return request.headers.get("x-rapidapi-user", "local")


class CreateSessionRequest(BaseModel):
    system_prompt: str | None = None
    backend: str = "deepseek"
    working_dir: str | None = None
    model: str | None = None
    # Per-session override of $ABUDDI_COMMAND_APPROVAL: "always" (every
    # run_command needs the user's approval), "destructive" (only risky ones),
    # "never" (headless automation: nothing asked, risky commands refused).
    command_approval: str | None = None

    @field_validator("command_approval")
    @classmethod
    def validate_command_approval(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip().lower()
        if v not in ("always", "destructive", "never"):
            raise ValueError("command_approval must be one of: always, destructive, never")
        return v

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        if v not in BACKENDS:
            raise ValueError(
                f"Unknown backend: {v!r}. Available: {sorted(BACKENDS)}"
            )
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str | None) -> str | None:
        if v is not None and v not in ALLOWED_MODELS:
            raise ValueError(
                f"Unknown model: {v!r}. Available: {sorted(ALLOWED_MODELS)}"
            )
        return v


class ChatRequest(BaseModel):
    message: str
    browser_port: int | None = None
    browser_token: str | None = None  # bearer token for that instance's Browser API


class RespondRequest(BaseModel):
    answer: str


class MemorySetRequest(BaseModel):
    message: str  # The value to store


class GrimoireCreate(BaseModel):
    grimoire_id: str
    title: str
    chapters: list


class GrimoireUpdate(BaseModel):
    title: str | None = None
    chapters: list | None = None


def _sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"


# ─── Session Endpoints ───────────────────────────────────────────────────────


@app.post("/sessions")
def create_session(body: CreateSessionRequest = CreateSessionRequest(), owner: str = Depends(get_owner)):
    sess = engine.create_session(
        system_prompt=body.system_prompt,
        backend=body.backend,
        owner=owner,
        working_dir=body.working_dir,
        model=body.model,
        command_approval=body.command_approval,
    )
    obslog.event("server", "session_create", session=sess.get("id"), owner=owner,
                 backend=body.backend, working_dir=body.working_dir)
    return sess


@app.get("/sessions")
def list_sessions(owner: str = Depends(get_owner)):
    return engine.list_sessions(owner=owner)


@app.get("/sessions/summaries/stream")
async def stream_summaries(owner: str = Depends(get_owner)):
    async def gen():
        try:
            async for item in engine.stream_session_summaries(owner=owner):
                yield _sse({"event": "summary", "data": item})
        except Exception as e:
            log.error("summaries stream error: %s", e, exc_info=True)
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/sessions/{session_id}")
def get_session(session_id: str, owner: str = Depends(get_owner)):
    try:
        return engine.get_session(session_id, owner=owner)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str, owner: str = Depends(get_owner)):
    engine.cancel_session(session_id)  # HARD-stop any running loop before removing it
    try:
        engine.delete_session(session_id, owner=owner)
        obslog.event("server", "session_delete", session=session_id, owner=owner)
        return {"deleted": session_id}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.post("/sessions/{session_id}/stop")
def stop_session(session_id: str, owner: str = Depends(get_owner)):
    """Hard-stop a session's running agent loop WITHOUT deleting it (the Stop button)."""
    engine.cancel_session(session_id)
    obslog.event("server", "session_stop", session=session_id, owner=owner)
    return {"stopped": session_id}


@app.get("/sessions/{session_id}/history")
def get_history(session_id: str, owner: str = Depends(get_owner)):
    try:
        session = engine.get_session(session_id, owner=owner)
        return {"history": session["history"]}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.post("/sessions/{session_id}/respond")
async def respond(session_id: str, body: RespondRequest):
    queue = engine.get_ask_queue(session_id)
    if queue is None:
        raise HTTPException(status_code=409, detail="No pending ask for this session")
    await queue.put(body.answer)
    return {"ok": True}


@app.post("/sessions/{session_id}/chat")
async def chat(session_id: str, body: ChatRequest, owner: str = Depends(get_owner)):
    log.info("chat_request session=%s owner=%s msg_len=%d", session_id, owner, len(body.message))
    try:
        engine.get_session(session_id, owner=owner)
    except FileNotFoundError:
        log.warning("chat_request session_not_found session=%s owner=%s", session_id, owner)
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    if body.browser_port and body.browser_token:
        import tools as _tools
        _tools.register_browser_token(body.browser_port, body.browser_token)

    async def sse_stream():
        log.debug("sse_stream started session=%s", session_id)
        event_count = 0
        try:
            async for event in engine.chat_session(
                session_id, body.message, owner=owner, browser_port=body.browser_port):
                event_count += 1
                log.debug("sse_stream yielding event=%s session=%s", event.get("event"), session_id)
                yield _sse(event)
        except Exception as e:
            log.error("sse_stream exception session=%s: %s", session_id, e, exc_info=True)
            yield _sse({"event": "error", "data": {"message": str(e)}})
        finally:
            log.info("sse_stream finished session=%s events_yielded=%d", session_id, event_count)

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Agent Registry Endpoints ────────────────────────────────────────────────


@app.get("/agents")
def list_agents():
    """List all registered agent hats."""
    agents = get_agents()
    return [
        {
            "id": agent_id,
            "name": agent.get("name", agent_id),
            "role": agent.get("role", ""),
            "decisions": agent.get("decisions", []),
            "expertise": agent.get("expertise", [])[:3],  # Top 3
            "builtin": agent_id in BUILTIN_AGENT_IDS,
        }
        for agent_id, agent in agents.items()
    ]


@app.get("/agents/{agent_id}")
def get_agent_detail(agent_id: str):
    """Get full agent definition."""
    agent = get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id!r} not found")
    return {**agent, "builtin": agent_id in BUILTIN_AGENT_IDS}


@app.post("/agents/reload")
def reload_agents_endpoint():
    """Reload agent definitions from disk."""
    count = len(reload_agents())
    return {"reloaded": count, "agents": list(get_agents().keys())}


@app.post("/agents", status_code=201)
def create_agent_route(body: dict):
    """Create a new agent hat from a spec (name, description, systemPrompt + optional)."""
    try:
        return create_agent(body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.put("/agents/{agent_id}")
def update_agent_route(agent_id: str, body: dict):
    """Edit an existing user agent (built-ins are read-only)."""
    try:
        return update_agent(agent_id, body)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id!r} not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/agents/{agent_id}")
def delete_agent_route(agent_id: str):
    """Delete a user agent (built-ins are read-only)."""
    try:
        delete_agent(agent_id)
        return {"deleted": agent_id}
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id!r} not found")


# ─── ABUDDI Endpoints ────────────────────────────────────────────────────────


@app.get("/abuddi/prompt")
def get_abuddi_prompt():
    """Return the ABUDDI complexity scoring system prompt."""
    return {"system_prompt": ABUDDI_SYSTEM_PROMPT}


@app.post("/abuddi/score")
async def score_complexity(body: ChatRequest):
    """
    Score a task using ABUDDI complexity framework.
    This is a lightweight endpoint that uses the abuddi-deepseek backend
    to evaluate just the complexity (no delegation).
    """
    session = engine.create_session(
        system_prompt=ABUDDI_SYSTEM_PROMPT,
        backend="deepseek",
        owner="abuddi-scorer",
    )
    session_id = session["id"]

    try:
        full_response = ""
        async for event in engine.chat_session(session_id, body.message, owner="abuddi-scorer"):
            if event["event"] == "token":
                full_response += event["data"]["text"]
            elif event["event"] == "done":
                pass

        parsed = parse_complexity_response(full_response)
        return {
            "raw_response": full_response,
            "parsed": parsed or {"error": "Could not parse complexity score"},
        }
    finally:
        try:
            engine.delete_session(session_id, owner="abuddi-scorer")
        except Exception:
            pass


# ─── Maestro Dispatch Endpoint ────────────────────────────────────────────────


class DispatchRequest(BaseModel):
    message: str
    hat: str = "product-maestro"
    working_directory: str | None = None
    max_parallel: int = 3


@app.post("/maestro/dispatch")
async def dispatch_maestro(body: DispatchRequest):
    """
    Dispatch a task to the Maestro system.
    Creates a new session with the specified hat and processes the request.
    """
    agent = get_agent(body.hat)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent hat {body.hat!r} not found")

    system_prompt = engine.build_system_prompt(working_dir=body.working_directory)
    agent_prompt = agent.get("systemPrompt", "")
    full_prompt = f"{agent_prompt}\n\n{system_prompt}"

    session = engine.create_session(
        system_prompt=full_prompt,
        backend="abuddi-deepseek",
        owner="maestro",
        working_dir=body.working_directory,
    )
    session_id = session["id"]

    async def sse_stream():
        try:
            async for event in engine.chat_session(session_id, body.message, owner="maestro"):
                yield _sse(event)
        except Exception as e:
            yield _sse({"event": "error", "data": {"message": str(e)}})

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/maestro/dispatch/{session_id}/status")
def get_dispatch_status(session_id: str):
    """Get the status of a maestro dispatch, including sub-agent results."""
    try:
        session = engine.get_session(session_id, owner="maestro")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    return {
        "session_id": session_id,
        "model": session.get("model"),
        "backend": session.get("backend"),
        "message_count": len(session.get("history", [])),
    }


# ─── 3-Tier Working Memory Endpoints ────────────────────────────────────────
# These support the Electron IPC bridge (main.js) and direct AI tool access.
# Tiers: session (per-conversation), agent (per-hat), meta (global/shared)


@app.get("/memory/stats")
def memory_stats():
    """Get memory stats across all tiers — namespace count and key count per tier."""
    return _memory.get_stats()


@app.get("/memory/namespaces")
def memory_list_namespaces(tier: str | None = Query(None)):
    """List all namespaces across tiers, optionally filtered to one tier."""
    return _memory.list_namespaces(tier)


@app.get("/memory/{tier}/{namespace}")
def memory_get(tier: str, namespace: str, key: str = Query(None)):
    """Get memory from a tier+namespace. If key is provided, get just that key."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.get(tier, namespace, key)


@app.post("/memory/{tier}/{namespace}/{key}")
def memory_set(tier: str, namespace: str, key: str, body: MemorySetRequest):
    """Set a key in memory for the given tier+namespace."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.set_value(tier, namespace, key, body.message)


@app.post("/memory/{tier}/{namespace}/{key}/append")
def memory_append(tier: str, namespace: str, key: str, body: MemorySetRequest):
    """Append a value to a list key in memory for the given tier+namespace."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.append_value(tier, namespace, key, body.message)


@app.delete("/memory/{tier}/{namespace}/{key}")
def memory_delete_key(tier: str, namespace: str, key: str):
    """Delete a specific key from memory in the given tier+namespace."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.delete_key(tier, namespace, key)


@app.delete("/memory/{tier}/{namespace}")
def memory_clear_namespace(tier: str, namespace: str):
    """Clear an entire namespace in the given tier."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.clear_namespace(tier, namespace)


@app.get("/memory/{tier}/{namespace}/search")
def memory_search(tier: str, namespace: str, query: str = Query(..., description="Search term")):
    """Search memory keys and values for a term in the given tier+namespace."""
    if tier not in ("session", "agent", "meta"):
        raise HTTPException(status_code=400, detail=f"Invalid tier: {tier!r}. Choose: session, agent, meta")
    return _memory.search(tier, namespace, query)


# ─── Grimoire Endpoints ──────────────────────────────────────────────────────
# Persistent, structured knowledge documents (grimoires) with endow/unequip.


@app.post("/grimoires")
def grimoire_create(body: GrimoireCreate):
    """Create a new grimoire document."""
    result = _grimoire.create_grimoire(body.grimoire_id, body.title, body.chapters)
    if result.startswith("Error:"):
        raise HTTPException(status_code=400, detail=result)
    return {"message": result}


@app.get("/grimoires")
def grimoire_list():
    """List all grimoires."""
    result = _grimoire.list_grimoires()
    return {"grimoires": result}


@app.get("/grimoires/{grimoire_id}")
def grimoire_read(grimoire_id: str):
    """Read a specific grimoire by ID. Returns full JSON data."""
    result = _grimoire.get_grimoire(grimoire_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Grimoire {grimoire_id!r} not found")
    return {"grimoire": result}


@app.put("/grimoires/{grimoire_id}")
def grimoire_update(grimoire_id: str, body: GrimoireUpdate):
    """Update a grimoire — partial update (title and/or chapters)."""
    result = _grimoire.write_grimoire(grimoire_id, title=body.title, chapters=body.chapters)
    if result.startswith("Error:"):
        raise HTTPException(status_code=400, detail=result)
    return {"message": result}


@app.delete("/grimoires/{grimoire_id}")
def grimoire_delete(grimoire_id: str):
    """Delete a grimoire by ID."""
    result = _grimoire.delete_grimoire(grimoire_id)
    if result.startswith("Error:"):
        raise HTTPException(status_code=404, detail=result)
    return {"message": result}


@app.get("/grimoires/search")
def grimoire_search(q: str = Query(..., description="Search query")):
    """Search grimoires by title and chapter content."""
    result = _grimoire.search_grimoires(q)
    return {"results": result}


@app.post("/grimoires/{grimoire_id}/endow")
def grimoire_endow(grimoire_id: str):
    """Endow (equip) a grimoire so its content is injected into the AI's system prompt."""
    result = _grimoire.endow_grimoire(grimoire_id)
    if result.startswith("Error:"):
        raise HTTPException(status_code=400, detail=result)
    return {"message": result}


@app.post("/grimoires/{grimoire_id}/unequip")
def grimoire_unequip(grimoire_id: str):
    """Unequip a grimoire, removing it from the endowed list."""
    result = _grimoire.unequip_grimoire(grimoire_id)
    if result.startswith("Error:"):
        raise HTTPException(status_code=400, detail=result)
    return {"message": result}


@app.get("/grimoires/endowed")
def grimoire_list_endowed():
    """List all currently endowed grimoires."""
    result = _grimoire.list_endowed()
    return {"endowed": result}


# ─── Git Workflow Endpoints ────────────────────────────────────────────────────
# All code changes go through: branch → commit → ClaudePlus review → merge.
import git_workflow as _gitwf


class WorkflowStartRequest(BaseModel):
    task: str = "code change"
    files: list[str] = []


class WorkflowSubmitRequest(BaseModel):
    files: list[str] = []
    message: str = "Code changes"


@app.post("/workflow/start")
def workflow_start(body: WorkflowStartRequest):
    """Start a new git workflow: capture state and create feature branch."""
    return _gitwf.start_workflow(body.task)


@app.post("/workflow/submit")
def workflow_submit(body: WorkflowSubmitRequest):
    """
    Submit changes for ClaudePlus review.
    1. Stage and commit the files
    2. Get the diff
    3. Send to ClaudePlus for review
    4. Return review result
    """
    # Stage and commit
    commit_result = _gitwf.stage_and_commit(body.files, body.message)
    if "error" in commit_result:
        return commit_result

    # Request review from ClaudePlus
    review_result = _gitwf.request_review(body.message)
    return review_result


@app.get("/workflow/status")
def workflow_status():
    """Get the current git workflow status."""
    return _gitwf.get_workflow_status()


@app.post("/workflow/merge")
def workflow_merge():
    """Merge the feature branch back to base (if review approved)."""
    return _gitwf.merge_branch()


@app.post("/workflow/abort")
def workflow_abort():
    """Abandon the feature branch and return to base."""
    return _gitwf.abort_workflow()


# ─── Knowledge Curator Endpoints ──────────────────────────────────────────────
# The Curator is a meta-cognitive agent that autonomously revalidates stale
# claims in knowledge.json. It spawns subagents that inspect the codebase.


class CuratorTriggerResponse(BaseModel):
    ok: bool
    message: str
    records: list[dict] | None = None


@app.get("/curator/status")
def curator_status_endpoint():
    """
    Get the current curator status: total facts tracked, how many need
    revalidation, status breakdowns, and configuration.
    """
    status = _curator.get_curator_status()
    return {"ok": True, **status}


@app.post("/curator/trigger")
async def curator_trigger_endpoint():
    """
    Manually trigger a full curator revalidation sweep.
    Spawns curator subagents to verify all facts older than CURATOR_MIN_DAYS.
    Use GET /curator/status to see how many facts need checking first.
    """
    try:
        records = await _curator.revalidate_all_facts(engine)
        if not records:
            return CuratorTriggerResponse(
                ok=True,
                message="No facts needed revalidation.",
                records=[],
            )
        # Summarize
        confirmed = sum(1 for r in records if r['verdict'] == 'VERIFIED')
        retired = sum(1 for r in records if r['verdict'] == 'STALE')
        updated = sum(1 for r in records if r['verdict'] == 'UPDATED')
        uncertain = sum(1 for r in records if r['verdict'] == 'UNCERTAIN')
        message = (
            f"Curator sweep complete: {len(records)} fact(s) processed. "
            f"{confirmed} confirmed, {retired} retired, "
            f"{updated} updated, {uncertain} uncertain."
        )
        return CuratorTriggerResponse(ok=True, message=message, records=records)
    except Exception as e:
        log.error("curator trigger error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/curator/reset/{topic}")
def curator_reset_fact_endpoint(topic: str):
    """
    Reset a specific fact's validation state so it will be re-checked on the
    next curator sweep. Useful for forcing re-validation of a particular fact.
    """
    result = _curator.reset_fact_validation(topic)
    return {"ok": True, **result}


# ─── Brain Worms Endpoints ────────────────────────────────────────────────────
# Async background worms that dig through session memory and history.
# Supports SSE streaming for real-time sightings in the UI.


@app.on_event("startup")
async def start_brainworms():
    """Start the brain worm scheduler on server startup.
    Also wires the engine module into the knowledge curator worm."""
    _brainworms.set_curator_engine(engine)
    _brainworms.start_scheduler()


@app.on_event("shutdown")
async def stop_brainworms():
    """Stop the brain worm scheduler on server shutdown."""
    _brainworms.stop_scheduler()


@app.get("/brainworms/sightings")
def brainworms_get_sightings(limit: int = Query(50, description="Max sightings to return"),
                              worm: str = Query(None, description="Filter by worm type")):
    """Get recent brain worm sightings."""
    return _brainworms.get_sightings(limit=limit, worm=worm)


@app.delete("/brainworms/sightings")
def brainworms_clear_sightings():
    """Clear all brain worm sightings."""
    return _brainworms.clear_sightings()


@app.get("/brainworms/status")
def brainworms_status():
    """Get brain worm scheduler status and worm configurations."""
    return _brainworms.get_worm_status()


@app.post("/brainworms/config")
def brainworms_config(worm: str = Query(..., description="Worm name"),
                       enabled: bool = Query(None, description="Enable/disable"),
                       interval: int = Query(None, description="Interval in seconds")):
    """Configure a worm: enable/disable and/or set interval."""
    return _brainworms.set_worm_config(worm, enabled=enabled, interval_seconds=interval)


@app.post("/brainworms/burrow")
def brainworms_burrow(worm: str = Query(None, description="Specific worm to run, or all")):
    """Trigger an immediate worm burrow."""
    return _brainworms.manual_burrow(worm_name=worm)


@app.get("/brainworms/stream")
async def brainworms_stream():
    """SSE stream for real-time brain worm sightings."""
    q = _brainworms.subscribe()

    async def generate():
        try:
            while True:
                sighting = await q.get()
                yield f"data: {json.dumps(sighting)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            _brainworms.unsubscribe(q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Monitor & UI ────────────────────────────────────────────────────────────


def _deepconsole_page(*parts: str):
    """Dev-only pages that live in a sibling ../deepconsole checkout (resolved
    from the source folder, not cwd). Not shipped in frozen builds -> 404."""
    path = os.path.join(os.path.dirname(paths.SOURCE_DIR), "deepconsole", *parts)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="page not available in this build")
    return FileResponse(path)


@app.get("/monitor")
def monitor_ui():
    return FileResponse(paths.resource_path("monitor.html"))


@app.get("/monitor/stream")
async def monitor_stream():
    q = engine.monitor_subscribe()

    async def generate():
        try:
            while True:
                event = await q.get()
                yield f"data: {json.dumps(event)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            engine.monitor_unsubscribe(q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def ui():
    return FileResponse(paths.resource_path("index.html"))


@app.get("/health")
def health():
    # Unauthenticated: identity + version only (no paths or user data).
    return {
        "status": "ok",
        "service": "localllm-abuddi",
        "version": paths.VERSION,
        "auth": _AUTH_TOKEN is not None,
        "backends": sorted(BACKENDS.keys()),
    }


@app.get("/auth/check")
def auth_check():
    """Authenticated no-op: lets a client confirm its token is accepted."""
    return {"ok": True}


# ─── Knowledge Base Endpoints ────────────────────────────────────────────────


class LearningReq(BaseModel):
    text: str


@app.post("/knowledge/learning")
def post_learning(req: LearningReq):
    import knowledge
    knowledge.record_learning(req.text)
    return {"ok": True}


# ─── AI Resume Roast Vending Machine ─────────────────────────────────────────
# Pay → paste resume → AI roasts it instantly. No human involved.


class ResumeRoastRequest(BaseModel):
    resume: str


@app.post("/resume-roast")
async def resume_roast(body: ResumeRoastRequest):
    """
    AI Resume Roast endpoint. Takes a resume text, returns a brutal honest roast.
    Part of the vending machine: pay $3 → paste resume → get roasted.
    """
    resume = body.resume.strip()
    if not resume:
        raise HTTPException(status_code=400, detail="Resume text is empty")
    if len(resume) < 50:
        raise HTTPException(status_code=400, detail="Resume text is too short")

    # Create a temporary session to use the AI
    system_prompt = """You are a brutally honest AI resume roaster. Your job is to:
1. Read the person's resume
2. Roast it HONESTLY — no sugarcoating, no nicey-nice
3. Point out every generic phrase, filler word, red flag, and missed opportunity
4. Be funny but CRUEL — this is a roast
5. End with specific actionable fixes

Format your response as:
🔥🔥🔥 RESUME ROAST 🔥🔥🔥
[3-5 brutal sentences about the overall impression]

**The Hits:**
- [thing that's bad] → [why it's bad]
- [thing that's bad] → [why it's bad]

**The Misses:**
- [what they should have done instead]

**THE FIX:**
[3-5 specific bullet points for improvement]

Rules:
- Be specific about THEIR resume, not generic
- Point out actual weaknesses in their wording
- No positivity unless genuinely earned
- Keep it under 500 words"""

    session = engine.create_session(
        system_prompt=system_prompt,
        backend="deepseek",
        owner="resume-roast",
    )
    session_id = session["id"]

    try:
        full_response = ""
        async for event in engine.chat_session(
            session_id,
            f"Roast this resume brutally. Be specific, be funny, be mean:\n\n{resume}",
            owner="resume-roast",
        ):
            if event["event"] == "token":
                full_response += event["data"]["text"]
            elif event["event"] == "done":
                pass

        return {"roast": full_response.strip()}
    except Exception as e:
        log.error("resume_roast error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Roast failed: {e}")
    finally:
        try:
            engine.delete_session(session_id, owner="resume-roast")
        except Exception:
            pass


@app.get("/resume-roast")
def resume_roast_page():
    """Serve the AI Resume Roast vending machine page."""
    return _deepconsole_page('ai-resume-roast.html')


@app.get("/citation-finder")
def citation_finder_page():
    """Serve the Citation Finder HTML tool."""
    return _deepconsole_page('citation-finder.html')


# ─── Citation Finder ─────────────────────────────────────────────────────────
# POST /citation-finder — accepts text, parses factual claims, finds citations
# using DeepSeek API with optional real search backend fallback.


class CitationFinderRequest(BaseModel):
    text: str
    search_backend: str | None = None  # "serpapi", "google", "duckduckgo", or null=LLM-only


class CitationSource(BaseModel):
    title: str
    url: str
    snippet: str
    relevance_score: float


class ClaimResult(BaseModel):
    claim_text: str
    sources: list[CitationSource]


class CitationFinderResponse(BaseModel):
    claims: list[ClaimResult]
    warning: str | None = None


DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
CITATION_FINDER_TIMEOUT = 30


async def _cf_deepseek_chat(
    messages: list[dict],
    timeout: int = CITATION_FINDER_TIMEOUT,
    temperature: float = 0.1,
) -> str:
    """Call DeepSeek chat API and return the response content string."""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY not configured")

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
        try:
            resp = await client.post(
                DEEPSEEK_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek-chat",
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": 4096,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            # Strip markdown code fences if present
            if content.startswith("```"):
                lines = content.split("\n")
                # Remove first and last fence lines
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines).strip()
            return content
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=504,
                detail=f"DeepSeek API timed out after {timeout}s",
            )
        except httpx.HTTPStatusError as e:
            log.error("DeepSeek API HTTP error: %s - %s", e.response.status_code, e.response.text[:500])
            raise HTTPException(
                status_code=502,
                detail=f"DeepSeek API returned {e.response.status_code}: {e.response.text[:200]}",
            )
        except Exception as e:
            log.error("DeepSeek API call failed: %s", e, exc_info=True)
            raise HTTPException(status_code=502, detail=f"DeepSeek API call failed: {e}")


_CLAIM_EXTRACTION_PROMPT = """You are a claim extraction AI. Your job is to read a text and extract every discrete factual claim from it.

A factual claim is a statement that can be verified as true or false using evidence, data, or authoritative sources. 
Examples of factual claims: "The Earth orbits the Sun", "GDP grew by 2.3% in Q1", "Company X was founded in 2010".
Examples of NON-claims (do NOT extract): opinions, predictions, rhetorical questions, greetings, subjective statements, or meta-commentary.

Rules:
- Extract each claim as a short, standalone statement (1-3 sentences max)
- Keep the original wording as much as possible
- Do NOT paraphrase or editorialize
- Return ONLY a JSON array of strings, e.g. ["claim one", "claim two"]
- Return [] if there are no factual claims
- Do NOT wrap in markdown fences or any other formatting"""


async def _extract_claims(text: str) -> list[str]:
    """Use DeepSeek to parse the input text into discrete factual claims."""
    messages = [
        {"role": "system", "content": _CLAIM_EXTRACTION_PROMPT},
        {"role": "user", "content": f"Extract factual claims from this text:\n\n{text}"},
    ]
    raw = await _cf_deepseek_chat(messages, temperature=0.0)
    try:
        claims = json.loads(raw)
        if not isinstance(claims, list):
            log.warning("_extract_claims: response is not a list: %s", raw[:200])
            return []
        return [str(c).strip() for c in claims if str(c).strip()]
    except (json.JSONDecodeError, ValueError) as e:
        log.warning("_extract_claims: failed to parse JSON: %s — raw: %s", e, raw[:300])
        # Last-ditch: try to extract JSON array from the response
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            try:
                claims = json.loads(match.group())
                if isinstance(claims, list):
                    return [str(c).strip() for c in claims if str(c).strip()]
            except (json.JSONDecodeError, ValueError):
                pass
        return []


_LLM_CITATION_PROMPT = """You are a citation generator. Given a factual claim, generate 2-3 plausible citations that could support or refute the claim.

Each citation must include:
- title: A real-sounding title from a reputable source
- url: A realistic-looking URL from a reputable domain (.gov, .edu, .org, major news organizations, established industry sites)
- snippet: 1-2 sentences summarizing what the source says about the claim
- relevance_score: A float 0.0 to 1.0 indicating how directly relevant the source is

IMPORTANT RULES:
- Use real organization names and realistic URLs
- Prefix the title with "[AI-Generated]" to indicate these are AI-suggested citations, not verified live results
- Return ONLY a JSON array of objects with keys: title, url, snippet, relevance_score
- Do NOT wrap in markdown fences
- If you don't know anything about this claim, generate 1 general reference source about the topic"""


async def _llm_generate_citations(claim_text: str) -> list[dict]:
    """Generate plausible citations for a claim using DeepSeek (LLM-only fallback)."""
    messages = [
        {"role": "system", "content": _LLM_CITATION_PROMPT},
        {"role": "user", "content": f"Generate citations for this claim:\n\n{claim_text}"},
    ]
    raw = await _cf_deepseek_chat(messages, temperature=0.3)
    try:
        sources = json.loads(raw)
        if not isinstance(sources, list):
            log.warning("_llm_generate_citations: response not a list: %s", raw[:200])
            return []
        # Validate and fix each source
        validated = []
        for s in sources:
            if isinstance(s, dict) and "title" in s and "url" in s:
                validated.append({
                    "title": str(s.get("title", "")),
                    "url": str(s.get("url", "")),
                    "snippet": str(s.get("snippet", "")),
                    "relevance_score": min(max(float(s.get("relevance_score", 0.5)), 0.0), 1.0),
                })
        return validated
    except (json.JSONDecodeError, ValueError) as e:
        log.warning("_llm_generate_citations: parse error %s — raw: %s", e, raw[:300])
        # Try to extract JSON array
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            try:
                sources = json.loads(match.group())
                if isinstance(sources, list):
                    return sources
            except (json.JSONDecodeError, ValueError):
                pass
        return []


_SEARCH_API_KEYS = {
    "serpapi": "SERPAPI_API_KEY",
    "google": "GOOGLE_SEARCH_API_KEY",
    "duckduckgo": None,  # DuckDuckGo doesn't need a key but is rate-limited
}


def _check_search_api_key(backend: str | None) -> bool:
    """Check if the specified search backend has a configured API key."""
    if not backend:
        return False
    env_var = _SEARCH_API_KEYS.get(backend)
    if env_var is None:
        # DuckDuckGo is free but we'd need a dedicated integration
        return False
    return bool(os.getenv(env_var))


async def _real_search(claim_text: str, backend: str) -> list[dict]:
    """
    Perform a real web search for the claim using the specified backend.
    Falls back to LLM-only if the backend is not yet implemented.
    """
    # Placeholder: actual search integrations would go here.
    # Currently all backends fall back to LLM-generated citations.
    log.info("_real_search: backend=%s not yet implemented, using LLM fallback", backend)
    return await _llm_generate_citations(claim_text)


async def _search_for_claim(claim_text: str, search_backend: str | None) -> tuple[list[dict], str | None]:
    """Search for a claim using the available backend or LLM fallback."""
    warning = None

    if search_backend and _check_search_api_key(search_backend):
        sources = await _real_search(claim_text, search_backend)
        return sources, warning

    if search_backend and not _check_search_api_key(search_backend):
        warning = f"No API key configured for search_backend '{search_backend}'. Using LLM-generated citations."

    sources = await _llm_generate_citations(claim_text)
    return sources, warning


@app.post("/citation-finder", response_model=CitationFinderResponse)
async def citation_finder(body: CitationFinderRequest):
    """
    Accept text, parse it into discrete factual claims, and find citations
    (web sources) that support or refute each claim.

    Uses DeepSeek API for claim parsing and citation generation.
    Optionally accepts a 'search_backend' field ("serpapi", "google",
    "duckduckgo", or null for LLM-only). If no search API key is
    available, falls back to LLM-generated plausible citations with a
    warning flag.
    """
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is empty")
    if len(text) < 10:
        raise HTTPException(status_code=400, detail="text is too short (minimum 10 characters)")

    search_backend = body.search_backend
    overall_warning = None

    # Step 1: Parse text into discrete factual claims
    try:
        claim_texts = await asyncio.wait_for(
            _extract_claims(text),
            timeout=CITATION_FINDER_TIMEOUT,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Claim extraction timed out")
    except HTTPException:
        raise
    except Exception as e:
        log.error("citation_finder claim extraction error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Claim extraction failed: {e}")

    if not claim_texts:
        return CitationFinderResponse(claims=[], warning="No factual claims found in the provided text.")

    # Step 2: For each claim, find citations
    result_claims = []
    for i, claim_text in enumerate(claim_texts):
        try:
            sources, warn = await asyncio.wait_for(
                _search_for_claim(claim_text, search_backend),
                timeout=CITATION_FINDER_TIMEOUT,
            )
            if warn and not overall_warning:
                overall_warning = warn
            result_claims.append(ClaimResult(
                claim_text=claim_text,
                sources=[CitationSource(**s) for s in sources],
            ))
        except asyncio.TimeoutError:
            log.warning("citation_finder timed out for claim %d: %s", i, claim_text[:80])
            result_claims.append(ClaimResult(
                claim_text=claim_text,
                sources=[
                    CitationSource(
                        title="[Error]",
                        url="",
                        snippet="Citation lookup timed out for this claim.",
                        relevance_score=0.0,
                    )
                ],
            ))
        except Exception as e:
            log.error("citation_finder error for claim %d: %s", i, e, exc_info=True)
            result_claims.append(ClaimResult(
                claim_text=claim_text,
                sources=[
                    CitationSource(
                        title="[Error]",
                        url="",
                        snippet=f"Failed to find citations: {e}",
                        relevance_score=0.0,
                    )
                ],
            ))

    return CitationFinderResponse(claims=result_claims, warning=overall_warning)


# ─── Terminal Dashboard ──────────────────────────────────────────────────────
# VolSurgeon terminal: 4-panel market dashboard with real Alpaca data.


@app.get("/api/terminal")
def terminal_dashboard():
    """
    Return the terminal dashboard JSON with four sections:
      1) current_vrp — VRP value, z_score, timestamp
      2) expected_move_ribbon — 30-day array of {dte, expected_move, confidence}
      3) gap_fill_probability — probability, gap_size, fill_likelihood
      4) opening_range_breakout — is_breakout, direction, strength, prices
    All values computed from live Alpaca market data.
    """
    try:
        data = _terminal.build_terminal_dashboard()
        return data
    except Exception as e:
        log.error("terminal_dashboard error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Terminal dashboard failed: {e}")


@app.get("/terminal")
def terminal_page():
    """Serve the terminal dashboard HTML page."""
    return _deepconsole_page('renderer', 'terminal.html')


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
