# abuddi

**Open-source agentic orchestrator on DeepSeek-V4.**
Scores each task's complexity, then either solves it directly or decomposes it and
dispatches parallel sub-agents — using `deepseek-v4-pro` for code work and
`deepseek-v4-flash` for triage/coordination.

> ### 🏆 #15 on SWE-bench Lite — **43.0% (129/300)**, official harness, pass@1
> First **DeepSeek-V4** entry on the board. Beats every Claude-3.5-Sonnet system on
> Lite. Best DeepSeek system by ~6 points. At **~20× lower cost** than the systems it
> beats. Submission: [SWE-bench/experiments#451](https://github.com/SWE-bench/experiments/pull/451)

---

## What it is

abuddi (**ABUDDI** = *Adaptive Budgeted Delegation*) is a FastAPI service that wraps
DeepSeek-V4 in an agentic loop with three ideas:

1. **Complexity triage** (`/abuddi/score`) — every turn is scored. Simple turns are
   answered directly; complex ones are decomposed.
2. **Maestro dispatch** (`/maestro/dispatch`) — complex tasks are split into subtasks
   and handed to parallel sub-agents ("hats"), each with its own session and depth.
3. **Working memory + knowledge** — tiered memory (`/memory/*`) and a persistent
   knowledge base are injected into every system prompt, so the agent accumulates
   context across turns and sessions.

It runs real tools — `run_command`, `read_file`, `edit_file`, `grep`, `write_file` —
in a working directory you point it at. On SWE-bench it locates files, edits source,
and iterates, with **no oracle file localization and no access to the tests**.

## SWE-bench Lite results

| | |
|---|---|
| **Resolved** | **129 / 300 (43.0%)** — official SWE-bench harness, pass@1 |
| **Rank** | ~#15 of 84 systems; **best DeepSeek; first DeepSeek-V4 entry** |
| **Cost** | DeepSeek-V4 (~$0.30/$1.10 per M tok) vs Claude-Sonnet (~$3/$15) — **~20× cheaper** |
| **Honesty** | We publish all 300 patches *and* quantify contamination: of 129 resolved, 34 are byte-identical to the gold human fix, 25 take a *different* approach (genuine reasoning). Most leaderboard entries disclose neither. |

## Quickstart

```bash
git clone https://github.com/superness/abuddi.git
cd abuddi
pip install -r requirements.txt

# DeepSeek API credentials
export DEEPSEEK_API_KEY=sk-...
# export DEEPSEEK_BASE_URL=https://api.deepseek.com   # default

python server.py          # serves on http://localhost:8000
```

Send a task (creates a session in a working dir, then streams the agent's work):

```bash
# 1) create a session bound to a working directory
SID=$(curl -s -X POST localhost:8000/sessions \
  -H 'content-type: application/json' \
  -d '{"backend":"abuddi-deepseek","working_dir":"/path/to/repo"}' | jq -r .id)

# 2) stream the agent solving it (Server-Sent Events)
curl -N -X POST localhost:8000/sessions/$SID/chat \
  -H 'content-type: application/json' \
  -d '{"message":"Fix the failing test in utils/parser.py and explain the bug."}'
```

The stream emits `token`, `tool_call`, `tool_result`, `subagent` (dispatch/progress),
`ask` (human-in-the-loop questions), and a final `done` event.

## API

| Endpoint | Purpose |
|---|---|
| `POST /sessions` | Create a session — `{backend, working_dir, model?}` |
| `POST /sessions/{id}/chat` | Stream a turn (SSE) — `{message}` |
| `POST /sessions/{id}/respond` | Answer a human-in-the-loop `ask` — `{answer}` |
| `POST /abuddi/score` | Score a turn's complexity (triage) |
| `POST /maestro/dispatch` | Decompose + dispatch sub-agents for a task |
| `GET  /agents` | List registered sub-agent profiles ("hats") |
| `GET/POST /memory/*` | Tiered working-memory store |
| `GET  /sessions/{id}/history` | Full event history for a session |

## How it works

```
issue ──▶ /abuddi/score ──┬─ simple ──▶ direct solve (deepseek-v4-flash)
                          └─ complex ─▶ /maestro/dispatch
                                          ├─ subtask → sub-agent (deepseek-v4-pro)
                                          ├─ subtask → sub-agent
                                          └─ ...  (parallel, depth-bounded)
                          memory + knowledge injected into every prompt
```

Backends live in `backends/` (`abuddi_deepseek.py` is the orchestrator). The agent
loop, tools, and event streaming are in `engine.py`; subagent orchestration in
`agent_orchestrator.py`.

## Requirements

Python 3.10+, a DeepSeek API key. Deps: FastAPI, uvicorn, openai, httpx,
python-dotenv (`requirements.txt`).

## License

MIT.
