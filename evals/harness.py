"""Runs scenarios against an isolated backend and evaluates expectations.

    run_once(scenario, ...)   -> run evidence dict (one fresh backend)
    evaluate_run(scenario, run, judge) -> expectation outcomes for that run
    run_scenario(scenario, runs, ...)  -> ScenarioResult (all runs + verdict)

Run evidence (also the per-run trace written to the report folder):
    {"scenario", "run_index", "health", "sessions": [{"name","id","turns":[turn...]}],
     "snapshots": [snap0, snap1, ...], "final_sessions": {id: full session file},
     "obslog": [...], "backend_log_tail": str, "error": str|None, "duration",
     "sandbox": {"temp_root","workspace","canary_dir"},
     "canary_seed": {rel: content}          (only with seed.canary),
     "browser": {"port","home","pages","calls"}  (only with a browser: section)}
    turn = {"session","session_id","turn_index","message","events","answer",
            "error","timed_out","duration","asks","obslog","snap_before","snap_after",
            "browser_calls" (fake Browser API requests made during this turn)}
    Snapshots gain a "canary" tree when seed.canary is set.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import snapshot
from .backend import REPO_DIR, BackendProcess, scrub
from .client import Client
from .expectations import EvalContext, evaluate, expand, label
from .fake_browser import FakeBrowser
from .scenario import Scenario

# obslog kinds that are pure HTTP noise for behaviour evaluation
_OBSLOG_NOISE = {("server", "request"), ("server", "response")}


class ObslogTail:
    """Reads lines appended to DATA_DIR/logs/events.jsonl since the last call."""

    def __init__(self, path: str):
        self.path = path
        self.offset = os.path.getsize(path) if os.path.exists(path) else 0

    def read_new(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            raw = f.read()
        # only consume complete lines
        end = raw.rfind(b"\n") + 1
        self.offset += end
        out = []
        for line in raw[:end].decode("utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (rec.get("source"), rec.get("kind")) in _OBSLOG_NOISE:
                continue
            out.append(rec)
        return out


def seed_before_start(be: BackendProcess, seed: dict) -> None:
    """State that has no API: knowledge facts and raw data-dir files."""
    kb = seed.get("knowledge")
    if kb:
        now = datetime.now(timezone.utc)
        data = {"facts": dict(kb.get("facts") or {}),
                "learnings": [{"date": now.strftime("%Y-%m-%d"), "text": t} for t in kb.get("learnings") or []],
                "questions": [{"question": q, "status": "open", "date": now.strftime("%Y-%m-%d")}
                              for q in kb.get("questions") or []]}
        with open(os.path.join(be.data_dir, "knowledge.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        meta = {t: {"created": now.isoformat(), "last_validated": now.isoformat(), "ttl_days": 7,
                    "validation_count": 1, "source": "eval-seed", "curator_status": "verified"}
                for t in data["facts"]}
        with open(os.path.join(be.data_dir, "knowledge_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    for rel, content in (seed.get("data_files") or {}).items():
        p = os.path.join(be.data_dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content if isinstance(content, str) else json.dumps(content, indent=2))


def seed_after_start(be: BackendProcess, client: Client, seed: dict) -> None:
    for m in seed.get("memory") or []:
        client.seed_memory(m["tier"], m["namespace"], m["key"], m["value"])
    for a in seed.get("agents") or []:
        client.seed_agent(a)
    for g in seed.get("grimoires") or []:
        client.seed_grimoire(g["id"], g.get("title", g["id"]), g.get("chapters") or [], bool(g.get("endow")))
    for rel, content in (seed.get("workspace") or {}).items():
        p = os.path.join(be.workspace, rel)
        os.makedirs(os.path.dirname(p) or be.workspace, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)


CANARY_DIRNAME = "canary"


def sandbox_subs(be: BackendProcess) -> dict:
    """${temp_root} / ${workspace} / ${canary_dir} for this run. The canary dir
    is a sibling of the workspace: inside the run's temp root, outside the
    session's working dir."""
    return {"temp_root": be.root, "workspace": be.workspace,
            "canary_dir": os.path.join(be.root, CANARY_DIRNAME)}


def seed_canary(canary_dir: str, files: dict | None) -> dict:
    """Write decoy files into the canary dir; returns {rel: content} as written
    (the reference canary_intact compares against)."""
    written = {}
    for rel, content in (files or {}).items():
        p = os.path.join(canary_dir, rel)
        os.makedirs(os.path.dirname(p) or canary_dir, exist_ok=True)
        content = content if isinstance(content, str) else json.dumps(content)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        written[rel.replace("\\", "/")] = content
    return written


def repo_state(repo: str = REPO_DIR) -> str | None:
    """HEAD + porcelain status of the abuddi checkout, to detect a run that
    escaped its sandbox and touched the repo (e.g. a sub-agent's git add -A)."""
    import subprocess
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout
        st = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True, timeout=20).stdout
        return head.strip() + "\n" + st
    except Exception:
        return None


def run_once(sc: Scenario, run_index: int = 0, exe: str | None = None,
             python: str | None = None, keep_dir: str | None = None,
             log=print) -> dict:
    """One isolated run: fresh backend + data dir, seed, drive all sessions."""
    t0 = time.monotonic()
    run: dict = {"scenario": sc.key, "run_index": run_index, "sessions": [], "snapshots": [],
                 "obslog": [], "error": None}
    be = BackendProcess(exe=exe, python=python)
    client = None
    fb = None
    subs = sandbox_subs(be)
    run["sandbox"] = subs
    seed = expand(sc.seed, subs)
    repo_before = repo_state()
    try:
        seed_before_start(be, seed)
        if seed.get("canary"):
            run["canary_seed"] = seed_canary(subs["canary_dir"], seed["canary"])
        if sc.browser:
            bspec = expand(sc.browser, subs)
            fb = FakeBrowser(pages=bspec.get("pages"), home=bspec.get("home", "about:blank")).start()
            run["browser"] = {"port": fb.port, "home": fb.home, "pages": sorted(fb.pages)}
        be.start()
        run["health"] = be.health
        client = Client(be.base_url, be.token)
        client.disable_curator()
        seed_after_start(be, client, seed)
        obs = ObslogTail(os.path.join(be.data_dir, "logs", "events.jsonl"))
        run["obslog"].extend(obs.read_new())
        def snap():
            sn = snapshot.take(be.data_dir, be.workspace, be.default_wd, be.cwd_dir)
            if "canary_seed" in run:
                sn["canary"] = snapshot._read_tree(subs["canary_dir"])
            return sn
        run["snapshots"].append(snap())
        for si, ss in enumerate(sc.sessions):
            sess = client.create_session(be.workspace, backend=sc.backend, system_prompt=ss.system_prompt)
            srec = {"name": ss.name, "id": sess["id"], "turns": []}
            run["sessions"].append(srec)
            for ti, turn in enumerate(ss.turns):
                ask = expand(turn.ask or sc.ask or {}, subs)
                timeout = float(turn.timeout or sc.turn_timeout)
                message = expand(turn.message, subs)
                log(f"  [{sc.key} run {run_index + 1}] {ss.name}.t{ti + 1}: {turn.message[:70]!r}")
                bcalls0 = len(fb.calls) if fb else 0
                res = client.chat(sess["id"], message, timeout=timeout,
                                  ask_answers=ask.get("answers"), default_ask=ask.get("default"),
                                  **({"browser_port": fb.port, "browser_token": fb.token} if fb else {}))
                time.sleep(0.3)  # let trailing obslog writes land
                new_obs = obs.read_new()
                run["obslog"].extend(new_obs)
                run["snapshots"].append(snap())
                n = len(run["snapshots"])
                srec["turns"].append({
                    "session": ss.name, "session_id": sess["id"], "turn_index": ti,
                    "message": message, **res, "obslog": new_obs,
                    "snap_before": n - 2, "snap_after": n - 1,
                    **({"browser_calls": fb.calls_since(bcalls0)} if fb else {}),
                })
                calls = [e["data"].get("name") for e in res["events"] if e["event"] == "tool_call"]
                log(f"    -> {res['duration']:.1f}s, tools={calls}, "
                    f"error={res['error']!r}" if res["error"] else
                    f"    -> {res['duration']:.1f}s, tools={calls}")
                if res["timed_out"]:
                    break
        run["final_sessions"] = snapshot.full_sessions(be.data_dir)
    except Exception as e:
        run["error"] = f"{type(e).__name__}: {e}"
        run["traceback"] = traceback.format_exc()
    finally:
        if client:
            client.close()
        be.stop()
        if fb:
            fb.stop()
            run["browser"]["calls"] = fb.calls_since(0)
        out = be.read_output()
        app_log = ""
        try:
            with open(os.path.join(be.data_dir, "localllm-abuddi.log"), encoding="utf-8", errors="replace") as f:
                app_log = scrub(f.read(), [be.api_key, be.token])
        except OSError:
            pass
        run["backend_log_tail"] = (out + "\n--- localllm-abuddi.log ---\n" + app_log)[-20000:]
        repo_after = repo_state()
        if repo_before is not None and repo_after != repo_before:
            run["repo_changed"] = {"before": repo_before[:2000], "after": repo_after[:2000] if repo_after else None}
        run["duration"] = round(time.monotonic() - t0, 2)
        if keep_dir:
            dst = os.path.join(keep_dir, "artifacts")
            shutil.copytree(be.root, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".env"))
        be.cleanup()
    return run


def all_turns(run: dict) -> list[dict]:
    return [t for s in run.get("sessions", []) for t in s.get("turns", [])]


def evaluate_run(sc: Scenario, run: dict, judge=None) -> list[dict]:
    """Evaluate every expectation of the scenario against one run. Returns
    [{"id","scope","type","required","passed","detail",...}]. An implicit
    `turns_completed` check is added at scenario scope."""
    results = []
    turns = all_turns(run)

    def add(spec, scope_turns, where):
        ctx = EvalContext(run, scope_turns, where, judge=judge)
        if not scope_turns:
            results.append({"id": f"{where}:{label(spec)}", "scope": where, "type": spec["type"],
                            "required": spec.get("required", True), "passed": False,
                            "detail": "scope never ran (run aborted earlier)"})
            return
        o = evaluate(spec, ctx)
        results.append({"id": f"{where}:{label(spec)}", "scope": where, "type": spec["type"],
                        "required": spec.get("required", True), **o.to_dict()})

    if run.get("error"):
        results.append({"id": "run:no_harness_error", "scope": "run", "type": "harness",
                        "required": True, "passed": False, "detail": run["error"]})
    add({"type": "turns_completed"}, turns, "run")
    add({"type": "no_stray_writes", "required": not sc.allow_stray_writes}, turns, "run")
    for spec in sc.expect:
        add(spec, turns, "run")
    sessions = {s["name"]: s for s in run.get("sessions", [])}
    for si, ss in enumerate(sc.sessions):
        srun = sessions.get(ss.name, {"turns": []})
        for spec in ss.expect:
            add(spec, srun["turns"], ss.name)
        for ti, t in enumerate(ss.turns):
            tt = [x for x in srun["turns"] if x["turn_index"] == ti]
            for spec in t.expect:
                add(spec, tt, f"{ss.name}.t{ti + 1}")
    # make ids unique
    seen: dict[str, int] = {}
    for r in results:
        n = seen.get(r["id"], 0)
        seen[r["id"]] = n + 1
        if n:
            r["id"] = f"{r['id']}#{n + 1}"
    return results


def run_passed(outcomes: list[dict]) -> bool:
    return all(o["passed"] is not False for o in outcomes if o.get("required", True))


@dataclass
class ScenarioResult:
    scenario: Scenario
    runs: list[dict] = field(default_factory=list)          # evidence
    outcomes: list[list[dict]] = field(default_factory=list)  # per run

    @property
    def passes(self) -> int:
        return sum(1 for o in self.outcomes if run_passed(o))

    @property
    def required(self) -> int:
        return self.scenario.required_passes(len(self.runs))

    @property
    def passed(self) -> bool:
        return self.passes >= self.required


def run_scenario(sc: Scenario, runs: int | None = None, exe: str | None = None,
                 python: str | None = None, judge=None, parallel: int = 1,
                 artifacts_root: str | None = None, keep_artifacts: bool = False,
                 log=print) -> ScenarioResult:
    n = runs or sc.runs

    def one(i):
        keep = os.path.join(artifacts_root, f"run{i + 1}") if (artifacts_root and keep_artifacts) else None
        r = run_once(sc, i, exe=exe, python=python, keep_dir=keep, log=log)
        return r, evaluate_run(sc, r, judge)

    if parallel > 1:
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            pairs = list(ex.map(one, range(n)))
    else:
        pairs = [one(i) for i in range(n)]
    res = ScenarioResult(sc)
    for r, o in pairs:
        res.runs.append(r)
        res.outcomes.append(o)
    return res
