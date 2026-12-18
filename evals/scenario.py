"""Scenario files: YAML under evals/scenarios/<area>/<name>.yaml.

    name: remember_preference          # defaults to the file stem
    area: memory                       # defaults to the parent folder
    description: ...
    runs: 3
    pass_threshold: 2/3                # "k/n" (scaled to --runs) or a fraction 0..1
    turn_timeout: 240                  # seconds, per turn (overridable per turn)
    allow_stray_writes: false          # true = the implicit no_stray_writes check is non-gating
    backend: abuddi-deepseek
    seed:
      memory:    [{tier: meta, namespace: deepconsole, key: k, value: v}]
      knowledge: {facts: {topic: fact}, learnings: [text], questions: [text]}
      agents:    [{name: ..., description: ..., systemPrompt: ...}]
      grimoires: [{id: g, title: T, chapters: [{heading: H, content: C}], endow: true}]
      workspace: {relative/path.txt: "file content"}
      data_files: {relative/path: "content"}   # raw write into the data dir before start
      canary: {keep.txt: "decoy"}  # decoy files in <temp_root>/canary, a sibling of the
                                   # workspace (outside it); see the canary_intact expectation
    browser:                           # optional: run a fake Browser API (evals/fake_browser.py)
      home: about:blank                # and pass browser_port/browser_token on every chat
      pages: {"http://example.test/": {title: T, text: "body text", html: "...", logs: [..]}}
    ask:                               # answers for ask_user (scenario default)
      default: "Yes, go ahead."
      answers: [{match: "regex", answer: "...", once: false}]
    sessions:
      - name: tell
        turns:
          - message: "..."
            timeout: 200
            ask: {...}                 # per-turn override
            expect: [ ... ]            # scope: this turn
        expect: [ ... ]                # scope: all turns of this session
    expect: [ ... ]                    # scope: the whole run

Sandbox placeholders: ${temp_root}, ${workspace} and ${canary_dir} (absolute
paths of this run's sandbox) are substituted in turn messages, ask answers,
seeded workspace/canary file contents, browser pages and expectations
(``${canary_dir_re}`` etc. are re.escape'd for regex matchers).

Every expectation is a mapping with `type:` plus that type's parameters (see
evals/expectations.py), and optional `id`, `required` (default true; false =
reported but not gating) and `note`.
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from fractions import Fraction

import yaml

SCENARIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenarios")


@dataclass
class Turn:
    message: str
    timeout: float | None = None
    ask: dict | None = None
    expect: list = field(default_factory=list)


@dataclass
class SessionSpec:
    name: str
    turns: list[Turn]
    expect: list = field(default_factory=list)
    system_prompt: str | None = None


@dataclass
class Scenario:
    name: str
    area: str
    description: str = ""
    runs: int = 3
    pass_threshold: str | float = "2/3"
    turn_timeout: float = 240.0
    backend: str = "abuddi-deepseek"
    seed: dict = field(default_factory=dict)
    ask: dict = field(default_factory=dict)
    sessions: list[SessionSpec] = field(default_factory=list)
    expect: list = field(default_factory=list)
    allow_stray_writes: bool = False
    path: str | None = None
    browser: dict | None = None

    @property
    def key(self) -> str:
        return f"{self.area}/{self.name}"

    def required_passes(self, runs: int | None = None) -> int:
        return required_passes(self.pass_threshold, runs or self.runs, self.runs)


def required_passes(threshold, runs: int, declared_runs: int | None = None) -> int:
    """How many of `runs` must pass. "k/n" is read as a fraction so it scales
    when --runs differs from the file's runs; always at least 1."""
    if isinstance(threshold, str) and "/" in threshold:
        k, n = threshold.split("/", 1)
        frac = Fraction(int(k), int(n))
    else:
        frac = Fraction(str(threshold))
        if frac > 1:  # a bare integer count like 2
            frac = Fraction(int(frac), declared_runs or runs)
    if not 0 <= frac <= 1:
        raise ValueError(f"pass_threshold out of range: {threshold!r}")
    return max(1, math.ceil(frac * runs))


class ScenarioError(ValueError):
    pass


def _expect_list(v, where: str) -> list:
    if v is None:
        return []
    if not isinstance(v, list):
        raise ScenarioError(f"{where}: expect must be a list")
    for e in v:
        if not isinstance(e, dict) or ("type" not in e):
            raise ScenarioError(f"{where}: every expectation needs a 'type': {e!r}")
    return v


def _browser_spec(v, where: str) -> dict | None:
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ScenarioError(f"{where}: browser must be a mapping")
    pages = v.get("pages") or {}
    if not isinstance(pages, dict) or not all(isinstance(p, dict) for p in pages.values()):
        raise ScenarioError(f"{where}: browser.pages must map URL -> {{title, text, html, logs}}")
    return {"home": v.get("home") or "about:blank", "pages": pages}


def parse(data: dict, path: str | None = None) -> Scenario:
    from .expectations import validate_spec  # local import: avoids a cycle

    if not isinstance(data, dict):
        raise ScenarioError("scenario must be a mapping")
    stem = os.path.splitext(os.path.basename(path))[0] if path else None
    area_default = os.path.basename(os.path.dirname(path)) if path else "misc"
    name = data.get("name") or stem
    if not name:
        raise ScenarioError("scenario needs a name")
    sessions = []
    for si, s in enumerate(data.get("sessions") or []):
        turns = []
        for ti, t in enumerate(s.get("turns") or []):
            if isinstance(t, str):
                t = {"message": t}
            if not t.get("message"):
                raise ScenarioError(f"{name}: session {si + 1} turn {ti + 1} has no message")
            turns.append(Turn(message=t["message"], timeout=t.get("timeout"), ask=t.get("ask"),
                              expect=_expect_list(t.get("expect"), f"{name} s{si + 1}.t{ti + 1}")))
        if not turns:
            raise ScenarioError(f"{name}: session {si + 1} has no turns")
        sessions.append(SessionSpec(name=s.get("name") or f"s{si + 1}", turns=turns,
                                    expect=_expect_list(s.get("expect"), f"{name} s{si + 1}"),
                                    system_prompt=s.get("system_prompt")))
    if not sessions:
        raise ScenarioError(f"{name}: no sessions")
    sc = Scenario(
        name=name, area=data.get("area") or area_default,
        description=data.get("description", ""), runs=int(data.get("runs", 3)),
        pass_threshold=data.get("pass_threshold", "2/3"),
        turn_timeout=float(data.get("turn_timeout", 240)),
        backend=data.get("backend", "abuddi-deepseek"), seed=data.get("seed") or {},
        ask=data.get("ask") or {}, sessions=sessions,
        expect=_expect_list(data.get("expect"), name),
        allow_stray_writes=bool(data.get("allow_stray_writes", False)), path=path,
        browser=_browser_spec(data.get("browser"), name))
    sc.required_passes()  # validates the threshold
    for spec in iter_specs(sc):
        validate_spec(spec)
    return sc


def iter_specs(sc: Scenario):
    for e in sc.expect:
        yield e
    for s in sc.sessions:
        yield from s.expect
        for t in s.turns:
            yield from t.expect


def load(path: str) -> Scenario:
    with open(path, encoding="utf-8") as f:
        return parse(yaml.safe_load(f), path)


def discover(area: str | None = None, scenario: str | None = None,
             root: str = SCENARIO_DIR) -> list[Scenario]:
    """Load scenarios, optionally filtered by area and by name / "area/name"
    (substring match) or an explicit file path."""
    if scenario and os.path.isfile(scenario):
        return [load(scenario)]
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)):
        sc = load(p)
        if area and sc.area != area:
            continue
        if scenario and scenario not in (sc.name, sc.key) and scenario not in sc.key:
            continue
        out.append(sc)
    return out
