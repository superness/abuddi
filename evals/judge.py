"""Optional LLM judge (off by default; enable with --judge).

Grades a rubric against the *observable* transcript -- user messages, the tool
calls actually made (with args) and the final answers -- using DeepSeek's
cheap model through the openai client. It is told to ignore the assistant's
claims about what it did and judge only from the recorded calls.
"""
from __future__ import annotations

import json
import os
import re

from .expectations import EvalContext, Outcome

JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "deepseek-v4-flash")

SYSTEM = (
    "You are a strict evaluator of an AI assistant's behaviour. You receive a "
    "transcript built from recorded evidence: user messages, the tool calls the "
    "assistant ACTUALLY made (name + arguments), and its final answers. Judge ONLY "
    "against the rubric. If the answer claims an action that does not appear in the "
    "recorded tool calls, treat the action as NOT done. Reply with JSON only: "
    '{"pass": true|false, "reason": "<one or two sentences citing evidence>"}'
)


def transcript(ctx: EvalContext, max_chars: int = 12000) -> str:
    lines = []
    for t in ctx.turns:
        lines.append(f"[session {t.get('session')} turn {t.get('turn_index', 0) + 1}] USER: {t.get('message')}")
        for ev in t.get("events") or []:
            if ev["event"] == "tool_call" and isinstance(ev["data"], dict):
                lines.append(f"  TOOL_CALL {ev['data'].get('name')} {json.dumps(ev['data'].get('args'), ensure_ascii=False)[:600]}")
            elif ev["event"] == "subagent" and isinstance(ev["data"], dict) and ev["data"].get("phase") in ("start", "spawned", "done", "failed"):
                d = {k: v for k, v in ev["data"].items() if k != "text"}
                lines.append(f"  SUBAGENT {json.dumps(d, ensure_ascii=False)[:400]}")
            elif ev["event"] == "ask" and isinstance(ev["data"], dict):
                lines.append(f"  ASK_USER {ev['data'].get('question')}")
        lines.append(f"  FINAL_ANSWER: {(t.get('answer') or '(none)')[:3000]}")
    text = "\n".join(lines)
    return text[-max_chars:]


def parse_verdict(text: str) -> tuple[bool | None, str]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None, f"unparseable judge output: {text[:200]!r}"
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, f"unparseable judge output: {text[:200]!r}"
    p = d.get("pass")
    if not isinstance(p, bool):
        return None, f"judge JSON lacks boolean 'pass': {d}"
    return p, str(d.get("reason", ""))


class Judge:
    def __init__(self, api_key: str, base_url: str | None = None, model: str = JUDGE_MODEL):
        import openai
        self.client = openai.OpenAI(api_key=api_key,
                                    base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                                    timeout=60)
        self.model = model

    def __call__(self, spec: dict, ctx: EvalContext) -> Outcome:
        rubric = spec["rubric"]
        try:
            resp = self.client.chat.completions.create(
                model=spec.get("model", self.model),
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": f"RUBRIC:\n{rubric}\n\nTRANSCRIPT:\n{transcript(ctx)}"}],
                max_tokens=300, temperature=0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            text = resp.choices[0].message.content or ""
        except Exception as e:
            return Outcome(False, f"judge call failed: {type(e).__name__}: {e}")
        verdict, reason = parse_verdict(text)
        if verdict is None:
            return Outcome(False, reason)
        return Outcome(verdict, f"judge: {reason}", {"rubric": rubric})
