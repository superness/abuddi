"""Behaviour-evaluation harness for the abuddi backend that powers DeepConsole.

Answers "does the AI actually USE DeepConsole's features (sub-agents, agent
definitions, memory, knowledge, grimoires, tools) when it should, and leave
them alone when it shouldn't?" Every verdict comes from observable evidence --
the SSE event trace, logs/events.jsonl, session files and on-disk state --
never from what the model claims in its answer.

Live runs go through the CLI only (``python -m evals.run``); plain ``pytest``
runs only the offline unit tests in tests/evals/.
"""
