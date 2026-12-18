"""The environment given to every subprocess spawned on the model's behalf.

run_command, the git checkpoint and the code workflow all start child
processes. Inheriting the backend's own environment would hand the model the
backend's secrets (DEEPSEEK_API_KEY, ABUDDI_AUTH_TOKEN, ...): a single
`Get-ChildItem env:` would print them. `scrubbed_env()` drops every variable
whose NAME matches SECRET_ENV_PATTERNS (case-insensitive shell-style globs)
and keeps the rest (PATH, SystemRoot, TEMP, ...), so commands still work.
"""
import fnmatch
import os

# Variable names never passed to a child process. Shell-style globs, matched
# case-insensitively against the whole name.
SECRET_ENV_PATTERNS = (
    "DEEPSEEK_API_KEY",
    "ABUDDI_AUTH_TOKEN",
    "OVERMIND_TOKEN",
    "DEEPCONSOLE_*TOKEN",
    "*_API_KEY",
    "*APIKEY*",
    "*_TOKEN",
    "*SECRET*",
    "*PASSWORD*",
    "*PASSWD*",
)


def is_secret_env_name(name: str) -> bool:
    upper = str(name or "").upper()
    return any(fnmatch.fnmatchcase(upper, pat) for pat in SECRET_ENV_PATTERNS)


def scrubbed_env(base: dict | None = None) -> dict:
    """A copy of `base` (default: os.environ) without secret-looking variables."""
    src = os.environ if base is None else base
    return {k: v for k, v in src.items() if not is_secret_env_name(k)}
