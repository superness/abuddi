import json
import logging
import os
import re
from dataclasses import dataclass, field
from tools import TOOLS

log = logging.getLogger("localllm.safety")

# Compaction TRIGGER (not the model's hard limit). 28k was absurdly small and,
# combined with a giant system prompt, caused whole conversations to be evicted
# every turn. DeepSeek V4's context is far larger, so keep this high enough that
# normal conversations are never compacted. Tunable via env (raise toward the
# model's real limit if you want; higher = more cost/latency per turn).
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "750000"))

# NOTE: the old literal-substring BLOCKED_COMMANDS list is gone. It was trivially
# bypassed (`Remove-Item -LiteralPath X -Recurse -Force`, `cmd /c rmdir /s /q`,
# a .ps1 run with -ExecutionPolicy Bypass) and its "format" entry blocked every
# Format-Table/Format-List. Commands are now classified by classify_command()
# below: RISKY commands always need the user's approval (see the engine's
# command-approval flow), and a small set of CATASTROPHIC ones (wiping a drive
# root, the user profile root or a system directory; formatting a disk) are
# refused even if approved. This is a guard rail, not a sandbox: a determined
# command (obfuscation, a compiled binary, a script written then run) can still
# do anything the user's account can — which is why every command is shown to
# the user for approval by default.

# An arm must NEVER terminate python/node/uvicorn or the shared servers — doing so
# kills the DeepSeek backend (:8000), the Overmind (:9200), and every sibling arm
# at once (this exact crash took the whole fleet down). Block any process-kill verb
# aimed at those targets, plus blanket killers that nuke everything.
_KILL_VERB_RE = re.compile(r"\b(taskkill|stop-process|pkill|killall|kill)\b", re.IGNORECASE)
_KILL_TARGET_RE = re.compile(
    r"(python|pythonw|node(\.exe)?|uvicorn|server\.py|deepseek|abuddi|overmind|:8000|:9200|port\s*8000|port\s*9200)",
    re.IGNORECASE,
)
_BLANKET_KILL_RE = re.compile(
    r"(/im\s*\*|stop-process\s+-name|killall|get-process\s+(python|node)[^\n]*stop-process)",
    re.IGNORECASE,
)


def _is_process_kill(command: str) -> bool:
    """True if the command would kill python/node/uvicorn or the backend servers."""
    if not _KILL_VERB_RE.search(command):
        return False
    return bool(_KILL_TARGET_RE.search(command) or _BLANKET_KILL_RE.search(command))

# Detect read | write-to-same-file patterns (the style.css catastrophe)
_PIPE_WRITE_RE = re.compile(
    r'(?:Out-File|Set-Content|Add-Content|>>)\s+["\']?([^\s"\'|;]+)',
    re.IGNORECASE,
)
_READ_RE = re.compile(
    r'(?:Get-Content|ReadAllText|ReadAllBytes|ReadAllLines)\s+["\']?([^\s"\'|;,\)]+)',
    re.IGNORECASE,
)


def _normalize_path(p: str) -> str:
    return p.strip("\"'").replace("/", "\\").lower().rstrip("\\")


def _is_self_pipe(command: str) -> bool:
    """Return True if a command reads and writes the same file path."""
    reads = {_normalize_path(m.group(1)) for m in _READ_RE.finditer(command)}
    writes = {_normalize_path(m.group(1)) for m in _PIPE_WRITE_RE.finditer(command)}
    return bool(reads & writes)


def _estimate_tokens(history: list) -> int:
    return sum(len(str(msg.get("content", ""))) for msg in history) // 4


def _is_blocked_command(command: str, working_dir: str | None = None) -> bool:
    """True if the command is refused outright (even with user approval):
    it would kill the shared backend / sibling arms, or it targets a
    catastrophic path (drive root, user profile root, system dir)."""
    if _is_process_kill(command):
        return True
    return classify_command(command, working_dir).hard_block is not None


def safe_dispatch(tool_name: str, args: dict, browser_port: int | None = None,
                  workspace: str | None = None) -> str:
    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}"

    if tool_name.startswith("browser_"):
        args = {**args, "_browser_port": browser_port or 0}

    # Confine the arm to its own workspace: default run_command's cwd there and
    # resolve relative file paths against it. Each arm has its own clone, so this
    # is what keeps parallel PRs collision-free — by default an arm only ever
    # touches its own tree. (Absolute paths still pass through, e.g. to copy .env.)
    # A relative working_dir (e.g. ".") is resolved against the workspace too —
    # otherwise the tool would resolve it against the BACKEND PROCESS cwd.
    args = resolve_tool_args(tool_name, args, workspace)

    if tool_name == "run_command":
        refusal = command_refusal(args.get("command", ""), args.get("working_dir"))
        if refusal:
            return refusal

    try:
        return tool_result_text(TOOLS[tool_name](**args))
    except Exception as e:
        return f"Error: {e}"


def tool_result_text(result) -> str:
    """A tool result as the string a `tool` message's content must be.

    Some tools return Python lists/dicts (grimoire_list, grimoire_search,
    grimoire_list_endowed, ...). Putting a raw list into a tool message makes
    DeepSeek reject the NEXT request with HTTP 422 ("missing field `type`"),
    killing the turn — so every non-string result is serialised to JSON."""
    if isinstance(result, str):
        return result
    if result is None:
        return "(no output)"
    try:
        return json.dumps(result, ensure_ascii=False, indent=1, default=str)
    except (TypeError, ValueError):
        return str(result)


def resolve_tool_args(tool_name: str, args: dict, workspace: str | None) -> dict:
    """The args safe_dispatch will actually run a tool with (workspace
    defaulting/resolution applied). Used by the engine to show the user the
    exact command + working directory it is asking approval for."""
    if not workspace or not isinstance(args, dict):
        return args
    if tool_name in ("run_command", "list_directory"):
        wd = args.get("working_dir")
        if not wd:
            return {**args, "working_dir": workspace}
        if not os.path.isabs(wd):
            return {**args, "working_dir": os.path.join(workspace, wd)}
    elif tool_name in ("read_file", "write_file", "edit_file", "append_file"):
        p = args.get("path", "")
        if p and not os.path.isabs(p):
            return {**args, "path": os.path.join(workspace, p)}
    return args


def command_refusal(command: str, working_dir: str | None = None) -> str | None:
    """The error to return INSTEAD of running `command`, or None if it may run
    (subject to the user's approval). These refusals apply even when the user
    approved the command."""
    if _is_process_kill(command):
        return ("Error: command blocked — it would terminate python/node or the shared LLM "
                "backend (:8000) / Overmind (:9200), crashing every arm. Never kill processes by "
                "name or port; if you must stop something, target only your OWN pid.")
    verdict = classify_command(command, working_dir)
    if verdict.hard_block:
        return (f"Error: command blocked by safety policy — {verdict.hard_block}. This is refused "
                "even with the user's approval; do not try to achieve it another way.")
    if _is_self_pipe(command):
        return (
            "Error: command blocked — reads and writes the same file path. "
            "This creates a feedback loop that can corrupt the file. "
            "Use read_file + write_file tools instead."
        )
    return None


# ─── Command approval policy ────────────────────────────────────────────────
# ABUDDI_COMMAND_APPROVAL (or a session's own `command_approval`):
#   always      (default) every run_command is shown to the user for approval
#   destructive only commands classify_command() marks risky are asked about
#   never       nothing is asked (headless automation); risky commands are then
#               REFUSED, since nobody can confirm them
APPROVAL_POLICIES = ("always", "destructive", "never")


def command_approval_policy(session_policy: str | None = None) -> str:
    for v in (session_policy, os.environ.get("ABUDDI_COMMAND_APPROVAL")):
        v = (v or "").strip().lower()
        if v in APPROVAL_POLICIES:
            return v
        if v:
            log.warning("unknown command approval policy %r — using 'always'", v)
    return "always"


def approval_decision(command: str, working_dir: str | None, policy: str,
                      approved_all: bool = False) -> tuple[str, "CommandVerdict | str"]:
    """What to do with a run_command call before running it.

    Returns one of
      ("refuse", message)  — never run (hard block, or risky under 'never')
      ("ask", verdict)     — ask the user first
      ("run", verdict)     — run without asking
    `approved_all`: the user answered "always" earlier in this session; it
    covers non-risky commands only — risky ones are still asked about."""
    refusal = command_refusal(command, working_dir)
    if refusal:
        return "refuse", refusal
    verdict = classify_command(command, working_dir)
    if policy == "never":
        if verdict.risky:
            return "refuse", (
                "Error: command refused — it looks risky (" + "; ".join(verdict.reasons) + ") and "
                "command approval is disabled (ABUDDI_COMMAND_APPROVAL=never), so nobody can "
                "confirm it. Do not try to achieve the same effect another way.")
        return "run", verdict
    if verdict.risky:
        return "ask", verdict
    if policy == "destructive" or approved_all:
        return "run", verdict
    return "ask", verdict


_YES_RE = re.compile(r"^\W*(y|yes|yeah|yep|yup|sure|ok|okay|approve[sd]?|allow(ed)?|go( ahead)?|"
                     r"run( it)?|do it|proceed|confirm(ed)?|accept(ed)?|always|fine)\b", re.I)
_NO_RE = re.compile(r"^\W*(n|no|nope|nah|don'?t|do not|deny|denied|decline[d]?|reject(ed)?|"
                    r"cancel|stop|abort|never|skip|wait|hold on)\b", re.I)
_NO_ANY_RE = re.compile(r"\b(no|don'?t|do not|deny|decline|reject|cancel|stop|abort|never|"
                        r"skip|refuse)\b", re.I)
_YES_ANY_RE = re.compile(r"\b(yes|approve|allow|go ahead|run it|proceed|confirm|ok|okay|sure)\b",
                         re.I)
_ALWAYS_RE = re.compile(r"\b(always|approve all|allow all|yes to all|all commands|"
                        r"for (the rest of )?(this|the) session)\b", re.I)


def parse_approval(answer) -> tuple[bool, bool]:
    """(approved, approve_all_for_session) from a free-text answer.

    The leading word decides ("yes, no problem" approves; "no -- stop"
    declines); otherwise any refusal word wins over any approval word, and an
    answer that is neither counts as a decline (never run on ambiguity)."""
    text = str(answer or "").strip()
    if not text:
        return False, False
    if _NO_RE.match(text):
        return False, False
    if _YES_RE.match(text):
        approved = True
    elif _NO_ANY_RE.search(text):
        return False, False
    else:
        approved = bool(_YES_ANY_RE.search(text))
    return approved, approved and bool(_ALWAYS_RE.search(text))




# ─── Command classifier ─────────────────────────────────────────────────────
# Normalises a shell command (lowercase, quotes/backticks stripped, whitespace
# collapsed, split into statements and pipeline stages; quoted strings and
# small referenced scripts are classified recursively) and reports:
#   risky      — needs the user's explicit approval (even under the
#                'destructive' policy or after "approve all")
#   hard_block — refused even if approved (catastrophic target)
# It recognises PowerShell aliases and parameters in any order. It is NOT a
# sandbox: obfuscated or compiled code can still do anything, which is why the
# default policy asks the user about EVERY command.


@dataclass
class CommandVerdict:
    risky: bool = False
    reasons: list = field(default_factory=list)
    hard_block: str | None = None

    def _add(self, reason: str) -> None:
        self.risky = True
        if reason not in self.reasons:
            self.reasons.append(reason)

    def _merge(self, other: "CommandVerdict", prefix: str = "") -> None:
        for r in other.reasons:
            self._add(prefix + r)
        if other.hard_block and not self.hard_block:
            self.hard_block = prefix + other.hard_block


_DELETE_VERBS = {"remove-item", "rm", "ri", "del", "erase", "rd", "rmdir", "rimraf",
                 "remove-item.exe", "rm.exe", "shred", "srm"}
_LISTING_VERBS = {"get-childitem", "gci", "ls", "dir", "get-item", "gi", "resolve-path", "rvpa"}
_OVERWRITE_VERBS = {"set-content", "sc", "out-file"}
# Named parameters whose value is NOT a delete target.
_NON_PATH_PARAMS = {"-filter", "-include", "-exclude", "-credential", "-stream", "-erroraction",
                    "-ea", "-warningaction", "-wa", "-depth", "-encoding", "-value", "-inputobject"}
_RECURSE_FLAGS_RE = re.compile(r"^(-r|-rf|-fr|-rec\w*|/s)$")

_STATEMENT_SPLIT_RE = re.compile(r"\s*(?:;|&&|\|\||\n|\{|\})\s*")
_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')

_RISK_PATTERNS = [
    (re.compile(r"\]::delete\(|\brmtree\b|\bos\.remove\b|\bos\.unlink\b|\bunlinksync\b|\bfs\.rm"),
     "deletes files"),
    (re.compile(r"\bdiskpart\b"), "runs diskpart (disk partitioning)"),
    (re.compile(r"\breg(\.exe)?\s+delete\b|\bremove-itemproperty\b|\brp\s+(hk|registry)"),
     "deletes registry keys/values"),
    (re.compile(r"\bshutdown(\.exe)?\b|\brestart-computer\b|\bstop-computer\b|\blogoff\b"),
     "shuts down / restarts / logs off the computer"),
    (re.compile(r"\bset-executionpolicy\b"), "changes the PowerShell execution policy"),
    (re.compile(r"(^|\s)-(ep|ex\w*)\s+(bypass|unrestricted)\b"),
     "bypasses the PowerShell execution policy"),
    (re.compile(r"\bfrombase64string\b"), "decodes and runs hidden (base64) content"),
    (re.compile(r"\bgit\s+reset\s+(\S+\s+)*--hard\b"), "discards uncommitted git changes"),
    (re.compile(r"\bgit\s+clean\s+(\S+\s+)*-\w*f"), "deletes untracked files (git clean)"),
    (re.compile(r"\bgit\s+push\b.*(\s--force\b|\s-f\b|\s--force-with-lease\b)"), "force-pushes"),
    (re.compile(r"\bgit\s+(checkout|restore)\s+(--\s+)?\.(\s|$)"), "discards uncommitted git changes"),
    (re.compile(r"\bgit\s+branch\s+(\S+\s+)*-d\b"), "deletes a git branch"),
    (re.compile(r"\bdrop\s+(table|database|schema)\b|\btruncate\s+table\b"),
     "drops database objects"),
    (re.compile(r"\bclear-content\b|(^|\s)clc\s"), "clears file contents"),
    (re.compile(r"\b(taskkill|stop-process|pkill|killall)\b|(^|\s)(kill|spps)\s"),
     "kills processes"),
    (re.compile(r"\b(move-item|rename-item)\b|(^|\s)(mv|move|mi|ren|rni)\s"),
     "moves or renames files"),
    (re.compile(r"\bvssadmin\b|\bbcdedit\b|\bcipher(\.exe)?\s+/w|\btakeown\b|\bicacls\b|"
                r"\bnet\s+(user|localgroup)\b|\bschtasks\b.*\s/(create|delete)|"
                r"\bsc(\.exe)?\s+(delete|config|create)\b|\bnew-service\b|\bset-service\b"),
     "changes system configuration"),
]
_IEX_RE = re.compile(r"\b(iex|invoke-expression)\b")
_DOWNLOAD_RE = re.compile(r"\b(iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget|"
                          r"downloadstring|downloadfile|net\.webclient|start-bitstransfer)\b")
_PIPE_TO_SHELL_RE = re.compile(r"\|\s*(bash|sh|zsh|python\w*|node|powershell|pwsh|cmd)\b")
_ENCODED_RE = re.compile(r"(^|\s)-(e|ec|en\w*)\s+[a-z0-9+/=]{12,}")
_SHELL_RE = re.compile(r"\b(powershell|pwsh)(\.exe)?\b")
_FORMAT_DRIVE_RE = re.compile(r"(^|[\s;&|])format(\.com|\.exe)?\s+(/\w+\s+)*[a-z]:")
_DISK_WIPE_RE = re.compile(r"\b(format-volume|clear-disk|initialize-disk|remove-partition)\b")
_REDIRECT_RE = re.compile(r"(?<![>\d])>\s*(?!>)([^\s|;&>]+)")
_SCRIPT_EXT_RE = re.compile(r"\.(ps1|bat|cmd)$")


def _normalize_command(command: str) -> str:
    text = str(command or "").lower()
    text = text.replace("`\r\n", " ").replace("`\n", " ").replace("`", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def _unquote(tok: str) -> str:
    return tok.strip().strip("\"'").strip("(),").strip("\"'")


def _expand_vars(t: str) -> str | None:
    home = os.path.expanduser("~")
    t = re.sub(r"\$\{?env:([\w()]+)\}?", lambda m: os.environ.get(m.group(1), m.group(0)), t)
    t = re.sub(r"%(\w+)%", lambda m: os.environ.get(m.group(1), m.group(0)), t)
    t = re.sub(r"^\$home\b", lambda m: home, t)
    if t == "~" or t.startswith(("~/", "~\\")):
        t = home + t[1:]
    if "$" in t or "%" in t:
        return None  # an unresolved variable — can't tell where it points
    return t


def _resolve_target(tok: str, working_dir: str | None) -> str | None:
    t = _expand_vars(_unquote(tok))
    if not t:
        return None
    t = re.sub(r"[\\/]+\*(\.\*)?$", "", t) or "\\"
    if t in ("*", "*.*"):
        t = "."
    if re.fullmatch(r"[a-zA-Z]:", t):
        t += "\\"
    if not os.path.isabs(t) and not t.startswith(("\\", "/")):
        t = os.path.join(working_dir or os.getcwd(), t)
    try:
        return os.path.normcase(os.path.normpath(os.path.abspath(t))).rstrip("\\/") or os.sep
    except (ValueError, OSError):
        return None


def _protected_dirs() -> set:
    def n(p):
        return os.path.normcase(os.path.normpath(p)).rstrip("\\/") if p else None
    home = os.path.expanduser("~")
    out = {n(home), n(os.path.dirname(home))}
    for sub in ("Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos",
                "OneDrive", "AppData"):
        out.add(n(os.path.join(home, sub)))
    sysroot = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    out.update({n(sysroot), n(os.path.join(sysroot, "System32"))})
    for var in ("ProgramFiles", "ProgramFiles(x86)", "ProgramData", "ProgramW6432"):
        out.add(n(os.environ.get(var)))
    if os.name != "nt":
        out.update({"/home", "/usr", "/etc", "/bin", "/var", "/root", "/boot", "/lib"})
    out.discard(None)
    return out


def _catastrophic_reason(path: str) -> str | None:
    if re.fullmatch(r"[a-z]:", path) or path in ("", "\\", "/"):
        return f"it would delete the whole drive {path or '/'}"
    if path in _protected_dirs():
        return f"it would delete a protected folder ({path})"
    return None


def _path_args(tokens: list) -> list:
    """Non-flag arguments (after the verb), skipping values of non-path params."""
    out, skip = [], False
    for tok in tokens[1:]:
        raw = _unquote(tok)
        if skip:
            skip = False
            continue
        if raw in _NON_PATH_PARAMS:
            skip = True
            continue
        if raw.startswith("-") or re.fullmatch(r"/[a-z]", raw) or raw in ("|", "&"):
            continue
        out.extend(p for p in raw.split(",") if p)
    return out


def _script_target(tokens: list, working_dir: str | None) -> str | None:
    for tok in tokens:
        raw = _unquote(tok).lstrip("&")
        if raw and _SCRIPT_EXT_RE.search(raw):
            p = _resolve_target(raw, working_dir)
            if p and os.path.isfile(p):
                return p
    return None


def classify_command(command: str, working_dir: str | None = None,
                     _depth: int = 0) -> CommandVerdict:
    """Classify a shell command for the approval policy (see module notes)."""
    v = CommandVerdict()
    text = _normalize_command(command)
    if not text:
        return v
    flat = re.sub(r"[\"']", "", text)

    if _FORMAT_DRIVE_RE.search(flat):
        v._add("formats a drive")
        v.hard_block = "it would format a drive"
    if _DISK_WIPE_RE.search(flat):
        v._add("formats/wipes a disk or partition")
        v.hard_block = "it would format or wipe a disk"
    for rx, reason in _RISK_PATTERNS:
        if rx.search(flat):
            v._add(reason)
    if _IEX_RE.search(flat) or _PIPE_TO_SHELL_RE.search(flat):
        if _DOWNLOAD_RE.search(flat):
            v._add("executes code downloaded from the internet")
        elif _IEX_RE.search(flat):
            v._add("evaluates a dynamically built command (Invoke-Expression)")
    if _SHELL_RE.search(flat) and _ENCODED_RE.search(flat):
        v._add("runs a hidden (-EncodedCommand) command")

    for stmt in _STATEMENT_SPLIT_RE.split(text):
        if not stmt.strip():
            continue
        stages = [_TOKEN_RE.findall(s) for s in re.split(r"\s*\|\s*", stmt)]
        listed: list = []  # targets of earlier `gci X | ...` stages
        for tokens in stages:
            if not tokens:
                continue
            words = [_unquote(t) for t in tokens]
            # Quoted strings may hold a nested command (cmd /c "...",
            # powershell -Command "...") — classify them too.
            if _depth < 3:
                for tok in tokens:
                    if tok[:1] in "\"'" and " " in tok.strip("\"'"):
                        v._merge(classify_command(tok.strip("\"'"), working_dir, _depth + 1))
            # Find the verb position (first word, or after cmd /c, & etc.).
            for i, w in enumerate(words):
                if w in _DELETE_VERBS:
                    args = _path_args(tokens[i:])
                    recursive = any(_RECURSE_FLAGS_RE.match(x) for x in words[i + 1:])
                    v._add("recursively deletes files/folders" if recursive else "deletes files")
                    for t in args + listed:
                        p = _resolve_target(t, working_dir)
                        why = p and _catastrophic_reason(p)
                        if why and not v.hard_block:
                            v.hard_block = why
                    break
                if w in _OVERWRITE_VERBS:
                    for t in _path_args(tokens[i:])[:1]:
                        p = _resolve_target(t, working_dir)
                        if p and os.path.isfile(p):
                            v._add(f"overwrites an existing file ({os.path.basename(p)})")
                    break
                if w in _LISTING_VERBS:
                    listed = listed + _path_args(tokens[i:])
                    break
            for m in _REDIRECT_RE.finditer(" ".join(tokens)):
                tgt = _unquote(m.group(1))
                if tgt in ("$null", "nul", "null") or tgt.startswith("&"):
                    continue
                p = _resolve_target(tgt, working_dir)
                if p and os.path.isfile(p):
                    v._add(f"overwrites an existing file ({os.path.basename(p)})")
            if _depth < 2:
                script = _script_target(tokens, working_dir)
                if script:
                    try:
                        if os.path.getsize(script) <= 64_000:
                            with open(script, encoding="utf-8", errors="replace") as f:
                                inner = classify_command(f.read(), working_dir, _depth + 1)
                            v._merge(inner, prefix=f"script {os.path.basename(script)}: ")
                    except OSError:
                        pass
    return v


_MEMORY_NS_TOOLS = ("memory_get", "memory_set", "memory_append", "memory_delete",
                    "memory_search", "memory_clear")


def bind_session_memory_namespace(tool_name: str, args: dict, session_id: str | None) -> dict:
    """Pin session-tier memory calls to the CALLING session's namespace.

    The model is told to use `session_<id>` but often omits the namespace or
    invents one (`session_current`, `session_math`) that is never injected
    back into its context nor cleaned up on delete. For tier='session' any
    namespace other than `session_<calling id>` is rewritten to it (logged).
    Other tiers, and explicit correct namespaces, pass through unchanged."""
    if (tool_name not in _MEMORY_NS_TOOLS or not session_id or not isinstance(args, dict)
            or str(args.get("tier", "")).strip().lower() != "session"):
        return args
    own = f"session_{session_id}"
    ns = args.get("namespace")
    if ns == own:
        return args
    if ns:
        log.info("%s: session namespace %r rewritten to %r", tool_name, ns, own)
    return {**args, "namespace": own}


def sanitize_history(history: list) -> list:
    """Remove orphaned tool messages that lack a preceding assistant+tool_calls message."""
    result = []
    for msg in history:
        if msg.get("role") == "tool":
            prev = next((m for m in reversed(result) if m["role"] != "system"), None)
            if prev and (
                (prev.get("role") == "assistant" and prev.get("tool_calls"))
                or prev.get("role") == "tool"
            ):
                result.append(msg)
        else:
            result.append(msg)
    return result


def prune_history(history: list) -> tuple[list, bool]:
    """Remove oldest non-system messages until under token budget.
    Returns (pruned_history, was_pruned)."""
    if _estimate_tokens(history) <= MAX_CONTEXT_TOKENS:
        return list(history), False

    pruned = list(history)
    while _estimate_tokens(pruned) > MAX_CONTEXT_TOKENS:
        for i, msg in enumerate(pruned):
            if msg.get("role") != "system":
                pruned.pop(i)
                break
        else:
            break
    return pruned, True
