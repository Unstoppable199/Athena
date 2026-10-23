"""
Asking before running code Athena wrote itself.

Athena writes Python to answer some questions and runs it, unsandboxed,
with the user's permissions. Most of that code is arithmetic, and
running it is how answers are worked out rather than guessed. But a
model can be steered by what it reads - a web page or a file can contain
text written to look like instructions - so code that does more than
compute must not run unseen.

So a step that would run code runs straight away only when:

- the user asked for code to be run ("write and run...", "run it"), or
- it is plain computation: only standard maths and data modules, no
  files, no network, no other programs, no way round those rules
  (eval, exec, __import__, dunder attributes); or
- it is a script outside Athena's workspace, which the user named.

Anything else stops the turn and shows the code with Run / Don't run.
"Run it" runs exactly that code and finishes the answer; anything else
leaves it unrun.
"""

import ast
import hashlib
import re
from pathlib import Path

from config import WORKSPACE_DIR


# Modules that compute and nothing else.
SAFE_MODULES = {
    "math", "cmath", "statistics", "decimal", "fractions", "random", "datetime",
    "calendar", "itertools", "functools", "operator", "collections", "heapq",
    "bisect", "re", "string", "textwrap", "json", "time", "numbers", "typing",
    "dataclasses", "enum", "copy", "pprint", "unicodedata",
}

# Built-ins that reach outside a calculation or get round the checks.
UNSAFE_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
    "memoryview",
}

# "Write and run", "run it", "execute this", "show me the output".
_ASKS_TO_RUN = re.compile(
    r"\b(run|re-?run|execute|exec)\b|\bshow (me )?(the |its )?output\b",
    re.IGNORECASE,
)

APPROVE = {"run it", "run", "yes", "y", "yes run it", "go ahead", "ok run it", "okay run it",
           "approve", "run the code", "yes, run it"}
DECLINE = {"don't run", "dont run", "don't run it", "dont run it", "no", "n", "cancel",
           "stop", "do not run", "do not run it", "no thanks"}


class CodeNeedsApproval(Exception):
    """Raised instead of running code that needs the user's say-so."""

    def __init__(self, tool: str, args: dict, code: str):
        super().__init__("This code needs approval before it runs.")
        self.tool = tool
        # Not "args": Exception keeps its own tuple under that name.
        self.step_args = dict(args or {})
        self.code = code


def fingerprint(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()


def asks_to_run(request: str) -> bool:
    return bool(_ASKS_TO_RUN.search(request or ""))


def is_pure_computation(code: str) -> bool:
    """Whether code only computes: safe imports, no unsafe built-ins, no
    dunder attributes. Code that does not parse cannot run at all, so it
    counts as safe (it will fail with a syntax error)."""

    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] not in SAFE_MODULES for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in SAFE_MODULES or node.level:
                return False
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in UNSAFE_CALLS:
                return False
        elif isinstance(node, ast.Name) and node.id in UNSAFE_CALLS | {"__builtins__"}:
            return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def code_of(tool: str, args: dict):
    """(code, written by Athena) for a run step, or (None, False)."""

    snippet = (args or {}).get("code") or (args or {}).get("snippet")
    if snippet:
        return snippet, True

    path = (args or {}).get("path") or (args or {}).get("file")
    if not path:
        return None, False

    file = Path(path)
    try:
        inside = WORKSPACE_DIR.resolve() in file.resolve().parents
    except OSError:
        inside = False

    if not inside:
        # A script of the user's own that they named: running it is
        # what they asked for.
        return None, False

    try:
        return file.read_text(encoding="utf-8", errors="replace"), True
    except OSError:
        return None, False


def check(tool: str, args: dict, request: str, approved: set):
    """Raise CodeNeedsApproval if this run step must be confirmed."""

    if tool not in ("code.run", "python.run"):
        return

    code, written_by_athena = code_of(tool, args)
    if not written_by_athena or code is None:
        return
    if fingerprint(code) in approved:
        return
    if asks_to_run(request) or is_pure_computation(code):
        return

    raise CodeNeedsApproval(tool, args, code)


def reply_kind(message: str):
    """"approve", "decline", or None for anything else."""

    text = " ".join((message or "").lower().strip(" .!?").split())
    if text in APPROVE:
        return "approve"
    if text in DECLINE:
        return "decline"
    return None


def approval_text(code: str) -> str:
    shown = code if len(code) <= 4000 else code[:4000] + "\n# ... (shortened)"
    return (
        "I wrote this code to answer you, but it does more than a calculation "
        "(it uses files, other programs, the network or other modules), so I "
        f"haven't run it yet:\n\n{shown}\n\nShould I run it?"
    )
