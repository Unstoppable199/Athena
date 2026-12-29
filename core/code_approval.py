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
  files, no network, no other programs, and none of the known ways round
  those rules (see below); or
- it is a script outside Athena's workspace, which the user named.

Anything else stops the turn and shows the code with Run / Don't run.
"Run it" runs exactly that code and finishes the answer; anything else
leaves it unrun.

The computation check reads the code without running it. Python is too
dynamic for that to be a sandbox: it refuses every way round that is
known, and anything it is unsure of is shown to the user.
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

# Modules inside a safe one that may be imported by their full name.
_SAFE_SUBMODULES = {"collections.abc"}

# Built-ins that reach outside a calculation or get round the checks.
UNSAFE_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
    "memoryview",
}

# Safe modules carry others as ordinary attributes - dataclasses.sys,
# typing.sys - and from sys every loaded module can be reached.
_CARRIED_MODULES = {
    "abc", "annotationlib", "bltns", "builtins", "codecs", "contextlib",
    "copyreg", "importlib", "inspect", "io", "keyword", "linecache", "modules", "os",
    "reprlib", "subprocess", "sys", "types", "warnings", "weakref",
}

# These look an attribute up from text, or evaluate or compile text, so what
# they reach cannot be seen by reading the code.
_LOOKUPS_BY_TEXT = {
    "attrgetter", "methodcaller", "Formatter", "get_field", "vformat",
    "get_type_hints", "evaluate_forward_ref", "ForwardRef",
    "singledispatch", "singledispatchmethod", "update_wrapper", "wraps",
    "make_dataclass",
}

# A paused generator or a traceback holds its frame, and a frame holds
# every built-in, __import__ among them.
_FRAME_ATTRIBUTES = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await", "tb_frame", "tb_next", "f_back",
    "f_builtins", "f_code", "f_generator", "f_globals", "f_locals", "f_trace",
}

_HARMLESS_DUNDERS = {"__name__", "__doc__", "__file__", "__slots__", "__all__"}

# The underscore names of a namedtuple, which are its public methods.
_NAMEDTUPLE_METHODS = {"_asdict", "_fields", "_make", "_replace"}

# A declaration like "# coding: raw_unicode_escape" makes Python read a
# comment as code.
_CODING = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)")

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


def _declares_other_encoding(code: str) -> bool:
    for line in re.split(r"\r\n|\r|\n", code)[:2]:
        found = _CODING.match(line)
        if found and found.group(1).lower().replace("_", "-") not in ("utf-8", "utf8"):
            return True
    return False


def _unsafe_attribute(name: str) -> bool:
    """Whether taking this name from an object could lead out of the
    computation. Private names are refused whole: random._os is one."""

    if name in _NAMEDTUPLE_METHODS:
        return False
    return (name.startswith("_") or name in _CARRIED_MODULES
            or name in _LOOKUPS_BY_TEXT or name in _FRAME_ATTRIBUTES)


def _unsafe_name(name: str) -> bool:
    if name.startswith("__"):
        return name not in _HARMLESS_DUNDERS
    return name in UNSAFE_CALLS or name in _LOOKUPS_BY_TEXT


def is_pure_computation(code: str) -> bool:
    """Whether code only computes: safe imports, no unsafe built-ins, and
    no name or attribute that leads out of them. Code that does not parse
    cannot run at all, so it counts as safe (it will fail with a syntax
    error)."""

    code = code or ""
    if _declares_other_encoding(code):
        return False

    try:
        # As bytes, the way Python reads a file it runs: a byte order mark
        # is a syntax error in a string and ignored in a file.
        tree = ast.parse(code.encode("utf-8"))
    except SyntaxError:
        return True
    except (ValueError, RecursionError, MemoryError):
        return False

    allowed = SAFE_MODULES | _SAFE_SUBMODULES
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name not in allowed for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in allowed:
                return False
            if any(_unsafe_attribute(alias.name) for alias in node.names):
                return False
        elif isinstance(node, ast.Name):
            if _unsafe_name(node.id):
                return False
        elif isinstance(node, ast.Attribute):
            if _unsafe_attribute(node.attr):
                return False
        elif isinstance(node, ast.MatchClass):
            # "case object(sys=s)" takes an attribute without writing one.
            if any(_unsafe_attribute(name) for name in node.kwd_attrs):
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
