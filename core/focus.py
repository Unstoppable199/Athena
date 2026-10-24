"""
Focuses: telling Athena what kind of task a message is.

A mode (Fast, Balanced, Max, Ultra) decides which model answers. A
focus decides what the answer is about. Left on General, Athena works
that out itself: a router call sorts chat from lookups, and the planner
picks from every tool. When the user already knows - "this is about my
files", "search the web" - that guess is wasted work and a chance to
guess wrong. A showcase run asked "which C++ files are in the project"
and every mode listed the whole folder; asked to run a program, Fast
wrote what it thought the output would be.

So a focus, like a skill in Claude, is picked by the user: from the
picker beside the mode, or with a slash command at the start of one
message ("/web who won the race"). It then:

- skips the router (Writing skips the planner too, since it uses no
  tools at all),
- narrows the planner, or Ultra's gatherer, to the focus's tools,
- adds instructions for that kind of answer to the response prompt.

A message that plainly belongs elsewhere is not forced into the focus:
when the planner's own keyword check names a domain the focus has no
tool for ("what's the weather" while on Files), that message is
answered as General. The deterministic checks before routing run in
every focus, and grounding is unchanged: a focus narrows what may be
looked up, never what counts as evidence.

Find is a focus of its own, with its own conversation: see
core/find_mode.py.
"""

import re


FILE_TOOLS = frozenset({
    "filesystem.list", "filesystem.exists", "filesystem.info",
    "filesystem.read", "filesystem.search", "filesystem.semantic_search",
})
CODE_TOOLS = frozenset({"code.generate", "code.run", "python.run"})
LIVE_TOOLS = frozenset({
    "system.datetime", "weather.current", "finance.quote", "finance.exchange",
})


FILES_STYLE = """

----------------------------------------
FOCUS: FILES
----------------------------------------

The user is working with their own files.

- Answer from what the files actually say; quote or name the file a
  fact came from.
- When asked about several files, give each file its own line: its
  name, then what it is or does.
- When comparing files, say which file says what.
"""

CODE_STYLE = """

----------------------------------------
FOCUS: CODE
----------------------------------------

The user is asking for code.

- When the user asks for a program to be run, report the output the
  program actually printed, never what it would print.
- Give complete, runnable code, not fragments.
- Keep explanations short and after the result.
"""

WEB_STYLE = """

----------------------------------------
FOCUS: WEB SEARCH
----------------------------------------

The user wants current information from the web.

- Prefer the most recent dated information in the sources, and give
  the date.
- Name the source each fact came from.
- If the sources disagree, say so and say which is newer.
"""

LIVE_STYLE = """

----------------------------------------
FOCUS: LIVE DATA
----------------------------------------

The user wants an exact live figure: a time, the weather, a share
price or an exchange rate.

- Give the figure first, in one or two sentences, with its time or
  date.
- No background or explanation unless asked.
"""

WRITING_STYLE = """

----------------------------------------
FOCUS: WRITING
----------------------------------------

The user wants writing or conversation, not a lookup. Write what was
asked for, in the form asked for.
"""


# tools=None means every tool, chosen as usual; an empty set means none
# (the chat path). "route" False means the router is skipped.
FOCUSES = {
    "general": {
        "label": "General",
        "command": None,
        "blurb": "Athena decides what each message needs.",
        "tools": None,
        "style": None,
        "route": True,
    },
    "files": {
        "label": "Files",
        "command": "files",
        "blurb": "Read, compare and describe your files.",
        "tools": FILE_TOOLS,
        "style": FILES_STYLE,
        "route": False,
    },
    "fileall": {
        "label": "Files: all",
        "command": "fileall",
        "blurb": "One answer across every matching file, such as the total of all your receipts.",
        "tools": FILE_TOOLS,
        "style": FILES_STYLE + """
- The answer covers several files: say what each one contributes, then
  give the combined answer.
""",
        "route": False,
    },
    "code": {
        "label": "Code",
        "command": "code",
        "blurb": "Write and run programs, and show their real output.",
        # Reading a file stays available: "fix the bug in main.py".
        "tools": CODE_TOOLS | {"filesystem.read"},
        "style": CODE_STYLE,
        "route": False,
    },
    "web": {
        "label": "Web search",
        "command": "web",
        "blurb": "Current information from the web, with sources.",
        "tools": frozenset({"web.search"}),
        "style": WEB_STYLE,
        "route": False,
    },
    "live": {
        "label": "Live data",
        "command": "live",
        "blurb": "Time, weather, share prices and exchange rates.",
        "tools": LIVE_TOOLS,
        "style": LIVE_STYLE,
        "route": False,
    },
    "writing": {
        "label": "Writing",
        "command": "write",
        "blurb": "Writing and conversation, with no lookups.",
        "tools": frozenset(),
        "style": WRITING_STYLE,
        "route": False,
    },
    "findall": {
        "label": "Find all",
        "command": "findall",
        "blurb": "Lists every matching file at once, or every copy of the file you have open.",
        "tools": None,
        "style": None,
        "route": False,
    },
    "find": {
        "label": "Find a file",
        "command": "find",
        "blurb": "Searches your folders and images for a file, and asks if it found the right one.",
        "tools": None,
        "style": None,
        "route": False,
    },
}

DEFAULT_FOCUS = "general"

_COMMAND = re.compile(r"^\s*/([a-z]+)\b[ \t]*", re.IGNORECASE)
_BY_COMMAND = {f["command"]: name for name, f in FOCUSES.items() if f["command"]}


def resolve(name) -> str:
    """A known focus name, or the default."""

    return name if name in FOCUSES else DEFAULT_FOCUS


def parse_command(message: str):
    """("files", "rest of the message") for "/files rest of the message".

    (None, message) when the message does not start with a known
    command - an unknown "/something" is left alone, since a path like
    "/usr/bin" or a fraction is not a command.
    """

    match = _COMMAND.match(message or "")

    if not match:
        return None, message

    focus = _BY_COMMAND.get(match.group(1).lower())

    if not focus:
        return None, message

    return focus, message[match.end():].strip()


def tools_for(focus: str):
    return FOCUSES[resolve(focus)]["tools"]


def style_for(focus: str):
    return FOCUSES[resolve(focus)]["style"]


def skips_router(focus: str) -> bool:
    return not FOCUSES[resolve(focus)]["route"]


def narrow(allowed: set, focus: str, all_tools: set) -> tuple:
    """The planner's tools for this focus: (tools, fell_back).

    `allowed` is what the planner's own keyword check picked; when it
    found no clear domain it is every tool. Inside the focus, that is
    cut to the focus's tools. A keyword check that names only domains
    outside the focus means the message belongs elsewhere: it keeps
    its own tools and the message is answered as General.
    """

    tools = tools_for(focus)

    if tools is None:
        return set(allowed), False

    if not tools:
        return set(), False

    overlap = set(allowed) & tools

    if overlap:
        return overlap, False

    if set(allowed) != set(all_tools):
        return set(allowed), True

    return set(tools), False
