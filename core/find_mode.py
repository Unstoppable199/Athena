"""
Find: search the user's folders for one file, and ask if it is the one.

"Find the file with my fees data" -> Athena offers its best match, with
where it is and why it matched, and asks. "Yes" ends the search and
opens the file, so "what's the total?" works next. "No" sets that file
aside and the search carries on from where it was. "Stop" ends it.

Every model call here uses the small model (gemma3:4b by default),
whatever mode is selected: it can read images, it loads in seconds,
and none of this needs a large model's judgement - turning a request
into search words, reading a photo, and saying whether one file fits.

The search runs in stages (see services/file_finder.py): names, then
the text inside documents, then images. It keeps going until a file
matches or everything has been checked, without stopping to ask; the
stage text shows how far it has got, and Stop ends it. What it reads is
saved as it goes, so nothing read is read twice.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path

import core.agent as _agent
from config import FIND_MODEL
from core.conversation_state import ConversationState
from models.ollama_model import OllamaModel
from services import file_finder as _ff


TURN_SECONDS = 90
# Candidates the small model checks per stage before moving on. A
# file whose name matches but whose content doesn't is cheap to reject.
MAX_CHECKS_PER_TURN = 25

YES = {"yes", "y", "yeah", "yep", "yup", "that's it", "thats it", "that's the one",
       "thats the one", "correct", "right", "this one", "that one", "perfect"}
NO = {"no", "n", "nope", "nah", "not that", "not this", "not that one", "not this one",
      "wrong", "keep looking", "keep going", "continue", "next", "another", "try again"}
STOP = {"stop", "cancel", "never mind", "nevermind", "forget it", "quit", "exit", "stop searching"}

# Shared across turns: the file list and the read cache, for the
# folders being searched. Picking other folders starts a new list; the
# read cache on disk is shared, so nothing is read twice either way.
_FINDER = None
_ROOTS = None


def finder(roots=None):
    global _FINDER, _ROOTS
    wanted = tuple(roots or ())
    if _FINDER is None or wanted != _ROOTS:
        _FINDER = _ff.FileFinder(roots=list(wanted) or None)
        _ROOTS = wanted
    return _FINDER


def small_model():
    # Unloaded two minutes after the search goes quiet, so it does not
    # keep sitting next to the mode's own model.
    return OllamaModel(FIND_MODEL, keep_alive="2m")


def _normalise(message: str) -> str:
    return " ".join((message or "").lower().strip(" .!?").split())


def reply_kind(message: str):
    """"yes", "no", "stop", or None for anything else."""

    text = _normalise(message)
    for kind, phrases in (("yes", YES), ("no", NO), ("stop", STOP)):
        if text in phrases:
            return kind
    return None


# ----------------------------------------------------------------
# The small model's three jobs
# ----------------------------------------------------------------

TERMS_SYSTEM = """
You help search a person's own computer for one file. Turn their request
into search words: the words that file's name or contents would likely
contain, including other words for the same thing (for "fees": fee,
fees, tuition, challan, invoice, receipt, payment). Lower-case, single
words or short phrases, at most 12. Also say whether the file is more
likely a document, an image (a photo or scan), or either.
""".strip()

TERMS_SCHEMA = {
    "type": "object",
    "properties": {
        "terms": {"type": "array", "items": {"type": "string"}},
        "likely": {"type": "string", "enum": ["document", "image", "either"]},
    },
    "required": ["terms", "likely"],
}

CHECK_SYSTEM = """
You check whether one file is the file a person is looking for. You see
their request, the file's name and folder, and part of what it contains.
Say whether it matches - it really contains or is what they asked for,
not just a similar word - and give a reason of at most 15 words that
names what in the file matches.
""".strip()

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "match": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["match", "reason"],
}

IMAGE_PROMPT = (
    "Write out any text in this image, then describe what it shows in one "
    "sentence (for example: a fee receipt, a train ticket, a selfie)."
)


def search_terms(request: str) -> tuple:
    """(terms, likely kind) for a request; plain words if the model fails."""

    plain = sorted(_ff.words(request))
    try:
        raw = small_model().complete(TERMS_SYSTEM, f"Request: {request}", schema=TERMS_SCHEMA,
                                     num_predict=120, think=False)
        data = json.loads(raw)
        # Words like "data" or "file" match half the disk and say nothing.
        terms = [t.strip().lower() for t in data.get("terms") or []
                 if isinstance(t, str) and t.strip() and t.strip().lower() not in _ff.STOPWORDS]
        terms = list(dict.fromkeys(terms + plain))[:16]
        return terms or plain, data.get("likely") or "either"
    except Exception as error:
        print(f"[FIND] search words failed, using the request's own: {error}")
        return plain, "either"


def read_image(path: str) -> str:
    """The small vision model's reading of one image."""

    return small_model().chat(ConversationState(), IMAGE_PROMPT, images=[path], num_predict=200)


def check(request: str, entry: dict, text: str, terms) -> tuple:
    """(matches, reason) from the small model."""

    modified = datetime.fromtimestamp(entry["mtime"]).strftime("%d %b %Y")
    shown = _ff.excerpt(text, terms) if text else "(nothing readable inside)"
    message = (
        f"Request: {request}\n\nFile: {entry['name']}\nFolder: {Path(entry['path']).parent}\n"
        f"Modified: {modified}\n\nContents (part):\n{shown}"
    )
    try:
        raw = small_model().complete(CHECK_SYSTEM, message, schema=CHECK_SCHEMA,
                                     num_predict=80, think=False)
        data = json.loads(raw)
        return bool(data.get("match")), str(data.get("reason") or "").strip()
    except Exception as error:
        print(f"[FIND] check failed for {entry['path']}: {error}")
        return False, ""


# ----------------------------------------------------------------
# The search
# ----------------------------------------------------------------

def _candidates(search: dict, files: list):
    """Files to check, in order, as (stage, entry):

    0. "known": files already read, unchanged since, whose name or
       remembered text matches - checked straight from memory;
    0b. "changed": files that matched when read but have changed since -
       read again, then checked;
    then the files never read (and changed ones that didn't match):
    1. files (not images) whose names match,
    2. documents whose names don't, by what is inside them,
    3. images whose names match,
    4. images whose names don't.

    Files read before, unchanged, and not matching are skipped: their
    answer is already known. Images come last among unread files
    because each takes a few seconds to read.
    """

    terms = search["terms"]
    done = set(search["checked"])
    fresh = [f for f in files if f["path"] not in done]
    cache = finder(search.get("roots"))

    # A name match is a search word in the file's own name. A folder
    # name alone ("Payments", "Data") is not enough; it only moves its
    # files up within a stage. The user's own words outrank the model's
    # alternatives: asked for "fees", HostelFees2026.pdf comes before an
    # invoice for a phone. Plurals are cut so "fees" finds feereceipt.
    own = {w.rstrip("s") for w in _ff.words(search["request"]) if len(w.rstrip("s")) > 2}

    def own_hits(entry):
        name = entry["name"].lower()
        return sum(1 for w in own if w in name)

    def name_matches(entry):
        return bool(_ff.term_hits(entry["name"], terms) or own_hits(entry))

    by_name = lambda f: (-own_hits(f), -_ff.name_score(f, terms), -f["mtime"])

    known, changed, unread = [], [], []
    for f in fresh:
        state = cache.cache_state(f)
        matched_before = name_matches(f) or bool(_ff.term_hits(cache.remembered_text(f), terms))
        if state == "current":
            if matched_before:
                known.append(f)
        elif state == "changed" and matched_before:
            changed.append(f)
        else:
            unread.append(f)

    files_named = sorted((f for f in unread if f["kind"] != "image" and name_matches(f)), key=by_name)
    documents = sorted((f for f in unread if f["kind"] == "document" and not name_matches(f)),
                       key=lambda f: _ff.document_priority(f, terms))
    images_named = sorted((f for f in unread if f["kind"] == "image" and name_matches(f)), key=by_name)
    images = sorted((f for f in unread if f["kind"] == "image" and not name_matches(f)),
                    key=lambda f: _ff.image_priority(f, terms))

    for stage, entries in (("known", sorted(known, key=by_name)), ("changed", sorted(changed, key=by_name)),
                           ("name", files_named), ("document", documents),
                           ("image-name", images_named), ("image", images)):
        for entry in entries:
            yield stage, entry


def _contents(entry: dict) -> str:
    if entry["kind"] == "image":
        return finder(_ROOTS).image_text(entry, read_image)
    if entry["kind"] == "document":
        return finder(_ROOTS).document_text(entry)
    return ""


def next_match(search: dict):
    """Look until a file matches or the turn's time runs out.

    Returns (entry, reason) or (None, None). Updates search["checked"],
    search["counts"] and search["exhausted"].
    """

    started = time.time()
    checks = 0
    files = finder(search.get("roots")).files()
    terms = search["terms"]

    for stage, entry in _candidates(search, files):

        if time.time() - started > TURN_SECONDS or checks >= MAX_CHECKS_PER_TURN:
            return None, None

        _agent.PROGRESS.set(
            {"name": "Checking files whose names match",
             "document": "Reading your documents",
             "image-name": "Reading images whose names match",
             "known": "Checking files it has read before",
             "changed": "Re-reading files that have changed",
             "image": "Reading your images"}[stage] + f" · {len(search['checked'])} checked",
            "plan",
        )

        search["checked"].append(entry["path"])
        counted = {"image-name": "image", "changed": "known"}.get(stage, stage)
        search["counts"][counted] = search["counts"].get(counted, 0) + 1
        text = _contents(entry)

        # Content stages only ask the model about files whose text
        # mentions a search word: reading is the cost there, and a
        # check per unrelated file would double it.
        if stage not in ("name", "image-name", "known", "changed") and not _ff.term_hits(text, terms):
            continue

        checks += 1
        matches, reason = check(search["request"], entry, text, terms)
        if matches:
            return entry, reason

    search["exhausted"] = True
    return None, None


# ----------------------------------------------------------------
# The conversation
# ----------------------------------------------------------------

def _offer_text(entry: dict, reason: str) -> str:
    modified = datetime.fromtimestamp(entry["mtime"]).strftime("%d %b %Y")
    why = f" {reason[0].upper()}{reason[1:]}" if reason else ""
    if why and not why.endswith("."):
        why += "."
    return (
        f"Is this the one?\n{entry['path']}\nModified {modified}.{why}\n\n"
        "Say yes to open it, no to keep looking, or stop."
    )


def _progress_text(search: dict) -> str:
    counts = search["counts"]
    parts = []
    if counts.get("name"):
        parts.append(f"{counts['name']} by name")
    if counts.get("document"):
        parts.append(f"{counts['document']} documents")
    if counts.get("image"):
        parts.append(f"{counts['image']} images")
    if counts.get("known"):
        parts.insert(0, f"{counts['known']} it had read before")
    so_far = ", ".join(parts) or "nothing yet"
    return (f"No match yet. I've checked {so_far}. Say keep looking to carry on "
            "(images take a few seconds each), or stop.")


def _reply(agent, message: str, text: str, card: dict = None) -> str:
    agent.state.messages.append({"role": "user", "content": message})
    agent.state.messages.append({"role": "assistant", "content": text})
    agent.state.last_capabilities = []
    agent.state.last_capability_steps = []
    agent.last_find_card = card
    return text


def _where(search: dict) -> str:
    roots = search.get("roots") or []
    if not roots:
        return "Documents, Desktop, Downloads, Pictures and OneDrive"
    return ", ".join(roots)


SNIPPET_CHARS = 320


def snippet(entry: dict, terms) -> str:
    """The lines of a document around its first matching word, for the
    card, so most offers can be judged without opening the file.
    Images show the image itself instead."""

    if entry["kind"] != "document":
        return ""
    text = finder(_ROOTS).cached_text(entry) or ""
    part = " ".join(_ff.excerpt(text, terms, width=SNIPPET_CHARS).split())
    return part[:SNIPPET_CHARS] + ("…" if len(part) > SNIPPET_CHARS else "")


def _search_turn(agent, message: str) -> str:
    search = agent.state.find

    # Keeps going until a file matches or everything has been checked,
    # without stopping to ask "keep looking?". next_match still returns
    # every TURN_SECONDS or MAX_CHECKS_PER_TURN checks, which is where
    # what was read gets saved; the user can press Stop at any time
    # (PROGRESS.set inside it raises Stopped).
    while True:
        entry, reason = next_match(search)
        _ff.save_cache()
        if entry or search.get("exhausted"):
            break

    if entry:
        search["offered"] = entry["path"]
        modified = datetime.fromtimestamp(entry["mtime"]).strftime("%d %b %Y")
        return _reply(agent, message, _offer_text(entry, reason), {
            "type": "offer", "path": entry["path"], "name": entry["name"],
            "modified": modified, "reason": reason, "image": entry["kind"] == "image",
            "snippet": snippet(entry, search["terms"]),
            # Only documents and images may be opened: anything else
            # (a program, a script, a shortcut) would run.
            "openable": entry["kind"] in ("document", "image"),
        })

    if search.get("exhausted"):
        agent.state.find = None
        return _reply(agent, message,
                      f"I've looked through everything in {_where(search)} and found "
                      "nothing else that matches. Try "
                      "describing the file differently, for example what it says or "
                      "roughly when you got it.", {"type": "done"})

    return _reply(agent, message, _progress_text(search), {"type": "progress"})


def start(agent, message: str) -> str:
    """A new search for the file `message` describes."""

    request = (message or "").strip()
    if not request:
        return _reply(agent, message, "What file are you looking for? Describe what it is or "
                      "what's in it, for example \"my hostel fee receipt\".")

    _agent.PROGRESS.used("find")
    _agent.PROGRESS.set("Working out what to look for", "plan")
    terms, likely = search_terms(request)
    print(f"[FIND] {request!r} -> {terms} (likely {likely})")

    agent.state.find = {"request": request, "terms": terms, "likely": likely,
                        "roots": list(getattr(agent, "search_folders", None) or []),
                        "checked": [], "counts": {}, "offered": None, "exhausted": False}
    return _search_turn(agent, message)


def answer(agent, message: str) -> str:
    """A reply to the last offer: yes, no or stop."""

    search = agent.state.find
    kind = reply_kind(message)

    if kind == "stop":
        agent.state.find = None
        return _reply(agent, message, "Stopped searching.", {"type": "done"})

    if kind == "yes" and search.get("offered"):
        path = search["offered"]
        agent.state.find = None
        # The found file becomes the open document, so the next question
        # is about it without naming it again.
        agent.state.last_file_path = path
        return _reply(agent, message,
                      f"Found it: {path}\nIt's open now, so you can ask about it directly.",
                      {"type": "done", "path": path})

    _agent.PROGRESS.used("find")
    search["offered"] = None
    return _search_turn(agent, message)


# ----------------------------------------------------------------
# Several files at once, for the Files focus
# ----------------------------------------------------------------

_ACROSS = re.compile(
    r"\b(all|every|each|across|both|total|sum|add up|altogether|combined|compare)\b.{0,40}"
    r"\b(files?|documents?|receipts?|invoices?|bills?|statements?|reports?|notes|pdfs?|sheets?|slips?)\b"
    r"|\b(files?|documents?|receipts?|invoices?|bills?|statements?|pdfs?)\b.{0,30}\b(all|each|every|together|combined)\b",
    re.IGNORECASE,
)

COLLECT_LIMIT = 8
# /fileall reads more files, still bounded: every file's text goes into
# one prompt, and the model's context has room for about this many.
FILEALL_LIMIT = 15
COLLECT_SECONDS = 120


def asks_across_files(message: str) -> bool:
    """Whether a request is about a set of files rather than one."""

    return bool(_ACROSS.search(message or ""))


def collect(agent, request: str, limit: int = COLLECT_LIMIT) -> list:
    """Paths of up to `limit` files that match the request.

    The same search as Find - names, then document text, then images,
    each match checked by the small model - but gathering every match
    instead of asking about each one. Bounded in time so a question
    about "all my receipts" cannot read the whole disk.
    """

    _agent.PROGRESS.set("Working out what to look for", "plan")
    terms, likely = search_terms(request)
    search = {"request": request, "terms": terms, "likely": likely,
              "roots": list(getattr(agent, "search_folders", None) or []),
              "checked": [], "counts": {}, "offered": None, "exhausted": False}

    found = []
    started = time.time()
    while len(found) < limit and not search["exhausted"] and time.time() - started < COLLECT_SECONDS:
        entry, _ = next_match(search)
        if entry is None:
            if not search["exhausted"]:
                continue
            break
        if entry["kind"] != "other":
            found.append(entry["path"])

    _ff.save_cache()
    print(f"[FILES] collected {len(found)} matching file(s) for {request!r}")
    return found



# ----------------------------------------------------------------
# Find all: every match at once, as a list
# ----------------------------------------------------------------
#
# "/findall my invoices", or "find all ..." in Find, does not stop at
# the first match to ask: it collects every file that matches and lists
# them, each with Open file / Show in folder. "This" or "copies" with a
# file open (one Find just found, say) looks for that file in
# particular: identical copies, however renamed, and files that mention
# its own identifiers, such as an invoice or order number.

_WANTS_ALL = re.compile(r"\b(all|every|each|occurrences?|copies|duplicates?|everywhere)\b", re.IGNORECASE)
_MEANS_OPEN_FILE = re.compile(
    r"\b(this|that|it|same|copies|copy of|duplicates?|occurrences? of)\b", re.IGNORECASE)

# Long numbers and letter-number codes: invoice, order, receipt and
# roll numbers. Dates and plain years are left out.
_IDENTIFIER = re.compile(r"\b(?=[A-Z0-9/-]*\d)[A-Z0-9][A-Z0-9/-]{5,}\b", re.IGNORECASE)

FIND_ALL_LIMIT = 50


def wants_all(message: str) -> bool:
    return bool(_WANTS_ALL.search(message or ""))


def _identifiers(text: str) -> list:
    found = []
    for match in _IDENTIFIER.findall(text or ""):
        token = match.strip("/-")
        if re.fullmatch(r"(19|20)\d\d", token) or re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", token):
            continue
        if token.lower() not in (f.lower() for f in found):
            found.append(token)
    return found[:6]


def _file_hash(path: str) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _copies_of(source: str, files: list) -> list:
    """Files with the same contents as `source`, however they are named."""

    try:
        size = Path(source).stat().st_size
        wanted = _file_hash(source)
    except OSError:
        return []
    same_size = [f for f in files if f["size"] == size and f["path"].lower() != source.lower()]
    copies = []
    for entry in same_size:
        try:
            if _file_hash(entry["path"]) == wanted:
                copies.append(entry)
        except OSError:
            continue
    return copies


def _listed(entry: dict, reason: str, terms) -> dict:
    return {
        "path": entry["path"], "name": entry["name"],
        "modified": datetime.fromtimestamp(entry["mtime"]).strftime("%d %b %Y"),
        "reason": reason, "image": entry["kind"] == "image",
        "snippet": snippet(entry, terms),
        "openable": entry["kind"] in ("document", "image"),
    }


def _list_text(search: dict, items: list) -> str:
    if not items:
        text = "No matching files yet."
    else:
        lines = [f"{i}. {item['path']} ({item['modified']}){' - ' + item['reason'] if item['reason'] else ''}"
                 for i, item in enumerate(items, 1)]
        text = f"Found {len(items)} matching file{'s' if len(items) != 1 else ''}:\n" + "\n".join(lines)
    if search.get("exhausted"):
        return text + f"\n\nThat's everything in {_where(search)}."
    return text + f"\n\nStopped at {FIND_ALL_LIMIT} matches. Say keep looking for more, or stop."


def _find_all_turn(agent, message: str) -> str:
    """Collect matches until everything is checked (or FIND_ALL_LIMIT
    matches are found), without stopping to ask. Stop ends it."""

    search = agent.state.find
    items = search.setdefault("items", [])

    while not search["exhausted"] and len(items) < FIND_ALL_LIMIT:
        entry, reason = next_match(search)
        _ff.save_cache()
        if entry is not None:
            items.append(_listed(entry, reason, search["terms"]))

    search["listed"] = [item["path"] for item in items]
    _ff.save_cache()
    return _reply(agent, message, _list_text(search, items),
                  {"type": "list", "items": items, "done": bool(search["exhausted"])})


def start_all(agent, message: str) -> str:
    """A new search that lists every match instead of asking about one."""

    request = (message or "").strip()
    if not request:
        return _reply(agent, message, "What should I find all of? For example \"all my fee "
                      "receipts\", or open a file and say \"find all copies of this\".")

    _agent.PROGRESS.used("find")
    _agent.PROGRESS.set("Working out what to look for", "plan")

    roots = list(getattr(agent, "search_folders", None) or [])
    source = getattr(agent.state, "last_file_path", None)
    about_open_file = bool(source and Path(source).is_file() and _MEANS_OPEN_FILE.search(request))

    items, terms, likely = [], [], "either"
    if about_open_file:
        # That file in particular: its own identifiers and name words.
        text = finder(roots).document_text({
            "path": source, "name": Path(source).name, "size": Path(source).stat().st_size,
            "mtime": int(Path(source).stat().st_mtime), "kind": _ff.kind_of(source),
        }) if _ff.kind_of(source) == "document" else ""
        terms = _identifiers(text) + sorted(_ff.words(Path(source).stem))
        _agent.PROGRESS.set("Looking for copies", "plan")
        for entry in _copies_of(source, finder(roots).files()):
            items.append(_listed(entry, "an identical copy", terms))
        print(f"[FIND] all of {source!r}: {len(items)} copies, terms {terms}")
    if not terms:
        terms, likely = search_terms(request)

    agent.state.find = {"request": request, "terms": terms, "likely": likely, "roots": roots,
                        "checked": [source] if about_open_file else [], "counts": {},
                        "offered": None, "exhausted": False, "all": True, "items": items}
    agent.state.find["checked"] += [item["path"] for item in items]
    return _find_all_turn(agent, message)

def handles(agent, message: str, focus: str) -> bool:
    """Whether this message belongs to Find."""

    if getattr(agent.state, "find", None):
        if reply_kind(message):
            return True
        # Anything else ends the search: the user moved on.
        print("[FIND] new subject -> search ended")
        agent.state.find = None
    return focus in ("find", "findall")


def respond(agent, message: str) -> str:
    search = getattr(agent.state, "find", None)
    if search and search.get("all"):
        if reply_kind(message) == "stop":
            agent.state.find = None
            return _reply(agent, message, "Stopped searching.", {"type": "done"})
        _agent.PROGRESS.used("find")
        return _find_all_turn(agent, message)
    if search:
        return answer(agent, message)
    if getattr(agent, "turn_focus", None) == "findall" or wants_all(message):
        return start_all(agent, message)
    return start(agent, message)
