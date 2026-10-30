"""
Finding one file among everything in the user's own folders.

"Find the file with my fees data" names no file. The document might be
called fees.pdf, or Scan_20241203.pdf with "Tuition fee" inside it, or
it might be a photo of a receipt. So the search goes from cheap to
expensive, and remembers what it read:

1. names and folders, for every file under the roots: free;
2. the text inside documents: read once, then remembered;
3. images, read by a small vision model: the slowest step, so the
   likeliest images go first and each image is read once.

What a file says is remembered across restarts, in one file that is
encrypted with the user's Windows login (services/secure_store.py), so
it is unreadable outside Athena and this account. An entry is only
trusted while the file's size and modified time are unchanged; a
changed file is read again. Entries for deleted files are dropped when
the folders are listed again. At most CACHE_LIMIT files are remembered.

The roots are fixed: Documents, Desktop, Downloads, Pictures and
OneDrive. Secrets (.env, keys, the folders that hold them) are never
listed, read or shown, the same rule as the rest of Athena.

This module only finds and reads. Which candidate is offered, and the
conversation around it, live in core/find_mode.py.
"""

import json
import os
import re
import time
from pathlib import Path

from config import WORKSPACE_DIR
from services import secure_store
from services.filesystem import FilesystemService


DOCUMENTS = {".pdf", ".docx", ".xlsx", ".xls", ".pptx", ".txt", ".md", ".csv", ".json", ".rtf"}
# What the vision model accepts.
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}

# Files whose text is remembered at once; the oldest are forgotten first.
CACHE_LIMIT = 5000

# path -> {mtime, size, text}, shared by every search (a new folder
# choice starts a new file list, not a new cache). Ordered oldest first,
# so the cap drops the oldest. Loaded from CACHE_PATH on first use.
_CACHE = {}
_STATE = {"loaded": False, "dirty": False}

# Encrypted; see services/secure_store.py.
CACHE_PATH = WORKSPACE_DIR / "find_cache.enc"


def _load_cache():
    if _STATE["loaded"]:
        return
    _STATE["loaded"] = True
    data = secure_store.load(CACHE_PATH)
    if not data:
        return
    try:
        stored = json.loads(data.decode("utf-8"))
        if isinstance(stored, dict):
            for path, entry in stored.items():
                _CACHE.setdefault(path, entry)
    except (ValueError, UnicodeDecodeError) as error:
        print(f"[FIND] cache unreadable, starting fresh: {error}")


def save_cache():
    """Write the cache, encrypted, if anything changed since the last save."""

    if not _STATE["dirty"]:
        return
    try:
        if secure_store.save(CACHE_PATH, json.dumps(_CACHE).encode("utf-8")):
            _STATE["dirty"] = False
    except OSError as error:
        print(f"[FIND] could not save the cache: {error}")

# Characters of a document's or image's text kept for matching. Enough
# for a receipt, a form or the first pages of a report, which is where a
# document says what it is.
TEXT_CHARS = 6000

# A listing of a few hundred thousand files is a mistake, not a search.
MAX_FILES = 150_000
LIST_SECONDS = 30

# Skipped beyond the filesystem service's own list: these hold program
# files, not anything the user would call "my files".
EXTRA_SKIP_DIRS = {"My Games", "WindowsPowerShell", "Zoom", "Steam", "Microsoft"}

# Words that say nothing about which file is meant.
STOPWORDS = {
    "a", "an", "the", "my", "me", "i", "find", "file", "files", "document",
    "documents", "with", "of", "for", "about", "where", "is", "that", "which",
    "has", "have", "in", "on", "to", "and", "or", "it", "its", "this", "please",
    "can", "you", "show", "get", "look", "search", "data", "some", "there",
}

_WORD = re.compile(r"[a-z0-9]+")


def default_roots() -> list:
    """Documents, Desktop, Downloads, Pictures and OneDrive, those that exist."""

    home = Path.home()
    candidates = [home / name for name in ("Documents", "Desktop", "Downloads", "Pictures")]

    onedrive = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    candidates.append(Path(onedrive) if onedrive else home / "OneDrive")

    roots, seen = [], set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def words(text: str) -> set:
    """Lower-case words of a request or a file name, minus the empty ones."""

    return {w for w in _WORD.findall((text or "").lower()) if w not in STOPWORDS and len(w) > 1}


def kind_of(path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGES:
        return "image"
    if suffix in DOCUMENTS:
        return "document"
    return "other"


def term_hits(text: str, terms) -> list:
    """The terms that occur in text, each counted once."""

    low = (text or "").lower()
    return [t for t in terms if t and t.lower() in low]


class FileFinder:
    """The file list for the roots, and a cache of what each file says."""

    def __init__(self, roots=None, filesystem=None):
        self.roots = [Path(r) for r in (roots if roots is not None else default_roots())]
        self.filesystem = filesystem or FilesystemService()
        self._files = None
        self._listed_at = 0.0
        _load_cache()
        self._cache = _CACHE

    # ------------------------------------------------------------
    # The cache: path -> {mtime, size, text}
    # ------------------------------------------------------------

    def cache_state(self, entry: dict):
        """"current" if read since it last changed, "changed" if read
        before a change, None if never read."""

        known = self._cache.get(entry["path"])
        if not known:
            return None
        if known.get("mtime") == entry["mtime"] and known.get("size") == entry["size"]:
            return "current"
        return "changed"

    def cached_text(self, entry: dict):
        """What a file says, if it was read since it last changed."""

        if self.cache_state(entry) == "current":
            return self._cache[entry["path"]].get("text")
        return None

    def remembered_text(self, entry: dict) -> str:
        """What a file said when last read, even if it has changed since."""

        return (self._cache.get(entry["path"]) or {}).get("text") or ""

    def remember(self, entry: dict, text: str):
        self._cache.pop(entry["path"], None)
        self._cache[entry["path"]] = {
            "mtime": entry["mtime"], "size": entry["size"], "text": (text or "")[:TEXT_CHARS],
        }
        _STATE["dirty"] = True
        while len(self._cache) > CACHE_LIMIT:
            self._cache.pop(next(iter(self._cache)))

    def forget_missing(self, listed: set):
        """Drop entries for files under these roots that no longer exist."""

        tops = [str(r).lower().rstrip("\\/") for r in self.roots]
        for path in list(self._cache):
            low = path.lower()
            if path not in listed and any(low.startswith(top + os.sep.lower()) or low.startswith(top + "/")
                                          for top in tops):
                self._cache.pop(path, None)
                _STATE["dirty"] = True

    # ------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------

    def _skip_dir(self, name: str) -> bool:
        return (
            name.startswith(".")
            or name in self.filesystem.SKIP_DIRS and name != "OneDrive"
            or name in self.filesystem.SENSITIVE_DIRS
            or name in EXTRA_SKIP_DIRS
        )

    def files(self, refresh: bool = False) -> list:
        """Every file under the roots: path, name, size, modified time.

        Listed once and reused for ten minutes, since a search asks for
        the list again on every "no, keep looking".
        """

        if self._files is not None and not refresh and time.time() - self._listed_at < 600:
            return self._files

        started = time.time()
        found, seen = [], set()

        for root in self.roots:
            for folder, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if not self._skip_dir(d)]

                for name in names:
                    path = Path(folder) / name
                    if name.startswith("~$") or self.filesystem._is_sensitive(path):
                        continue
                    key = str(path).lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    found.append({"path": str(path), "name": name, "size": stat.st_size,
                                  "mtime": int(stat.st_mtime), "kind": kind_of(name)})

                if len(found) >= MAX_FILES or time.time() - started > LIST_SECONDS:
                    print(f"[FIND] listing stopped early at {len(found)} files")
                    break

        print(f"[FIND] listed {len(found)} files in {time.time() - started:.1f}s")
        if len(found) < MAX_FILES and time.time() - started <= LIST_SECONDS:
            self.forget_missing({f["path"] for f in found})
        self._files = found
        self._listed_at = time.time()
        return found

    # ------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------

    def document_text(self, entry: dict) -> str:
        """A document's text, from the cache or read now."""

        known = self.cached_text(entry)
        if known is not None:
            return known

        text = ""
        if entry["size"] <= self.filesystem.MAX_FILE_SIZE:
            try:
                result = self.filesystem.read(entry["path"])
                if isinstance(result, dict) and result.get("success", True):
                    text = result.get("data") if isinstance(result.get("data"), str) else ""
            except Exception as error:
                print(f"[FIND] could not read {entry['path']}: {error}")

        self.remember(entry, text)
        return text[:TEXT_CHARS]

    def image_text(self, entry: dict, read_image) -> str:
        """What an image shows and says, from the cache or `read_image(path)`."""

        known = self.cached_text(entry)
        if known is not None:
            return known

        try:
            text = read_image(entry["path"]) or ""
        except Exception as error:
            print(f"[FIND] could not read image {entry['path']}: {error}")
            text = ""

        self.remember(entry, text)
        return text[:TEXT_CHARS]


# ----------------------------------------------------------------
# Ordering: which files to look at first
# ----------------------------------------------------------------

def name_score(entry: dict, terms) -> int:
    """How strongly a file's name and folders point at the terms."""

    path = entry["path"].lower()
    name = entry["name"].lower()
    score = 0
    for term in terms:
        t = term.lower()
        if t in name:
            score += 3
        elif t in path:
            score += 1
    return score


# Names cameras, scanners and messaging apps give files: the documents
# most likely to be a photographed receipt or form.
_SCAN_NAME = re.compile(r"(scan|img|image|photo|whatsapp|screenshot|cam|doc|receipt|pxl|dsc)", re.I)


def image_priority(entry: dict, terms) -> tuple:
    """Sort key for images: name hits first, then likely scans, then newest."""

    path = entry["path"].lower()
    likely = (
        bool(_SCAN_NAME.search(entry["name"]))
        + ("\\downloads\\" in path or "/downloads/" in path)
        + ("\\documents\\" in path or "/documents/" in path)
    )
    return (-name_score(entry, terms), -likely, -entry["mtime"])


def document_priority(entry: dict, terms) -> tuple:
    return (-name_score(entry, terms), -entry["mtime"])


def excerpt(text: str, terms, width: int = 1200) -> str:
    """The part of a text around its first matching term."""

    low = (text or "").lower()
    first = min((low.find(t.lower()) for t in terms if t and t.lower() in low), default=0)
    start = max(0, first - width // 3)
    return (text or "")[start:start + width].strip()
