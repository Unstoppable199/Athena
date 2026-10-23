"""
Finding one file among everything in the user's own folders.

"Find the file with my fees data" names no file. The document might be
called fees.pdf, or Scan_20241203.pdf with "Tuition fee" inside it, or
it might be a photo of a receipt. So the search goes from cheap to
expensive, and keeps what it learned:

1. names and folders, for every file under the roots: free;
2. the text inside documents: read once, then kept in a cache;
3. images, read by a small vision model: the slowest step, so the
   likeliest images go first and each image is only ever read once.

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
from services.filesystem import FilesystemService


DOCUMENTS = {".pdf", ".docx", ".xlsx", ".xls", ".pptx", ".txt", ".md", ".csv", ".json", ".rtf"}
# What the vision model accepts.
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}

CACHE_PATH = WORKSPACE_DIR / "find_cache.json"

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

    def __init__(self, roots=None, cache_path: Path = None, filesystem=None):
        self.roots = [Path(r) for r in (roots if roots is not None else default_roots())]
        self.cache_path = cache_path or CACHE_PATH
        self.filesystem = filesystem or FilesystemService()
        self._files = None
        self._listed_at = 0.0
        self._cache = self._load()

    # ------------------------------------------------------------
    # The cache: path -> {mtime, size, text}
    # ------------------------------------------------------------

    def _load(self) -> dict:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save(self):
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self._cache), encoding="utf-8")
            temporary.replace(self.cache_path)
        except OSError as error:
            print(f"[FIND] could not save the cache: {error}")

    def cached_text(self, entry: dict):
        """What a file says, if it was read since it last changed."""

        known = self._cache.get(entry["path"])
        if known and known.get("mtime") == entry["mtime"] and known.get("size") == entry["size"]:
            return known.get("text")
        return None

    def remember(self, entry: dict, text: str):
        self._cache[entry["path"]] = {
            "mtime": entry["mtime"], "size": entry["size"], "text": (text or "")[:TEXT_CHARS],
        }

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
