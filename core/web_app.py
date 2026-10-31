"""
Athena Web Interface.

A minimal FastAPI server exposing Athena's Agent over HTTP,
paired with a single-page browser chat UI. Local-only by design -
bound to 127.0.0.1, not exposed on the network.
"""

import base64
import os
import math
import subprocess
import copy
import re
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

import time

from config import (
    ATHENA_HOST, ATHENA_PORT, ULTRA_MODEL_LABEL, ULTRA_MODEL_PATH, ULTRA_SERVER_EXE,
)
from core import __version__
from core import focus as _focus
from services import file_finder as _file_finder
from services import speech as _speech
from services.filesystem import FilesystemService as _FilesystemService

_FILESYSTEM_SENSITIVE_DIRS = {d.lower() for d in _FilesystemService.SENSITIVE_DIRS}
from core.agent import (
    Agent, PROGRESS, RESPONSE_MODEL, MODES, RETIRED_MODES, Stopped,
    resolve_mode,
)
from models.ollama_model import (USAGE, ModelResourceError, _gpu_profile, _model_layout,
                                 model_size_gb)
from services import benchmark, resource_limits, runner_limits, tuning

# Normally main.py has already done this, but this module is also a
# direct entry point (`uvicorn core.web_app:app`), where redirected
# output would otherwise be cp1252 and crash on any non-ASCII print.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

print("Loading model...")
agent = Agent()
# The mode decides which applied benchmark settings its models use.
tuning.set_active_mode(getattr(agent, "mode", None))

# Name the model from the constant rather than a literal, so the
# startup line can't quietly claim the wrong model after a swap.
print(f"Loading {RESPONSE_MODEL}...      ✓")

TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):

    yield

    agent.shutdown()


app = FastAPI(
    title="Athena",
    version=__version__,
    description="Local, evidence-grounded assistant API.",
    lifespan=lifespan,
)

# Athena has no login: anything that can reach it can read every saved
# conversation and make it read files or run code. Binding to loopback
# keeps other machines out, but not other websites in the user's own
# browser, so two more checks:
#
# DNS rebinding: a page at evil.example re-points its name to 127.0.0.1
# and becomes "same-origin" with Athena. Its requests still carry
# Host: evil.example, so only Athena's own host names are accepted.
# ("testserver" is the name Starlette's TestClient uses.)
_LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]
if ATHENA_HOST not in _LOCAL_HOSTS and ATHENA_HOST != "0.0.0.0":
    _LOCAL_HOSTS.append(ATHENA_HOST)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=_LOCAL_HOSTS)

# Cross-site requests: any website can make the browser POST a form to
# 127.0.0.1. Endpoints with a JSON body are protected by the content
# type, but /retry, /stop and the conversation switches take no body.
# A state-changing request from another origin is refused.
_LOCAL_ORIGINS = {f"http://{host}:{ATHENA_PORT}" for host in _LOCAL_HOSTS}


@app.middleware("http")
async def _same_origin_only(request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        cross_site = request.headers.get("sec-fetch-site") == "cross-site"
        if cross_site or (origin and origin not in _LOCAL_ORIGINS):
            return PlainTextResponse("Cross-site requests are not allowed.", status_code=403)
    return await call_next(request)


STATIC_DIR = Path(__file__).parent / "static"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)
class ChatRequest(BaseModel):
    message: str
    image: str | None = None


class ChatResponse(BaseModel):
    response: str
    # Controlled application failures still use the normal response shape so
    # the local UI can always render them. This flag prevents a failure from
    # looking like a successfully completed answer in the pipeline.
    error: bool = False
    seconds: float = 0.0
    tokens: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    # Tokens the model actually had to work through. The rest of
    # "tokens" was served from Ollama's prompt cache and only counted,
    # which is why the total on screen looked so much larger than the
    # work behind it.
    computed_tokens: int = 0
    # Split out so the interface can show three numbers that add up:
    # what was read, what was reused from the cache, what was written.
    read_tokens: int = 0
    cached_tokens: int = 0
    # True when the user stopped this reply. Lets the interface show it
    # as stopped rather than as an answer that happens to read oddly.
    stopped: bool = False
    sources: list[dict] = Field(default_factory=list)
    # A Find reply's card: the file offered and why ("offer"), a search
    # still going ("progress"), or a finished one ("done"). None for
    # every other reply.
    find: dict | None = None
    # Code waiting for the user's yes before it runs.
    approval: dict | None = None


class ModeRequest(BaseModel):
    mode: str


class RenameRequest(BaseModel):
    title: str


class LimitsRequest(BaseModel):
    # None (or 0) means "no cap" for every number.
    vram_gb: float | None = None
    cpu_threads: int | None = None
    cpu_cores: int | None = None
    ram_gb: float | None = None
    low_priority: bool = False


# One reply at a time. FastAPI runs a plain `def` endpoint on a
# threadpool, so two overlapping requests really do execute side by
# side - and they would share one Agent, one conversation history and
# one PROGRESS. Before the stop button that could not happen, because
# the browser kept the send button disabled until the reply arrived
# and the reply only arrived when the turn was over.
#
# Stopping breaks that: the page gives up waiting immediately, while
# the turn keeps going until it reaches a stage where it can stop. A
# message sent in that window would interleave its history with the
# turn being abandoned, and its start_turn() would clear the stop flag
# the old turn had not yet noticed - leaving a turn nobody can stop.
#
# Switching conversations takes it for the same reason: swapping the
# history out from under a turn that is still reading it would answer
# the new question against the old conversation.
_TURN = threading.Lock()

# Long enough to cover a stop landing mid-stage, short enough that the
# page is not left hanging if something is genuinely stuck.
_TURN_WAIT_SECONDS = 20
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_IMAGE_BASE64_CHARS = 14 * 1024 * 1024


def _try_turn_lock() -> bool:
    """One atomic gate for every operation that mutates the Agent."""

    return _TURN.acquire(blocking=False)


# Set while old messages are being summarised after a reply. That is a
# model call made under the turn lock with nothing on screen, and on a
# partly CPU-bound model it can outlast the normal 20-second wait - so
# the next message was bounced with "still finishing" while nothing
# visibly ran. A request that finds the lock held for this waits longer.
_MAINTAINING = threading.Event()
_MAINTENANCE_WAIT_SECONDS = 180


def _acquire_turn() -> bool:
    # A benchmark holds the lock for minutes; waiting would only delay
    # the explanation.
    if benchmark.RUNNER.running:
        return False
    if _TURN.acquire(timeout=_TURN_WAIT_SECONDS):
        return True
    return _MAINTAINING.is_set() and _TURN.acquire(timeout=_MAINTENANCE_WAIT_SECONDS)


def _busy_reply(action: str) -> "ChatResponse":
    # error=True: it is not an answer, and shown as one it got a chime
    # and a redo button - and redo then took back the previous answer.
    if benchmark.RUNNER.running:
        return ChatResponse(
            response=(
                "A benchmark is running, so Athena can't answer until it finishes. "
                "Limits -> Benchmark shows its progress and can stop it."
            ),
            error=True,
        )
    return ChatResponse(
        response=f"Athena is still finishing the previous reply. Give it a moment and {action}.",
        error=True,
    )


def _maintain_memory_when_idle():
    """Compact old history after a response, never over an active turn."""

    if not _try_turn_lock():
        return
    _MAINTAINING.set()
    try:
        maintain = getattr(agent, "maintain_memory", None)
        if callable(maintain):
            maintain()
    finally:
        _MAINTAINING.clear()
        _TURN.release()


def _decode_image(value: str) -> tuple[bytes, str]:
    """Validate a browser image before writing a unique temporary file."""

    payload = str(value or "").split(",", 1)[-1]
    if not payload or len(payload) > _MAX_IMAGE_BASE64_CHARS:
        raise ValueError("The image is empty or larger than 10 MB.")

    try:
        image = base64.b64decode(payload, validate=True)
    except (ValueError, TypeError) as error:
        raise ValueError("The pasted image is not valid base64 data.") from error

    if not image or len(image) > _MAX_IMAGE_BYTES:
        raise ValueError("The image is empty or larger than 10 MB.")

    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        suffix = ".png"
    elif image.startswith(b"\xff\xd8\xff"):
        suffix = ".jpg"
    elif image.startswith(b"RIFF") and image[8:12] == b"WEBP":
        suffix = ".webp"
    else:
        raise ValueError("Please paste a PNG, JPEG, or WebP image.")

    return image, suffix


@app.get("/status")
def status():
    """The stage the agent is currently in.

    Polled by the UI while a reply is in flight so it can show what is
    actually happening instead of a generic spinner.
    """

    # "key" names which step of the pipeline this is, so the flow
    # diagram can light up without matching against the sentence.
    # "tools" is every capability used this turn, in order.
    return {
        "stage": PROGRESS.stage,
        "key": PROGRESS.key,
        "tools": list(PROGRESS.tools),
        "mode": agent.mode,
    }


@app.get("/conversations")
def conversations():
    """Saved conversations, newest first."""

    return {
        "current": agent.state.conversation_id,
        "conversations": agent.store.list(),
    }


@app.post("/conversations/new")
def new_conversation():
    """Start a fresh conversation, leaving the current one saved."""

    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish."}

    try:
        agent.new_conversation()
    finally:
        _TURN.release()

    return {"ok": True}


@app.post("/conversations/{conversation_id}")
def open_conversation(conversation_id: str):
    """Reopen a saved conversation."""

    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish."}

    # Held for the same reason a mode switch is: swapping the history
    # out from under a turn that is still reading it would answer the
    # new question against the old conversation.
    try:
        found = agent.load_conversation(conversation_id)
    finally:
        _TURN.release()

    if not found:
        return {"ok": False, "error": "That conversation is no longer there."}

    return {
        "ok": True,
        "id": agent.state.conversation_id,
        "title": agent.state.title,
        "messages": agent.state.messages,
    }


@app.post("/conversations/{conversation_id}/title")
def rename_conversation(conversation_id: str, request: RenameRequest):
    """Rename a saved conversation.

    Gated like delete. A turn in progress writes the open conversation
    back from its own copy when it finishes, which would put the old
    title straight back.
    """

    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish."}

    try:
        title = agent.store.rename(conversation_id, request.title)

        # The open conversation keeps its title in memory and saves it
        # after every turn, so it has to learn the new one as well.
        if title and agent.state.conversation_id == conversation_id:
            agent.state.title = title

    except ValueError as error:
        return {"ok": False, "error": str(error)}

    finally:
        _TURN.release()

    if title is None:
        return {"ok": False, "error": "That conversation is no longer there."}

    return {"ok": True, "title": title}


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    """Remove a saved conversation."""

    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish."}

    try:
        removed = agent.store.delete(conversation_id)

        # Deleting the open one leaves the window showing a conversation
        # that no longer exists anywhere, so it is closed as well.
        if removed and agent.state.conversation_id == conversation_id:
            agent.new_conversation()
    finally:
        _TURN.release()

    return {"ok": removed}


@app.post("/stop")
def stop():
    """Ask the running reply to give up.

    Returns immediately. The reply stops at its next stage, not at the
    instant this is called: a model call already sent to Ollama runs to
    completion whatever happens here, so what is actually promised is
    that nothing further starts. In practice that is the difference
    between waiting for one more model call and waiting for a web
    search, three planning rounds and a self-check.
    """

    armed = PROGRESS.stop()

    return {"ok": armed, "stage": PROGRESS.stage}


@app.get("/modes")
def modes():
    """The available modes, and which one is active."""

    return {
        "current": agent.mode,
        "detailed": bool(getattr(agent, "detailed_answers", False)),
        "modes": [
            {
                "name": name,
                "label": config["label"],
                "blurb": config["blurb"],
                # Ultra mode's answers come from its composer, not the
                # Ollama gatherer that fills the response slot.
                "model": config.get("composer") or config["response"],
                # Whether this mode lets the user pick short or detailed
                # answers.
                "lengths": bool(config.get("detailed_style")),
            }
            for name, config in MODES.items()
        ],
    }


@app.get("/focuses")
def focuses():
    """The focuses (core/focus.py), and which one is picked."""

    return {
        "current": _focus.resolve(getattr(agent, "focus", None)),
        "focuses": [
            {"name": name, "label": f["label"], "blurb": f["blurb"], "command": f["command"]}
            for name, f in _focus.FOCUSES.items()
        ],
    }


class FocusRequest(BaseModel):
    focus: str


@app.post("/focus")
def set_focus(request: FocusRequest):
    """Pick the focus for the following messages."""

    if request.focus not in _focus.FOCUSES:
        return {"ok": False, "error": f"Unknown focus: {request.focus}",
                "focus": _focus.resolve(getattr(agent, "focus", None))}

    if PROGRESS.busy:
        return {"ok": False, "error": "Wait for the current reply to finish.",
                "focus": _focus.resolve(getattr(agent, "focus", None))}

    agent.focus = request.focus
    return {"ok": True, "focus": agent.focus}


def conversation_markdown(state) -> tuple:
    """(file name, Markdown) for a conversation, as it was said."""

    title = (getattr(state, "title", None) or "Athena conversation").strip()
    lines = [f"# {title}", "", f"_Exported from Athena, {time.strftime('%d %B %Y, %H:%M')}_", ""]
    for message in getattr(state, "messages", None) or []:
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        lines += [f"**{'You' if role == 'user' else 'Athena'}:**", "", str(message.get("content") or ""), ""]
    name = re.sub(r"\s+", "-", re.sub(r"[^\w\- ]+", "", title).strip())[:60] or "athena-conversation"
    return f"{name}.md", "\n".join(lines).rstrip() + "\n"


@app.get("/conversation/export")
def export_conversation():
    """The open conversation as a Markdown file to save."""

    name, text = conversation_markdown(agent.state)
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})


class TranscribeRequest(BaseModel):
    # Base64 of 16 kHz mono 16-bit little-endian samples, recorded by
    # the page itself.
    audio: str


@app.get("/voice")
def voice_status():
    """Whether speaking to Athena works on this install."""

    return {"available": _speech.available()}


@app.post("/transcribe")
def transcribe(request: TranscribeRequest):
    """Turn the microphone's recording into text, on this computer."""

    if not _speech.available():
        return {"ok": False, "error": "Voice input isn't installed. See requirements-voice.txt."}

    try:
        raw = base64.b64decode(request.audio, validate=True)
    except Exception:
        return {"ok": False, "error": "That recording couldn't be read."}

    if len(raw) > _speech.MAX_SECONDS * _speech.SAMPLE_RATE * 2:
        return {"ok": False, "error": f"Recordings can be at most {_speech.MAX_SECONDS} seconds."}

    try:
        result = _speech.transcribe(_speech.pcm16_to_float(raw))
    except Exception as error:
        print(f"[VOICE] transcription failed: {error}")
        return {"ok": False, "error": "Couldn't make out the recording."}

    return {"ok": True, **result}


@app.get("/search-folders")
def search_folders():
    """The folders Files and Find search: the usual ones, and the pick."""

    return {
        "defaults": [{"label": Path(p).name, "path": str(p)} for p in _file_finder.default_roots()],
        "selected": list(getattr(agent, "search_folders", None) or []),
    }


@app.get("/search-folders/suggest")
def suggest_search_folders(q: str = ""):
    """Folders to offer while the user types in "+ Folder".

    A typed path ("C:\\Users\\me\\Col") completes from its parent;
    anything else matches the names of folders up to two levels inside
    the usual ones. Hidden, tool and key-holding folders are never
    offered.
    """

    text = (q or "").strip().strip('"')
    skip = {d.lower() for d in _FilesystemService.SKIP_DIRS} | _FILESYSTEM_SENSITIVE_DIRS

    def usable(folder: Path) -> bool:
        name = folder.name.lower()
        return folder.is_dir() and not name.startswith(".") and name not in skip

    found = []
    try:
        if text and (":" in text or text.startswith(("/", "\\", "~"))):
            typed = Path(text).expanduser()
            parent, stem = (typed, "") if text.endswith(("\\", "/")) else (typed.parent, typed.name.lower())
            if parent.is_dir() and not str(parent).startswith("\\\\"):
                for child in sorted(parent.iterdir(), key=lambda p: p.name.lower()):
                    if child.name.lower().startswith(stem) and usable(child):
                        found.append(str(child))
                    if len(found) >= 12:
                        break
        else:
            needle = text.lower()
            for root in _file_finder.default_roots():
                levels = [[root]]
                for _ in range(2):
                    nxt = []
                    for folder in levels[-1]:
                        try:
                            nxt += [c for c in folder.iterdir() if usable(c)]
                        except OSError:
                            pass
                    levels.append(nxt)
                for folder in levels[1] + levels[2]:
                    if not needle or needle in folder.name.lower():
                        found.append(str(folder))
            found = sorted(found, key=lambda p: (len(Path(p).parts), p.lower()))[:12]
    except OSError:
        pass

    return {"folders": found}


class SearchFoldersRequest(BaseModel):
    folders: list[str]


@app.post("/search-folders")
def set_search_folders(request: SearchFoldersRequest):
    """Confine Files and Find to these folders; an empty list means the
    usual ones. Each must be a folder on this computer, and not one
    that holds keys or tokens."""

    if PROGRESS.busy:
        return {"ok": False, "error": "Wait for the current reply to finish.",
                "selected": list(getattr(agent, "search_folders", None) or [])}

    chosen, refused = [], []
    for raw in request.folders:
        text = (raw or "").strip().strip('"')
        try:
            folder = Path(text).expanduser().resolve(strict=True) if text else None
        except (OSError, RuntimeError):
            folder = None
        if (
            folder is None or not folder.is_dir()
            or text.startswith("\\\\") or text.startswith("//")
            or any(part.lower() in _FILESYSTEM_SENSITIVE_DIRS for part in folder.parts)
        ):
            refused.append(text)
        elif str(folder) not in chosen:
            chosen.append(str(folder))

    if refused:
        return {"ok": False, "error": "Not a folder on this computer: " + ", ".join(refused),
                "selected": list(getattr(agent, "search_folders", None) or [])}

    agent.search_folders = chosen
    return {"ok": True, "selected": chosen}


class FindOpenRequest(BaseModel):
    path: str
    # True opens the folder with the file selected, instead of the file.
    folder: bool = False


def _open_on_desktop(path: str, folder: bool):
    """Open a file in its usual app, or its folder with it selected."""

    if sys.platform == "win32":
        if folder:
            subprocess.Popen(["explorer", "/select,", path])
        else:
            os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path] if folder else ["open", path])
    else:
        subprocess.Popen(["xdg-open", str(Path(path).parent) if folder else path])


@app.post("/find/open")
def find_open(request: FindOpenRequest):
    """Open the file Find is offering, so the user can check it is the
    right one without copying the path.

    Only the file currently offered can be opened - never an arbitrary
    path - and only on this computer's own desktop.
    """

    search = getattr(getattr(agent, "state", None), "find", None) or {}
    allowed = {search.get("offered")} | set(search.get("listed") or [])
    offered = request.path if request.path in allowed - {None} else None

    if not offered or not Path(offered).is_file():
        return {"ok": False, "error": "That file is no longer being offered."}

    # Opening a program, script or shortcut would run it: a download
    # named fee_receipt.exe must not start from a click on a search
    # result. Those can only be shown in their folder.
    if not request.folder and _file_finder.kind_of(offered) not in ("document", "image"):
        return {"ok": False, "error": "Only documents and images open from here; "
                                      "use Show in folder for this one."}

    try:
        _open_on_desktop(offered, request.folder)
    except Exception as error:
        print(f"[FIND] could not open {offered}: {error}")
        return {"ok": False, "error": "Couldn't open it."}

    return {"ok": True}


@app.get("/find/preview")
def find_preview(path: str):
    """The image Find is offering, for its card.

    Only the file currently offered is served, and only an image: this
    must not become a way to read any file on the machine.
    """

    search = getattr(getattr(agent, "state", None), "find", None) or {}
    offered = search.get("offered")

    if not offered or path != offered or Path(offered).suffix.lower() not in _file_finder.IMAGES:
        return PlainTextResponse("Not available.", status_code=404)

    try:
        return FileResponse(offered)
    except Exception:
        return PlainTextResponse("Not available.", status_code=404)


class AnswerLengthRequest(BaseModel):
    detailed: bool


@app.post("/answer-length")
def set_answer_length(request: AnswerLengthRequest):
    """Short or detailed answers, for modes that offer the choice.

    Takes effect from the next model call, so it is refused while a
    reply is running: half an answer written each way helps no one.
    """

    if PROGRESS.busy:
        return {"ok": False, "error": "Wait for the current reply to finish.",
                "detailed": agent.detailed_answers}

    agent.detailed_answers = request.detailed
    return {"ok": True, "detailed": agent.detailed_answers}


def _mode_models(mode) -> set:
    """The Ollama models a mode uses."""

    config = MODES.get(mode) or {}
    return {config[role] for role in ("planner", "response", "vision", "code") if config.get(role)}


def _mode_floors(mode=None) -> dict:
    """Minimum caps for a mode's Ollama models (the current mode's by
    default) on this machine."""

    if mode is not None:
        names = _mode_models(mode)
    else:
        names = agent.models_in_use() if hasattr(agent, "models_in_use") else set()
    sizes = [model_size_gb(name) for name in names]

    return resource_limits.minimums(resource_limits.hardware(), sizes)


def _limits_report() -> dict:
    composer = getattr(agent, "composer_model", None)

    return {
        "ok": True,
        "limits": resource_limits.load(),
        "hardware": resource_limits.hardware(),
        # The lowest each slider may go for the mode in use. The GPU
        # floor rises with the mode's largest model.
        "minimums": _mode_floors(),
        "mode": getattr(agent, "mode", None),
        # Anything the last writer start could not apply - a flag this
        # llama.cpp build lacks, or a RAM cap Windows refused.
        "notes": list(getattr(composer, "limit_notes", []) or []),
    }


# ----------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------

class BenchmarkRequest(BaseModel):
    include_writer: bool = False


class ApplyRequest(BaseModel):
    apply: bool = True
    # What the Limits panel shows, saved or not; the starting point for
    # Apply and Undo so neither throws away a change on screen.
    limits: LimitsRequest | None = None


# The sliders Apply may move. Low priority is the user's alone.
_APPLIED_SLIDERS = ("vram_gb", "cpu_threads", "cpu_cores", "ram_gb")


def _benchmark_models() -> list:
    """Every installed Ollama model that one of the modes uses."""

    wanted = {
        config[role] for config in MODES.values()
        for role in ("planner", "response", "vision", "code") if config.get(role)
    }

    try:
        from models.ollama_model import _CLIENT
        installed = set()
        for model in _CLIENT.list().get("models") or []:
            name = model.get("model") or ""
            installed.add(name)
            if name.endswith(":latest"):
                installed.add(name[: -len(":latest")])
    except Exception:
        return sorted(wanted)

    return sorted(name for name in wanted if name in installed)


def _ultra_writer():
    if "ultra" not in MODES or not ULTRA_MODEL_PATH:
        return None
    return {"exe": ULTRA_SERVER_EXE, "model_path": ULTRA_MODEL_PATH, "label": ULTRA_MODEL_LABEL}


def _recommended() -> dict:
    """{model: recommended settings} from the last benchmark: Ultra's
    writer only. Models measured on their own by earlier versions are
    ignored; how a model runs alone says little about an answer."""

    results = benchmark.load_results().get("models") or {}
    return {
        name: data["recommended"]
        for name, data in results.items()
        if isinstance(data, dict) and data.get("recommended") and data.get("kind") == "llama.cpp"
    }


def _recommendation() -> dict:
    """Everything the last benchmark recommends, in the shape tuning
    stores: per-model settings (Ultra) and per-mode settings."""

    modes = {}
    for mode, data in (benchmark.load_results().get("modes") or {}).items():
        rec = (data or {}).get("recommended") or {}
        if not rec:
            continue
        modes[mode] = {
            "models": list(data.get("models") or []),
            "threads": rec.get("threads"),
            "gpu_layers": ({data["main"]: rec["gpu_layers"]}
                           if rec.get("gpu_layers") is not None and data.get("main") else {}),
            "vram_gb": rec.get("vram_gb"),
            "cores": rec.get("cores"),
            "ram_gb": rec.get("ram_gb"),
        }
    return {"models": _recommended(), "modes": modes}


def _main_model(mode) -> str:
    return (MODES.get(mode) or {}).get("response")


def _benchmark_report() -> dict:
    recommendation = _recommendation()
    found = bool(recommendation["models"] or recommendation["modes"])
    try:
        slider_values = _applied_limits(recommendation, _mode_floors()) if found else {}
    except Exception as error:
        print(f"[BENCHMARK] could not work out the slider values: {error}")
        slider_values = {}

    return {
        "ok": True,
        **benchmark.RUNNER.state,
        "results": benchmark.load_results(),
        "applied": tuning.load_all(),
        # The panel shows Undo only while both of these are in use:
        # every mode's and model's settings, and these slider values.
        "tuning_matches": found and tuning.load_all() == recommendation,
        "recommended_limits": slider_values,
        "writer": (_ultra_writer() or {}).get("label"),
        "models": _benchmark_models(),
        # Results are shown per mode: the model that writes its answers,
        # and for Ultra the 235B writer beside its gatherer.
        "modes": [
            {"name": name, "label": config["label"], "model": config["response"],
             "writer": config.get("composer")}
            for name, config in MODES.items()
        ],
    }


@app.get("/benchmark")
def get_benchmark():
    """Progress of a running benchmark, and the last results."""

    return _benchmark_report()


@app.post("/benchmark")
def start_benchmark(request: BenchmarkRequest):
    """Measure Fast, Balanced and Max through Athena, and optionally
    Ultra's writer. Ultra's answers take too long to measure step by
    step, so nothing else of Ultra is measured.

    Holds the turn lock for the whole run: a reply running at the same
    time would compete for the GPU and spoil both.
    """

    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish."}

    if PROGRESS.busy:
        _TURN.release()
        return {"ok": False, "error": "Wait for the current reply to finish."}

    from models.ollama_model import NUM_CTX
    from ollama import Client

    def base_options(model):
        # Neither the user's caps nor an applied result: every resource
        # starts at the most this machine has and is stepped down per run.
        return {"num_ctx": NUM_CTX}

    def before_writer():
        # The writer needs the GPU and RAM to itself.
        for name in getattr(agent, "models_in_use", lambda: set())():
            try:
                subprocess.run(["ollama", "stop", name], check=False)
            except Exception:
                pass
        composer = getattr(agent, "composer_model", None)
        if composer is not None:
            composer.stop()

    import models.ollama_model as ollama_model
    from services.conversation_store import ConversationStore

    # A separate Athena per mode, with a throwaway conversation store, so
    # the benchmark's answers never reach the user's conversation.
    mode_env = {
        "make_agent": lambda mode: Agent(mode, store=ConversationStore(
            Path(tempfile.mkdtemp(prefix="athena-bench-")))),
        "main_model": _main_model,
        "models": _mode_models,
        "profile": lambda model: _gpu_profile(model) or _model_layout(model),
        "floors": _mode_floors,
        "start_turn": PROGRESS.start_turn,
        "set_auto_layers": lambda on: setattr(ollama_model, "AUTO_GPU_LAYERS", on),
        "on_fresh": lambda: ollama_model._AVAILABLE.update(at=0.0),
        "observers": ollama_model.CALL_OBSERVERS,
        "labels": {name: config["label"] for name, config in MODES.items()},
    }
    modes = [m for m in ("fast", "balanced", "max") if m in MODES]

    def release():
        # The benchmark's own Athenas set the active mode as they ran.
        tuning.set_active_mode(getattr(agent, "mode", None))
        _TURN.release()

    started = benchmark.RUNNER.start(
        models=[],
        modes=modes,
        mode_env=mode_env,
        hardware=resource_limits.hardware(),
        include_writer=request.include_writer,
        writer=_ultra_writer(),
        ollama_client=Client(timeout=900),
        base_options=base_options,
        before_writer=before_writer,
        release=release,
        layout=lambda model: _gpu_profile(model) or _model_layout(model),
    )

    if not started:
        _TURN.release()
        return {"ok": False, "error": "A benchmark is already running."}

    return _benchmark_report()


@app.post("/benchmark/stop")
def stop_benchmark():
    benchmark.RUNNER.stop()
    return _benchmark_report()


def _applied_limits(recommended: dict, floors: dict, mode=None) -> dict:
    # Either a full recommendation ({"models", "modes"}) or models alone.
    if not ("models" in recommended and "modes" in recommended):
        recommended = {"models": recommended, "modes": {}}

    mode = mode or getattr(agent, "mode", None)
    entry = recommended["modes"].get(mode)
    if entry:
        return _mode_caps(entry, floors)
    return _model_caps(recommended["models"], floors, mode)


def _mode_caps(entry: dict, floors: dict) -> dict:
    """Slider values for a mode measured as a whole."""

    hw = resource_limits.hardware()
    caps = {}
    if entry.get("threads"):
        caps["cpu_threads"] = max(entry["threads"], floors["cpu_threads"])
    if entry.get("vram_gb") and hw.get("vram_gb"):
        # Up to the slider's half-gigabyte step, and at most the whole
        # card, which still lets the mode's tuned layers all load.
        vram = min(math.ceil(entry["vram_gb"] * 2) / 2, hw["vram_gb"])
        caps["vram_gb"] = max(vram, floors["vram_gb"])
    if entry.get("cores"):
        caps["cpu_cores"] = max(entry["cores"], caps.get("cpu_threads", 0), floors["cpu_cores"])
    if entry.get("ram_gb"):
        caps["ram_gb"] = max(entry["ram_gb"], floors["ram_gb"])
    return caps


def _model_caps(recommended: dict, floors: dict, mode=None) -> dict:
    """Slider values that match the applied settings for a mode (the
    current one by default).

    Each cap is the most any of the mode's models was tuned to, so each
    still gets its own value: threads from all of them, GPU memory from
    the layers each Ollama model keeps on the GPU, cores and RAM from
    Ultra's writer. A model that needs the whole GPU leaves that slider
    alone. Other modes' models don't count: Ultra's 6 threads are no
    reason for Balanced's slider to read 6.
    """

    mode = mode or getattr(agent, "mode", None)
    if mode in MODES:
        keep = _mode_models(mode) | {MODES[mode].get("composer")}
        recommended = {name: rec for name, rec in recommended.items() if name in keep}

    hw = resource_limits.hardware()
    writer_label = (_ultra_writer() or {}).get("label")
    ollama = {name: rec for name, rec in recommended.items() if name != writer_label}
    caps = {}

    def most(values):
        # A model with no recommendation for a limit needs all of it, and
        # then no cap is set at all.
        return max(values) if values and all(v is not None for v in values) else None

    threads = [r["threads"] for r in recommended.values() if r.get("threads")]
    if threads:
        caps["cpu_threads"] = max(max(threads), floors["cpu_threads"])

    vram = most([rec.get("vram_gb") for rec in ollama.values()])
    if vram is not None:
        # Up to the slider's half-gigabyte step, so the slider can show it.
        vram = math.ceil(vram * 2) / 2
    if vram is not None and hw.get("vram_gb") and vram < hw["vram_gb"]:
        caps["vram_gb"] = max(vram, floors["vram_gb"])

    cores = most([rec.get("cores") for rec in recommended.values()])
    if cores is not None:
        # Threads are kept within the cores, so the cores cap is never
        # below the threads cap.
        caps["cpu_cores"] = max(cores, caps.get("cpu_threads", 0), floors["cpu_cores"])

    ram = most([rec.get("ram_gb") for rec in recommended.values()])
    if ram is not None:
        caps["ram_gb"] = max(ram, floors["ram_gb"])

    return caps


def _follow_mode(old: str, new: str):
    """Move the sliders to the new mode's recommended values.

    Only while the recommendation is applied and the sliders still sit
    at the old mode's values; a slider the user has moved since is left
    where they put it. Runs before the switch, so the new mode's models
    load with their own settings.
    """

    recommended = _recommendation()
    if not (recommended["models"] or recommended["modes"]) or tuning.load_all() != recommended:
        return

    current = resource_limits.load()
    old_caps = _applied_limits(recommended, _mode_floors(old), old)
    if any(current.get(k) != v for k, v in old_caps.items()):
        return

    floors = _mode_floors(new)
    new_caps = _applied_limits(recommended, floors, new)

    # A slider this mode doesn't set goes back to the user's own value;
    # one it sets for the first time is remembered for Undo.
    previous = {k: v for k, v in (tuning.previous_limits() or {}).items() if k in _APPLIED_SLIDERS}
    for key in new_caps:
        previous.setdefault(key, current.get(key))
    restored = {k: previous[k] for k in old_caps if k not in new_caps and k in previous}

    try:
        resource_limits.save({**current, **restored, **new_caps}, floors=floors)
    except ValueError as error:
        print(f"[BENCHMARK] could not move the sliders for {new}: {error}")
        return
    tuning.save(recommended["models"], previous_limits=previous, modes=recommended["modes"])


@app.post("/benchmark/apply")
def apply_benchmark(request: ApplyRequest):
    """Use (or stop using) the benchmark's recommended settings."""

    floors = _mode_floors()

    current = resource_limits.load()
    if request.limits is not None:
        try:
            current = resource_limits.validate(request.limits.model_dump(), floors=floors)
        except ValueError as error:
            print(f"[BENCHMARK] ignoring the panel's limits: {error}")

    # Only the sliders Apply moved, as they were before the first Apply.
    previous = tuning.previous_limits() if (tuning.load() or tuning.load_modes()) else None
    previous = {k: v for k, v in (previous or {}).items() if k in _APPLIED_SLIDERS}

    before = _effective_options()

    if request.apply:
        recommended = _recommendation()
        caps = _applied_limits(recommended, floors)
        # Applying again keeps the values from before the first Apply.
        previous = {**{k: current[k] for k in caps}, **previous}
        tuning.save(recommended["models"], previous_limits=previous, modes=recommended["modes"])
        target = {**current, **caps}
    else:
        tuning.clear()
        target = {**current, **previous}

    try:
        resource_limits.save(target, floors=floors)
    except ValueError as error:
        print(f"[BENCHMARK] could not set the sliders: {error}")

    runner_limits.apply(resource_limits.load())
    return {**_benchmark_report(), "limits_report": _limits_report(),
            "reloading": _reload_changed(before)}


@app.get("/limits")
def get_limits():
    """The user's resource caps and what this machine has."""

    return _limits_report()


@app.post("/limits")
def set_limits(request: LimitsRequest):
    """Save new caps.

    Not gated on the turn lock: nothing here touches the conversation.
    The caps reach each engine the next time it loads a model; the RAM
    cap is also applied at once to a writer that is running, which is
    the case where the user most wants their memory back.
    """

    # The benchmark sets its own caps for each step; a save now would
    # change the step being measured and be overwritten when it ends.
    if benchmark.RUNNER.running:
        return {"ok": False, "error": "Wait for the benchmark to finish."}

    before = _effective_options()

    try:
        limits = resource_limits.save(request.model_dump(), floors=_mode_floors())
    except ValueError as error:
        return {"ok": False, "error": str(error)}

    composer = getattr(agent, "composer_model", None)

    if composer is not None and composer.running:
        composer.apply_ram_cap(limits["ram_gb"])

    runner_limits.apply(limits)
    return {**_limits_report(), "reloading": _reload_changed(before)}


def _effective_options() -> dict:
    """{model: the Ollama options its caps and tuning give} for the
    models the current mode uses."""

    from models.ollama_model import _limit_options

    try:
        names = agent.models_in_use() if hasattr(agent, "models_in_use") else set()
        return {name: _limit_options(name) for name in names}
    except Exception as error:
        print(f"[LIMITS] could not read model options: {error}")
        return {}


def _reload_changed(before: dict) -> list:
    """Reload, in the background, each loaded model whose options changed.

    Without this a loaded model keeps its old settings until Ollama next
    loads it, which with keep_alive -1 can be never. Skipped while a
    reply is running; that reply's next call reloads it anyway, since
    Ollama restarts a model whose options differ. Returns the names.
    """

    from models.ollama_model import _CLIENT, OllamaModel

    after = _effective_options()
    changed = [name for name in after if after[name] != before.get(name)]
    if not changed:
        return []

    try:
        loaded = {m.get("model") or m.get("name") for m in _CLIENT.ps().get("models") or []}
    except Exception:
        return []

    names = [n for n in changed if n in loaded or f"{n}:latest" in loaded]
    if not names:
        return []

    models = {m.model_name: m for m in vars(agent).values() if isinstance(m, OllamaModel)}

    def reload():
        if not _TURN.acquire(blocking=False):
            return
        try:
            for name in names:
                print(f"[LIMITS] reloading {name} with {after[name]}")
                _CLIENT.generate(model=name, keep_alive=0)
                for _ in range(30):
                    running = {m.get("model") or m.get("name")
                               for m in _CLIENT.ps().get("models") or []}
                    if name not in running and f"{name}:latest" not in running:
                        break
                    time.sleep(0.5)
                if name in models:
                    models[name].complete("You are a test.", "ping", num_predict=1)
        except Exception as error:
            print(f"[LIMITS] reload failed: {error}")
        finally:
            _TURN.release()

    threading.Thread(target=reload, daemon=True).start()
    return names


def _restore_limits(limits: dict, previous):
    """Put the sliders back as they were before a failed mode switch."""

    try:
        resource_limits.save(limits, floors=_mode_floors())
        if tuning.load():
            tuning.save(tuning.load(), previous_limits=previous)
    except Exception as error:
        print(f"[LIMITS] could not restore the limits: {error}")


@app.post("/mode")
def set_mode(request: ModeRequest):
    """Switch modes, which swaps the loaded model.

    Slow on purpose: the outgoing model is unloaded and the incoming
    one loaded cold, because both will not fit in this card at once.
    The UI shows this as a stage rather than appearing to hang.
    """

    # A retired name is followed to whatever replaced it, so a browser
    # holding "study" from before it became Max gets Max rather than
    # being told its own saved choice does not exist.
    #
    # Anything else is refused. resolve_mode() falls back to the
    # default, which is right for reading a config but wrong here: a
    # typo would switch modes, report success, and leave the caller
    # believing it got the mode it asked for.
    # Refused while a reply is in flight. Switching unloads the model
    # that is mid-answer, so the running turn would fail on its next
    # call - and the interface disables the picker anyway, which means
    # anything reaching here is a stale tab or a direct request, not a
    # user who needs the courtesy of being obeyed.
    if not _try_turn_lock():
        return {"ok": False, "error": "Wait for the current reply to finish.",
                "mode": agent.mode}

    try:
        if PROGRESS.busy:
            return {
                "ok": False,
                "error": "Wait for the current reply to finish.",
                "mode": agent.mode,
            }

        if request.mode not in MODES and request.mode not in RETIRED_MODES:
            return {"ok": False, "error": f"Unknown mode: {request.mode}",
                    "mode": agent.mode}

        wanted = resolve_mode(request.mode)

        if wanted == agent.mode:
            return {"ok": True, "mode": agent.mode, "seconds": 0.0}

        started = time.perf_counter()
        PROGRESS.set(f"Switching to {MODES[wanted]['label']}")

        saved_limits = resource_limits.load()
        saved_previous = tuning.previous_limits()
        try:
            _follow_mode(agent.mode, wanted)
        except Exception as error:
            print(f"[BENCHMARK] could not move the sliders: {error}")

        try:
            agent.set_mode(wanted)
            tuning.set_active_mode(getattr(agent, "mode", None))

        except ModelResourceError as error:
            print(f"[ERROR] mode switch failed: {error}")
            _restore_limits(saved_limits, saved_previous)
            return {"ok": False, "error": str(error), "mode": agent.mode}

        except Exception:
            print("[ERROR] mode switch failed:")
            traceback.print_exc()
            _restore_limits(saved_limits, saved_previous)
            return {"ok": False, "error": "That mode couldn't be loaded.",
                    "mode": agent.mode}

        finally:
            PROGRESS.clear()

        return {
            "ok": True,
            "mode": agent.mode,
            "seconds": round(time.perf_counter() - started, 2),
        }
    finally:
        _TURN.release()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, background_tasks: BackgroundTasks):

    if not _acquire_turn():
        return _busy_reply("send that again")

    try:
        # Remembered so a redo of this turn can send the image again.
        _LAST_IMAGE.update(
            conversation=getattr(getattr(agent, "state", None), "conversation_id", None),
            image=request.image,
        )
        return _answer(request, background_tasks)

    finally:
        _TURN.release()


# The image sent with the latest message, for redoing that turn: images
# are not kept in the conversation history.
_LAST_IMAGE = {"conversation": None, "image": None}


@app.post("/retry", response_model=ChatResponse)
def retry(background_tasks: BackgroundTasks):
    """Answer the last question again, forgetting the first attempt.

    The first attempt is deleted rather than kept alongside the new
    one. A wrong answer left in the history is quoted back to the model
    every following turn as something already settled, and it builds on
    it - so "try that again" has to mean the earlier try is gone.
    """

    if not _acquire_turn():
        return _busy_reply("try again")

    try:
        # Taking the turn back edits the live conversation. If the new
        # attempt is stopped or fails it is never saved - and the old
        # exchange was already gone, so a stopped redo lost it for good.
        saved = copy.deepcopy(getattr(agent, "state", None))
        conversation = getattr(saved, "conversation_id", None)

        message = agent.take_back_last_turn()

        if not message:
            return ChatResponse(response="There's nothing to redo yet.")

        image = (
            _LAST_IMAGE["image"]
            if _LAST_IMAGE["conversation"] == conversation else None
        )

        reply = _answer(ChatRequest(message=message, image=image), background_tasks)

        if (reply.stopped or reply.error) and saved is not None:
            agent.state = saved

        return reply

    finally:
        _TURN.release()


class EditRequest(BaseModel):
    message: str


@app.post("/edit", response_model=ChatResponse)
def edit_last(request: EditRequest, background_tasks: BackgroundTasks):
    """Replace the last question with an edited one and answer that.

    Like /retry, the old question and its answer are taken out of the
    conversation entirely, so the model never sees the version the user
    corrected. If the new answer is stopped or fails, the conversation
    is put back as it was.
    """

    text = (request.message or "").strip()
    if not text:
        return ChatResponse(response="The edited message is empty.", error=True)

    if not _acquire_turn():
        return _busy_reply("edit that")

    try:
        saved = copy.deepcopy(getattr(agent, "state", None))

        if not agent.take_back_last_turn():
            return ChatResponse(response="There's nothing to edit yet.", error=True)

        reply = _answer(ChatRequest(message=text), background_tasks)

        if (reply.stopped or reply.error) and saved is not None:
            agent.state = saved

        return reply

    finally:
        _TURN.release()


def _answer(
    request: ChatRequest,
    background_tasks: BackgroundTasks | None = None,
) -> ChatResponse:

    image_path = None

    USAGE.reset()
    PROGRESS.start_turn()
    started = time.perf_counter()

    try:

        if request.image:

            try:
                image_bytes, suffix = _decode_image(request.image)
            except ValueError as error:
                return ChatResponse(
                    response=str(error),
                    error=True,
                    seconds=round(time.perf_counter() - started, 2),
                )

            with tempfile.NamedTemporaryFile(
                prefix="athena_upload_", suffix=suffix, delete=False
            ) as temporary:
                temporary.write(image_bytes)
                image_path = temporary.name

        answer = agent.respond(request.message, image_path=image_path)

        if background_tasks is not None:
            background_tasks.add_task(_maintain_memory_when_idle)

        return ChatResponse(
            response=answer,
            seconds=round(time.perf_counter() - started, 2),
            tokens=USAGE.total,
            prompt_tokens=USAGE.prompt_tokens,
            output_tokens=USAGE.output_tokens,
            model_calls=USAGE.calls,
            computed_tokens=USAGE.computed,
            read_tokens=USAGE.prompt_read,
            cached_tokens=USAGE.cached_tokens,
            sources=list(
                getattr(getattr(agent, "state", None), "last_sources", []) or []
            ),
            find=getattr(agent, "last_find_card", None),
            approval=getattr(agent, "last_code_card", None),
        )

    except Stopped:

        # Not an error - the user asked for this. Reported as a normal
        # reply so the tokens already spent are still counted, and so
        # the interface has something to put in the transcript rather
        # than an empty turn.
        print("[STOP] reply stopped by the user")

        return ChatResponse(
            response="Stopped.",
            stopped=True,
            seconds=round(time.perf_counter() - started, 2),
            tokens=USAGE.total,
            prompt_tokens=USAGE.prompt_tokens,
            output_tokens=USAGE.output_tokens,
            model_calls=USAGE.calls,
            computed_tokens=USAGE.computed,
            read_tokens=USAGE.prompt_read,
            cached_tokens=USAGE.cached_tokens,
        )

    except Exception as error:

        # The traceback stays local - it can contain absolute paths and
        # extracted document text, neither of which belongs in an HTTP
        # response. The user gets a stable message instead of a 500
        # that the UI would fail to parse as JSON - or, when a model ran
        # out of memory or time, a message saying so and what to change,
        # which is written to be shown and carries nothing private.
        print("[ERROR] /chat failed:\n" + traceback.format_exc())

        return ChatResponse(
            response=(
                str(error) if isinstance(error, ModelResourceError) else
                "Something went wrong while handling that. "
                "The details were logged locally - please try again."
            ),
            error=True,
            seconds=round(time.perf_counter() - started, 2),
            tokens=USAGE.total,
            prompt_tokens=USAGE.prompt_tokens,
            output_tokens=USAGE.output_tokens,
            model_calls=USAGE.calls,
            computed_tokens=USAGE.computed,
            read_tokens=USAGE.prompt_read,
            cached_tokens=USAGE.cached_tokens,
        )

    finally:

        if image_path:
            try:
                Path(image_path).unlink(missing_ok=True)
            except OSError as error:
                print(f"[UPLOAD] could not remove temporary image: {error}")

        # Always clear the stage, or the UI would keep showing the
        # last thing the agent was doing after the reply arrives.
        PROGRESS.clear()


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the page, never from the browser's cache.

    The file is read fresh on every request so an edit shows up on a
    refresh without restarting Athena - but that is pointless if the
    browser answers the refresh from its own cache instead of asking,
    which is exactly what it was doing. These headers make it ask.
    """

    # Static files are versioned by modification time. The template's
    # hand-written "?v=2" had not changed since the first release, so a
    # fresh page could run a stale cached athena.js.
    def versioned(match):
        file = STATIC_DIR / match.group(1)
        try:
            return f"/static/{match.group(1)}?v={int(file.stat().st_mtime)}"
        except OSError:
            return match.group(0)

    html = re.sub(
        r"/static/([\w.-]+\.(?:js|css))(?:\?v=\w+)?",
        versioned,
        TEMPLATE_PATH.read_text(encoding="utf-8"),
    )

    return HTMLResponse(
        html,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )
