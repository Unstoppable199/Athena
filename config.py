"""Small, environment-overridable settings for Athena.

Defaults preserve the current local setup. A cloned repository can override
them in ``.env`` without editing source files; ``.env`` itself is ignored by
Git so machine-specific paths and preferences are not published.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _integer(name: str, default: int) -> int:
    """Read a positive integer, falling back safely on invalid input."""

    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default

    return value if value > 0 else default


# Local web server. Keeping the loopback default is part of Athena's privacy
# boundary; changing it exposes the unauthenticated interface to a network.
ATHENA_HOST = os.environ.get("ATHENA_HOST", "127.0.0.1")
ATHENA_PORT = _integer("ATHENA_PORT", 8000)

# Files created by Athena. The default keeps the existing project layout;
# ATHENA_DATA_DIR lets a packaged installation place mutable data elsewhere.
DATA_DIR = Path(os.environ.get("ATHENA_DATA_DIR", PROJECT_ROOT)).expanduser()
CONVERSATION_DIR = DATA_DIR / "conversations"
WORKSPACE_DIR = DATA_DIR / "workspace"

MAX_FILE_SIZE = _integer("ATHENA_MAX_FILE_SIZE", 10 * 1024 * 1024)
OLLAMA_TIMEOUT_SECONDS = _integer("ATHENA_OLLAMA_TIMEOUT_SECONDS", 180)

# Output ceilings keep a malformed or looping local generation from occupying
# the interface until the HTTP timeout. These are deliberately generous: 1,536
# model tokens is roughly a thousand words, while generated programs get a
# much larger allowance because a presentation builder can legitimately be
# long. They are safety ceilings, not target answer lengths.
RESPONSE_MAX_TOKENS = _integer("ATHENA_RESPONSE_MAX_TOKENS", 1536)
PLANNER_MAX_TOKENS = _integer("ATHENA_PLANNER_MAX_TOKENS", 1024)
ROUTER_MAX_TOKENS = _integer("ATHENA_ROUTER_MAX_TOKENS", 64)
CODE_MAX_TOKENS = _integer("ATHENA_CODE_MAX_TOKENS", 4096)
# Repairing generated code is paid only when a script actually fails. Two
# attempts are enough to recover from a bad first rewrite without allowing a
# broken generator to loop indefinitely.
CODE_REPAIR_ATTEMPTS = _integer("ATHENA_CODE_REPAIR_ATTEMPTS", 2)

# Model names are configurable because Ollama tags and available hardware vary.
BALANCED_MODEL = os.environ.get("ATHENA_BALANCED_MODEL", "gemma3:12b")
FAST_MODEL = os.environ.get("ATHENA_FAST_MODEL", "qwen3:8b")
FAST_VISION_MODEL = os.environ.get("ATHENA_FAST_VISION_MODEL", "gemma3:4b")
EMBED_MODEL = os.environ.get("ATHENA_EMBED_MODEL", "nomic-embed-text")

# Find (core/find_mode.py) always uses this small model, whatever mode
# is selected: it reads images, and the search needs no large model.
FIND_MODEL = os.environ.get("ATHENA_FIND_MODEL", FAST_VISION_MODEL)

# Speech to text for the chat's microphone (services/speech.py), run
# locally with faster-whisper. "small" is accurate enough for questions;
# "base" is faster, "medium" more accurate. The CPU keeps the GPU free.
WHISPER_MODEL = os.environ.get("ATHENA_WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("ATHENA_WHISPER_DEVICE", "cpu")

# Ultra mode: a mid-size Ollama model gathers evidence with tools, then a
# very large GGUF model served by llama.cpp writes the answer. The large
# model is far bigger than RAM, so llama.cpp memory-maps it and pages
# expert weights in from the SSD as each token needs them. The mode only
# appears when ULTRA_MODEL_PATH points at the model's first GGUF shard.
ULTRA_GATHER_MODEL = os.environ.get("ATHENA_ULTRA_GATHER_MODEL", "gpt-oss:20b")
ULTRA_SERVER_EXE = os.environ.get("ATHENA_ULTRA_SERVER_EXE", "llama-server")
ULTRA_MODEL_PATH = os.environ.get("ATHENA_ULTRA_MODEL_PATH", "")
ULTRA_MODEL_LABEL = os.environ.get("ATHENA_ULTRA_MODEL_LABEL", "Qwen3-235B-A22B")
ULTRA_SERVER_PORT = _integer("ATHENA_ULTRA_SERVER_PORT", 8081)
# Starting values for an 8 GB card: every expert tensor left on the CPU
# side where mmap streams it from disk, everything else on the GPU as
# far as llama.cpp's automatic fitting allows. -ngl is deliberately not
# pinned here: the resource limiter caps VRAM through --fit, which only
# adjusts arguments that were left unset. A quantised KV cache keeps the
# context inside the card.
ULTRA_SERVER_ARGS = os.environ.get(
    "ATHENA_ULTRA_SERVER_ARGS",
    "-ot exps=CPU -c 12288 -b 2048 -ub 2048 "
    "--cache-type-k q8_0 --cache-type-v q8_0",
)
# Hours, not minutes: one answer can legitimately take this long.
ULTRA_TIMEOUT_SECONDS = _integer("ATHENA_ULTRA_TIMEOUT_SECONDS", 4 * 60 * 60)
ULTRA_GATHER_STEPS = _integer("ATHENA_ULTRA_GATHER_STEPS", 6)
# How many times the writer may send the gatherer back for more.
ULTRA_MORE_ROUNDS = _integer("ATHENA_ULTRA_MORE_ROUNDS", 2)


def _optional_number(name: str):
    """A positive number from the environment, or None for "no cap"."""

    try:
        value = float(os.environ[name])
    except (KeyError, ValueError):
        return None

    return value if value > 0 else None


# Starting values for the resource limiter. Caps chosen in the
# interface are saved to the workspace and take precedence over these.
LIMIT_DEFAULTS = {
    "vram_gb": _optional_number("ATHENA_LIMIT_VRAM_GB"),
    "cpu_threads": _optional_number("ATHENA_LIMIT_CPU_THREADS"),
    "cpu_cores": _optional_number("ATHENA_LIMIT_CPU_CORES"),
    "ram_gb": _optional_number("ATHENA_LIMIT_RAM_GB"),
}
