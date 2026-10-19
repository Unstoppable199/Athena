"""
User caps on how much of the machine Athena's models may use.

Running a 235B model on a desktop takes over the machine: the GPU fills
up, every core is busy, and the operating system's file cache swells
with model weights. The limiter lets the user decide how much of each
Athena may have, and translates those caps into the controls each
engine actually understands:

    GPU memory   llama.cpp: --fit with a margin that leaves the rest free
                 Ollama:    num_gpu, the number of layers kept in VRAM
    CPU          llama.cpp: thread count, core pinning, priority
                 Ollama:    num_thread
    RAM          llama.cpp: a hard Windows working-set cap on the server
                 process. The model is memory-mapped, so its weights
                 count against the working set as they are paged in; the
                 cap forces older pages out instead of letting the file
                 cache grow. Less RAM means more re-reading from the SSD.

How the writer's work is divided depends on the phase:

    Writing (one token at a time)   split compute. Attention and shared
        tensors run on the GPU from VRAM; experts run on the CPU from
        RAM; only the small activations between layers cross PCIe. For
        a single token the CPU reading its own RAM beats shipping the
        same weights over PCIe to a faster GPU.

    Reading the prompt (thousands of tokens per batch)   with
        stream_prefill on, llama.cpp's op offload streams CPU-side
        expert weights to the GPU and computes them there. One copy now
        serves a whole batch of tokens, so the GPU's speed wins. llama.cpp
        only does this for large batches, never while writing.

stream_prefill off keeps every weight with the processor that holds it
in both phases (--no-op-offload). Ollama always splits by layer:
num_gpu decides which layers live on the GPU, and each layer is
computed wherever it lives.

Caps are saved to the workspace and apply the next time a model loads;
the RAM cap is also applied straight away to a writer that is running.
"""

import ctypes
import json
import os
import re
import subprocess
import sys
from functools import lru_cache

from config import LIMIT_DEFAULTS, WORKSPACE_DIR


LIMITS_FILE = WORKSPACE_DIR / "resource_limits.json"

DEFAULTS = {
    "vram_gb": None,
    "cpu_threads": None,
    "cpu_cores": None,
    "ram_gb": None,
    "low_priority": False,
    # Stream CPU-side weights to the GPU while reading the prompt.
    "stream_prefill": True,
}

# Below this the writer's own buffers no longer fit and it thrashes.
MIN_RAM_GB = 2.0
MIN_VRAM_GB = 1.0

_current = None


# ----------------------------------------------------------------
# Hardware
# ----------------------------------------------------------------

def _total_ram_gb():
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)

        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / 1024 ** 3, 1)

        return None

    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _nvidia_smi(query: str):
    """First GPU's answer to an nvidia-smi query, or None without one."""

    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    line = output.strip().splitlines()[0] if output.strip() else ""
    return [part.strip() for part in line.split(",")] if line else None


@lru_cache(maxsize=1)
def hardware() -> dict:
    """What this machine has, for the interface and for validation."""

    gpu = _nvidia_smi("name,memory.total")

    return {
        "cpu_threads": os.cpu_count() or 1,
        "ram_gb": _total_ram_gb(),
        "gpu": gpu[0] if gpu else None,
        "vram_gb": round(float(gpu[1]) / 1024, 1) if gpu else None,
    }


def free_vram_gb():
    """VRAM free right now, which is what --fit measures against."""

    free = _nvidia_smi("memory.free")

    try:
        return float(free[0]) / 1024 if free else None
    except ValueError:
        return None


# ----------------------------------------------------------------
# Loading, validating, saving
# ----------------------------------------------------------------

def validate(raw: dict, hw: dict = None) -> dict:
    """A complete, in-range set of limits; raises ValueError otherwise.

    None means "no cap" for every numeric limit.
    """

    hw = hw or hardware()
    limits = dict(DEFAULTS)

    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown limit(s): {', '.join(sorted(unknown))}")

    def number(name, lowest, highest, whole=False):
        value = raw.get(name, limits[name])

        if value in (None, "", 0):
            return None

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number")

        if whole:
            value = int(round(value))

        if value < lowest or (highest is not None and value > highest):
            top = f" and {highest:g}" if highest is not None else ""
            raise ValueError(f"{name} must be between {lowest:g}{top}")

        return value

    cores = hw.get("cpu_threads") or 1

    limits["vram_gb"] = number("vram_gb", MIN_VRAM_GB, hw.get("vram_gb"))
    limits["cpu_threads"] = number("cpu_threads", 1, cores, whole=True)
    limits["cpu_cores"] = number("cpu_cores", 1, cores, whole=True)
    limits["ram_gb"] = number("ram_gb", MIN_RAM_GB, hw.get("ram_gb"))

    limits["low_priority"] = bool(raw.get("low_priority", limits["low_priority"]))
    limits["stream_prefill"] = bool(raw.get("stream_prefill", limits["stream_prefill"]))

    # Threads pinned to fewer cores than there are threads just queue.
    if limits["cpu_cores"] and limits["cpu_threads"]:
        limits["cpu_threads"] = min(limits["cpu_threads"], limits["cpu_cores"])

    return limits


def load() -> dict:
    """Current limits: saved choices over .env defaults over no caps."""

    global _current

    if _current is not None:
        return dict(_current)

    raw = {k: v for k, v in LIMIT_DEFAULTS.items() if v is not None}

    try:
        saved = json.loads(LIMITS_FILE.read_text(encoding="utf-8"))
        # Settings from an older version are ignored, not fatal.
        raw.update({k: v for k, v in saved.items() if k in DEFAULTS})
    except (OSError, ValueError, AttributeError):
        pass

    try:
        _current = validate(raw)
    except ValueError as error:
        print(f"[LIMITS] ignoring invalid saved limits: {error}")
        _current = dict(DEFAULTS)

    return dict(_current)


def save(raw: dict) -> dict:
    global _current

    limits = validate(raw)

    LIMITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    LIMITS_FILE.write_text(json.dumps(limits, indent=2), encoding="utf-8")

    _current = limits
    print(f"[LIMITS] saved {limits}")

    return dict(limits)


# ----------------------------------------------------------------
# llama.cpp
# ----------------------------------------------------------------

@lru_cache(maxsize=4)
def supported_flags(exe: str):
    """Flags this llama-server build accepts, or None if it can't say.

    llama.cpp adds and renames options often. Asking the binary means
    a flag this build lacks is dropped with a log line rather than
    stopping the server from starting at all.
    """

    try:
        text = subprocess.run(
            [exe, "--help"], capture_output=True, text=True, timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None

    flags = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", text.stdout + text.stderr))
    return flags or None


def llama_server_args(limits: dict, base_args: str = "", hw: dict = None,
                      supported=None, free_vram=None) -> tuple:
    """Flags for llama-server, and notes on anything that was dropped.

    Returns (args, notes).
    """

    hw = hw or hardware()
    wanted = []
    notes = []

    # Op offload is llama.cpp's default; it only needs switching off.
    if not limits.get("stream_prefill", True):
        wanted.append(("--no-op-offload", []))

    if limits.get("vram_gb"):
        free = free_vram if free_vram is not None else free_vram_gb()

        if free is None:
            notes.append("GPU cap not applied: nvidia-smi is unavailable.")
        else:
            # --fit leaves this much of the currently free memory unused.
            margin = max(256, int((free - limits["vram_gb"]) * 1024))
            wanted.append(("--fit", ["on"]))
            wanted.append(("--fit-target", [str(margin)]))

            if re.search(r"(^|\s)(-ngl|--n-gpu-layers|--gpu-layers)\b", base_args or ""):
                notes.append(
                    "ATHENA_DEEP_SERVER_ARGS pins -ngl, so --fit cannot lower "
                    "it to honour the GPU cap."
                )

    if limits.get("cpu_threads"):
        threads = str(int(limits["cpu_threads"]))
        wanted += [("-t", [threads]), ("-tb", [threads])]

    if limits.get("cpu_cores"):
        span = f"0-{int(limits['cpu_cores']) - 1}"
        wanted += [("-Cr", [span]), ("-Crb", [span])]

    if limits.get("low_priority"):
        wanted.append(("--prio", ["-1"]))

    args = []

    for flag, values in wanted:
        if supported is not None and flag not in supported:
            notes.append(f"This llama-server build has no {flag}; skipped.")
            continue

        args += [flag, *values]

    return args, notes


# ----------------------------------------------------------------
# RAM: a hard working-set cap on a running process (Windows)
# ----------------------------------------------------------------

_PROCESS_SET_QUOTA = 0x0100
_PROCESS_QUERY_INFORMATION = 0x0400
_HARDWS_MIN_DISABLE = 0x2
_HARDWS_MAX_ENABLE = 0x4
_HARDWS_MAX_DISABLE = 0x8


def apply_ram_cap(pid: int, ram_gb) -> tuple:
    """Cap (or uncap, with None) a process's working set. (ok, message)

    Pages pushed out by the cap are file-backed model weights, so they
    are simply dropped and re-read from the SSD when next needed - the
    trade is speed for leaving the rest of the machine its memory.
    """

    if sys.platform != "win32":
        return False, "The RAM cap is only supported on Windows."

    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.SetProcessWorkingSetSizeEx.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong,
    ]

    handle = kernel32.OpenProcess(
        _PROCESS_SET_QUOTA | _PROCESS_QUERY_INFORMATION, False, pid,
    )

    if not handle:
        return False, f"Could not open process {pid} (error {kernel32.GetLastError()})."

    try:
        minimum = 16 * 1024 ** 2

        if ram_gb:
            maximum = int(ram_gb * 1024 ** 3)
            flags = _HARDWS_MIN_DISABLE | _HARDWS_MAX_ENABLE
        else:
            maximum = int((hardware().get("ram_gb") or 16) * 1024 ** 3)
            flags = _HARDWS_MIN_DISABLE | _HARDWS_MAX_DISABLE

        if not kernel32.SetProcessWorkingSetSizeEx(handle, minimum, maximum, flags):
            return False, f"Windows refused the RAM cap (error {kernel32.GetLastError()})."

    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    return True, f"RAM capped at {ram_gb:g} GB." if ram_gb else "RAM cap removed."
