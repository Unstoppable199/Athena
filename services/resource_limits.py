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

    Reading the prompt (thousands of tokens per batch)   llama.cpp's
        op offload streams CPU-side expert weights to the GPU and
        computes them there. One copy serves a whole batch of tokens,
        so the GPU's speed wins. llama.cpp only does this for large
        batches, never while writing.

Both are llama.cpp's defaults and always the faster choice, so neither
is a setting. Ollama splits by layer: num_gpu decides which layers live
on the GPU, and each layer is computed wherever it lives.

Caps are saved to the workspace and apply the next time a model loads;
the RAM cap is also applied straight away to a writer that is running.
"""

import ctypes
import json
import math
import re
import subprocess
import sys
from functools import lru_cache

from config import LIMIT_DEFAULTS, WORKSPACE_DIR
# Imported by name so callers (and tests) can reach them as
# resource_limits.hardware and resource_limits.free_vram_gb.
from services.hardware import free_vram_gb, hardware


LIMITS_FILE = WORKSPACE_DIR / "resource_limits.json"

DEFAULTS = {
    "vram_gb": None,
    "cpu_threads": None,
    "cpu_cores": None,
    "ram_gb": None,
    "low_priority": False,
}

# Floors below which Athena stops working rather than just slowing.
#
# Found the hard way: with every cap at its lowest, a 1 GB GPU cap put
# whole models in RAM. gemma3:12b failed to load ("unable to allocate
# CPU_REPACK buffer"), qwen3:8b failed beside it ("std::bad_alloc"), and
# with one CPU thread the replies that did load took over three minutes
# and timed out.
MIN_VRAM_GB = 1.0
# Fewer threads than this turns any CPU-side model work into minutes.
MIN_CPU_THREADS = 4
# The Ultra writer's own buffers, before any model weights are cached.
MIN_RAM_GB = 4.0

# Context, KV cache and compute buffers that sit on the GPU on top of a
# model's weights.
GPU_OVERHEAD_GB = 1.5

# The share of system RAM a model's CPU-side weights may take. llama.cpp
# repacks CPU weights into a second, faster layout while loading, and
# Windows plus whatever else is open needs the rest.
RAM_SHARE_FOR_MODELS = 0.3


def model_ram_budget_gb(hw: dict) -> float:
    """How much of a model may live in RAM without running out."""

    return (hw.get("ram_gb") or 8.0) * RAM_SHARE_FOR_MODELS


# Compute buffers on the GPU beside the weights and context cache. With
# this, gemma3:12b's use at 38 to 48 layers on an RTX 4060 was predicted
# within 0.15 GB, always on the high side.
COMPUTE_BUFFER_GB = 0.15
# GPU memory left free when Athena fills the card. The last layer that
# fits is unstable: 48 of gemma3:12b's layers wrote 26 tok/s in one run
# and overflowed to 19 in the next with the same memory in use, as other
# programs' use of the card moved. 0.4 GB keeps it at 46 layers, which
# wrote 21 tok/s in every run, against 11 for Ollama's own split.
VRAM_MARGIN_GB = 0.4


def thread_cap(limits: dict, hw: dict = None):
    """The threads cap, or None when it is every thread. A cap of all 16
    caps nothing, and sending 16 would force the slowest setting on the
    models: Balanced wrote 17.5 tok/s with 16 threads and 21 with 4 to
    12, where left alone the engine picks its own count."""

    cap = limits.get("cpu_threads")
    total = (hw or hardware()).get("cpu_threads")
    return None if cap and total and cap >= total else cap


def as_profile(layout) -> dict:
    """A model's GPU profile from its tensors (a dict, see
    models/ollama_model._gpu_profile), or a rough one from (layers,
    size_gb) that spreads the file evenly over the layers, as Athena did
    before it read tensor sizes."""

    if isinstance(layout, dict):
        return layout
    layers, size_gb = layout
    per_layer = size_gb / (layers + 1)
    return {"layers": layers, "size_gb": size_gb, "block_gb": per_layer, "kv_gb": 0.0,
            "output_gb": per_layer, "fixed_gb": GPU_OVERHEAD_GB - COMPUTE_BUFFER_GB,
            "moe": False, "measured": False}


def gpu_need_gb(layout, on_gpu: int) -> float:
    """GPU memory a model needs with `on_gpu` layers there; the last of
    its layers + 1 is the output layer."""

    p = as_profile(layout)
    blocks = min(on_gpu, p["layers"])
    need = p["fixed_gb"] + COMPUTE_BUFFER_GB + blocks * (p["block_gb"] + p["kv_gb"])
    if on_gpu > p["layers"]:
        need += p["output_gb"]
    return need


def layers_within(layout, vram_gb: float) -> int:
    """The most layers whose need fits in `vram_gb`."""

    p = as_profile(layout)
    fitting = [n for n in range(p["layers"] + 2) if gpu_need_gb(p, n) <= vram_gb]
    return max(fitting) if fitting else 0


def gpu_layers(layout, vram_gb=None, tuned=None, hw: dict = None):
    """Layers of a model to keep on the GPU under a GPU memory cap and/or
    a tuned layer count; None when neither applies.

    Whatever the cap says, enough layers stay on the GPU that the rest
    fits in RAM: a cap saved in a light mode can be far too low for a
    heavier one, and a model that cannot load is worse than a cap that
    is quietly exceeded.
    """

    p = as_profile(layout)
    choices = []

    if tuned is not None:
        choices.append(int(tuned))
    if vram_gb:
        choices.append(layers_within(p, vram_gb))

    if not choices:
        return None

    on_gpu = min(choices)
    spill = p["size_gb"] - model_ram_budget_gb(hw or hardware())
    if spill > 0:
        on_gpu = max(on_gpu, math.ceil(spill / p["block_gb"]))

    return max(0, min(p["layers"] + 1, on_gpu))


def minimums(hw: dict = None, model_sizes_gb=()) -> dict:
    """The lowest caps that still work, for this machine and these models.

    The GPU floor is whatever keeps the largest model's CPU-side part
    inside the RAM budget, rounded up to the slider's half-gigabyte
    step - so it depends on the mode: 2 GB for Fast on a 16 GB laptop,
    5 GB for Balanced, the whole card for Ultra's 20B gatherer.
    """

    hw = hw or hardware()
    threads = hw.get("cpu_threads") or 1
    vram_total = hw.get("vram_gb")

    vram = MIN_VRAM_GB
    sizes = [s for s in model_sizes_gb if s]

    if vram_total and sizes:
        need = max(sizes) + GPU_OVERHEAD_GB - model_ram_budget_gb(hw)
        vram = max(MIN_VRAM_GB, -(-need * 2 // 1) / 2)   # round up to 0.5

    return {
        "vram_gb": min(vram, vram_total) if vram_total else vram,
        "cpu_threads": min(MIN_CPU_THREADS, threads),
        "cpu_cores": min(MIN_CPU_THREADS, threads),
        "ram_gb": min(MIN_RAM_GB, hw.get("ram_gb") or MIN_RAM_GB),
    }

_current = None


# ----------------------------------------------------------------
# Loading, validating, saving
# ----------------------------------------------------------------

def validate(raw: dict, hw: dict = None, floors: dict = None,
             clamp: bool = False) -> dict:
    """A complete, in-range set of limits; raises ValueError otherwise.

    None means "no cap" for every numeric limit. `floors` are the
    minimums to enforce (see minimums()). With clamp=True a value below
    its floor is raised to it instead of refused - for limits saved
    before a floor existed, which should keep working, not vanish.
    """

    hw = hw or hardware()
    floors = floors or minimums(hw)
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

        # NaN passes every comparison below (all are False) and was saved,
        # then crashed the writer's start; infinity is no better.
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a number")

        if whole:
            value = int(round(value))

        if value < lowest and clamp:
            value = lowest

        if value < lowest or (highest is not None and value > highest):
            top = f" and {highest:g}" if highest is not None else ""
            raise ValueError(f"{name} must be between {lowest:g}{top}")

        return value

    cores = hw.get("cpu_threads") or 1

    limits["vram_gb"] = number("vram_gb", floors["vram_gb"], hw.get("vram_gb"))
    limits["cpu_threads"] = number("cpu_threads", floors["cpu_threads"], cores, whole=True)
    limits["cpu_cores"] = number("cpu_cores", floors["cpu_cores"], cores, whole=True)
    limits["ram_gb"] = number("ram_gb", floors["ram_gb"], hw.get("ram_gb"))

    limits["low_priority"] = bool(raw.get("low_priority", limits["low_priority"]))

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
        _current = validate(raw, clamp=True)
    except ValueError as error:
        print(f"[LIMITS] ignoring invalid saved limits: {error}")
        _current = dict(DEFAULTS)

    return dict(_current)


def save(raw: dict, floors: dict = None) -> dict:
    global _current

    limits = validate(raw, floors=floors)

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
            [exe, "--help"], capture_output=True, timeout=30,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None

    flags = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", text.stdout + text.stderr))
    return flags or None


def llama_server_args(limits: dict, base_args: str = "", hw: dict = None,
                      supported=None, free_vram=None, tuned: dict = None) -> tuple:
    """Flags for llama-server, and notes on anything that was dropped.

    Returns (args, notes).
    """

    hw = hw or hardware()
    wanted = []
    notes = []

    if limits.get("vram_gb"):
        free = free_vram if free_vram is not None else free_vram_gb()

        # Free memory can only be read for some GPUs (NVIDIA anywhere,
        # AMD on Linux). Elsewhere the cap is measured against the
        # total, which is right unless other programs hold GPU memory.
        if free is None:
            free = hw.get("vram_gb")

        if free is None:
            notes.append("GPU cap not applied: no GPU was detected.")
        else:
            # --fit leaves this much of the currently free memory unused.
            margin = max(256, int((free - limits["vram_gb"]) * 1024))
            wanted.append(("--fit", ["on"]))
            wanted.append(("--fit-target", [str(margin)]))

            if re.search(r"(^|\s)(-ngl|--n-gpu-layers|--gpu-layers)\b", base_args or ""):
                notes.append(
                    "ATHENA_ULTRA_SERVER_ARGS pins -ngl, so --fit cannot lower "
                    "it to honour the GPU cap."
                )

    # Benchmark settings the user applied, inside their caps.
    tuned = tuned or {}
    thread_count = [t for t in (tuned.get("threads"), thread_cap(limits, hw)) if t]

    if thread_count:
        threads = str(int(min(thread_count)))
        wanted += [("-t", [threads]), ("-tb", [threads])]

    if tuned.get("ubatch"):
        batch = str(int(tuned["ubatch"]))
        wanted += [("-ub", [batch]), ("-b", [batch])]

    if "flash_attn" in tuned:
        # llama.cpp refuses to start with a quantised V cache and flash
        # attention off, and the benchmark measures with the default f16
        # cache - so "off" only applies when the V cache isn't quantised.
        v_cache = re.search(r"(?:--cache-type-v|-ctv)\s+(\S+)", base_args or "")
        if not tuned["flash_attn"] and v_cache and v_cache.group(1) not in ("f16", "f32", "bf16"):
            notes.append(
                f"Flash attention left on: the {v_cache.group(1)} V cache in "
                "ATHENA_ULTRA_SERVER_ARGS needs it."
            )
        else:
            wanted.append(("-fa", ["on" if tuned["flash_attn"] else "off"]))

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
