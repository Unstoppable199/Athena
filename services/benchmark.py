"""
Benchmark: the least of each resource a model needs to run at full speed.

Each resource starts at the most this machine has and steps down until
the model slows by more than 5%; the lowest value before that is
recommended, and the rest is left free for the user's other programs.
One resource at a time, each winner carried into the next:

    Fast, Balanced and Max, through Athena itself: each step is one
    complete answer to the same question (routing, any tools, the
    evidence check), with the step's caps on the whole mode, and speed is
    writing speed over every model call in the answer. Same stages as
    below, without batch size; GPU layers are those of the mode's main
    model.

    Ollama models (Ultra's gatherer)
      1. threads      every thread, then fewer, down to 4
      2. GPU layers   stepped UP from two below what should fit, one
                      layer at a time, until writing slows: the card
                      overflows into shared system memory. One layer less
                      than the fastest is kept, clear of that edge.
                      Compared with Ollama placing the layers itself
      3. batch size   1024, 512, 256 prompt tokens at once, by reading speed
      4. cores        every core, then fewer, down to the threads in use
      5. RAM          no cap, then 75%, 50%, 25% of the machine's RAM

    Ultra's writer (llama.cpp's own llama-bench)
      1. flash attention, on and off, at every thread
      2. threads, 3. cores, 4. RAM, stepping down as above
      5. batch size   2048 then 512, by reading a 2048-token prompt

Ollama has no setting for cores or RAM, so those two are custom tests:
the runner process Ollama starts for the model is pinned to the first N
cores, or given a hard working-set cap, between loading and measuring
(services/runner_limits.py). Athena applies the same limits to it in use.

A step that looks slower is measured again, and the step down stops
only if the slowdown repeats: one 64-token run varies by 5-10%, and a
single unlucky run stopped gemma3:4b at 8 threads when 4 run as fast.
For modes, a step within 2% of the 5% line is measured three times and
judged on the median: Balanced and Max, the same model, once landed on
8 and 4 cores because one was 6% slower at 6 cores and the other 4.6%
slower at 4.

More is not always faster: on this 8-core, 16-thread laptop gpt-oss:20b
wrote 16 tok/s with 4 threads and 13.5 with 16, since a model split
between GPU and CPU is limited by memory bandwidth. So the step down
carries on while speed holds, and stops only once it falls.

Every run is also logged in full - the question, the answer, load,
reading and writing times, token counts, and the GPU, CPU, disk and RAM
use while it ran - to workspace/benchmark_runs/<time>/runs.jsonl, with
a once-a-second hardware timeline beside it (services/telemetry.py).

Results are kept in the workspace and shown in the Limits panel. They
change nothing until the user presses Apply (see services/tuning.py).
"""

import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from config import WORKSPACE_DIR
from services import resource_limits, runner_limits, tuning
from services.telemetry import Telemetry
from services.resource_limits import (MIN_CPU_THREADS, MIN_RAM_GB, VRAM_MARGIN_GB,
                                      apply_ram_cap, as_profile, gpu_need_gb, layers_within)


RESULTS_FILE = WORKSPACE_DIR / "benchmark.json"
RUNS_DIR = WORKSPACE_DIR / "benchmark_runs"

# Tokens written per measurement. 64 finished in about a second on the
# small models, too short for a stable rate; 256 takes 3-10 seconds.
GEN_TOKENS = 256

# Slower than the fastest by more than this counts as slowing down;
# within it, the lighter setting is preferred.
TOLERANCE = 0.05

# A step this close to that line either way is measured three times.
BORDERLINE = 0.02

# Prompt batch sizes tried for Ollama models, largest first (512 is
# Ollama's default).
OLLAMA_BATCHES = (1024, 512, 256)
DEFAULT_BATCH = 512

# The question each mode answers at every step: short, no tools, so the
# steps measure the models rather than the web.
MODE_PROBE = "Explain in about 120 words why the sky is blue, as you would to a curious 12-year-old."

# Fractions of the machine's RAM tried as a cap on Ultra's writer.
RAM_FRACTIONS = (0.75, 0.5, 0.25)

# A prompt of a few hundred tokens: long enough to measure reading
# speed, written for this purpose.
PROMPT = (
    "Read the following notes, then write a detailed report on them of about 300 words.\n\n"
    "The community garden on Elm Street began as an empty lot behind the "
    "library. Volunteers cleared the rubble over two summers, built twelve "
    "raised beds from reclaimed timber, and laid a gravel path wide enough "
    "for a wheelchair. Water came at first from rain barrels on the library "
    "roof; a grant later paid for a drip irrigation line with a timer, which "
    "cut the weekly watering rota from five shifts to one. Each bed is "
    "assigned for a season by lottery, with two kept for the primary school "
    "next door, whose pupils grow beans, squash and sunflowers and weigh the "
    "harvest each week as a maths exercise. A compost bay takes kitchen "
    "scraps from nearby flats on Saturday mornings. Problems have been "
    "modest: slugs in wet years, a stolen wheelbarrow, and one argument "
    "about whether mint should be allowed at all, settled by confining it "
    "to pots. Next year the group hopes to add a small shaded seating area, "
    "a tool library, and a noticeboard where gardeners can swap seedlings "
    "and advice. Membership has grown from nine people to more than sixty, "
    "and the library reports more visitors on days when the garden is open."
)


# ----------------------------------------------------------------
# Pure helpers (tested)
# ----------------------------------------------------------------

def thread_steps(hw: dict, floor: int = MIN_CPU_THREADS) -> list:
    """Thread counts to try, most first: every thread down to the floor."""

    threads = hw.get("cpu_threads") or 1
    physical = hw.get("cpu_physical") or max(1, threads // 2)
    floor = min(floor, threads)

    values = {threads, (threads + physical) // 2, physical,
              physical * 3 // 4, physical // 2, floor}
    return sorted((v for v in values if v >= floor), reverse=True)


def layer_steps_up(layout, vram_total) -> list:
    """GPU layer counts to try, fewest first: from two below what should
    fit on the whole card up to every layer, output layer included."""

    p = as_profile(layout)
    top = p["layers"] + 1
    fit = layers_within(p, vram_total - VRAM_MARGIN_GB) if vram_total else top
    return list(range(max(1, min(fit, top) - 2), top + 1))


def core_steps(hw: dict, threads: int) -> list:
    """Core counts to try below every core, most first, down to the
    threads in use (fewer cores than threads would only queue them)."""

    total = hw.get("cpu_threads") or 1
    return [c for c in thread_steps(hw, floor=threads or 1) if c < total]


def lowest_keeping_up(rows: list, field: str, top: float, key: str = "gen_tps"):
    """The row with the smallest `field` among those within TOLERANCE of
    `top` (the fastest seen without this limit); None if none keep up."""

    keeps = [r for r in rows if r.get(key) and r.get(field) is not None
             and r[key] >= top * (1 - TOLERANCE)]
    return min(keeps, key=lambda r: r[field]) if keeps else None


def ram_steps(total_gb, floor: float = MIN_RAM_GB) -> list:
    """RAM caps to try on the writer, after no cap at all, most first."""

    if not total_gb:
        return []

    caps = {max(floor, round(total_gb * f * 2) / 2) for f in RAM_FRACTIONS}
    return sorted((c for c in caps if c < total_gb), reverse=True)


def slowed(results: list, key: str) -> bool:
    """True once the latest measurement is more than TOLERANCE below the
    fastest so far: the point to stop stepping down."""

    usable = [r for r in results if r.get(key)]
    if len(usable) < 2 or usable[-1] is not results[-1]:
        return False
    return usable[-1][key] < max(r[key] for r in usable) * (1 - TOLERANCE)


def pick_best(configs: list, key: str, prefer: str = "threads", default=None):
    """The config with the highest `key`; near-ties go to the lighter one.

    Lighter means the smaller `prefer` value. A config whose `prefer` is
    None is taken to be using `default`; with no default given, it wins
    any near-tie outright.
    """

    usable = [c for c in configs if c.get(key)]

    if not usable:
        return None

    best = max(c[key] for c in usable)
    close = [c for c in usable if c[key] >= best * (1 - TOLERANCE)]

    def lightness(c):
        value = c.get(prefer)
        if value is None:
            value = default
        if value is None:
            return (0, 0)
        return (1, value)

    return min(close, key=lightness)


def parse_llama_bench(text: str) -> list:
    """Rows from `llama-bench -o json` output."""

    start = text.find("[")
    if start < 0:
        return []

    try:
        data = json.loads(text[start:])
    except ValueError:
        return []

    rows = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        rows.append({
            "threads": item.get("n_threads"),
            "ubatch": item.get("n_ubatch"),
            "flash_attn": bool(item.get("flash_attn")),
            "cores": None,
            "ram_gb": None,
            "n_prompt": item.get("n_prompt") or 0,
            "n_gen": item.get("n_gen") or 0,
            "tps": item.get("avg_ts"),
            "tps_stddev": item.get("stddev_ts"),
        })

    return rows


def recommend_writer(rows: list) -> dict:
    """Threads and flash attention by writing; then the fewest cores and
    least RAM that write as fast; batch size by reading."""

    writing = [r for r in rows if r["n_gen"] and not r["n_prompt"] and r.get("tps")]
    reading = [r for r in rows if r["n_prompt"] and not r["n_gen"]]

    recommended = {}

    unlimited = [r for r in writing if r.get("ram_gb") is None and r.get("cores") is None]
    best_writing = pick_best(unlimited, "tps", prefer="threads")
    if best_writing:
        recommended["threads"] = best_writing["threads"]
        recommended["flash_attn"] = best_writing["flash_attn"]

        same = [r for r in writing if r["threads"] == best_writing["threads"]
                and r["flash_attn"] == best_writing["flash_attn"]]
        top = max(r["tps"] for r in same if r.get("ram_gb") is None and r.get("cores") is None)

        cores = lowest_keeping_up([r for r in same if r.get("ram_gb") is None], "cores",
                                  top, key="tps")
        if cores:
            recommended["cores"] = cores["cores"]

        ram = lowest_keeping_up(same, "ram_gb", top, key="tps")
        if ram:
            recommended["ram_gb"] = ram["ram_gb"]

    # Reading at the flash-attention setting writing chose, where measured.
    same_fa = [r for r in reading if r["flash_attn"] == recommended.get("flash_attn")]
    best_reading = pick_best(same_fa or reading, "tps", prefer="ubatch")
    if best_reading:
        recommended["ubatch"] = best_reading["ubatch"]

    return recommended


def recommend_ollama(configs: list) -> dict:
    """Threads, GPU memory, batch size, cores, then RAM, from staged
    measurements."""

    recommended = {}

    best = pick_best([c for c in configs if c.get("stage") == "threads"], "gen_tps")
    if not best:
        return recommended
    recommended["threads"] = best["threads"]

    # GPU layers: the fastest count, unless Ollama's own placement was
    # faster (gpt-oss:20b wrote 29 tok/s left to itself, 17 forced).
    vram_rows = [c for c in configs if c.get("stage") == "vram"
                 and c["threads"] == best["threads"] and c.get("gen_tps")]
    gpu_rows = [c for c in configs if c.get("stage") == "gpu"
                and c["threads"] == best["threads"] and c.get("gen_tps")]
    if vram_rows:
        fastest = max(vram_rows, key=lambda c: c["gen_tps"])
        # When one more layer overflowed the card, the fastest count is at
        # the edge, and where the edge falls moves with other programs'
        # use of the card; one layer less keeps clear of it.
        if any(c["num_gpu"] > fastest["num_gpu"] for c in vram_rows):
            below = [c for c in vram_rows if c["num_gpu"] == fastest["num_gpu"] - 1]
            if below:
                fastest = max(below, key=lambda c: c["gen_tps"])
        if fastest["gen_tps"] >= best["gen_tps"] * (1 - TOLERANCE):
            recommended["num_gpu"] = fastest["num_gpu"]
            if fastest.get("vram_gb"):
                recommended["vram_gb"] = fastest["vram_gb"]
    elif gpu_rows:
        # Results from before GPU memory was measured in GB.
        top = max([best["gen_tps"]] + [c["gen_tps"] for c in gpu_rows])
        chosen = lowest_keeping_up(gpu_rows, "num_gpu", top)
        if chosen:
            recommended["num_gpu"] = chosen["num_gpu"]

    # Batch size: the smallest that reads at full speed, among batches
    # that also write within 5% of the best writing speed seen here.
    batch_stage = [c for c in configs if c.get("stage") in ("threads", "gpu", "vram", "batch")
                   and c["threads"] == best["threads"]
                   and c.get("num_gpu") == recommended.get("num_gpu")]
    top_writing = max((c["gen_tps"] or 0) for c in batch_stage) if batch_stage else 0
    fast_enough = [c for c in batch_stage if (c["gen_tps"] or 0) >= top_writing * (1 - TOLERANCE)]
    best_batch = pick_best(fast_enough, "prompt_tps", prefer="num_batch", default=DEFAULT_BATCH)
    if best_batch and best_batch.get("num_batch") not in (None, DEFAULT_BATCH):
        recommended["num_batch"] = best_batch["num_batch"]

    # Cores, then RAM: the least that writes as fast as the settings so
    # far did with neither limited.
    settled = [c for c in batch_stage
               if (c.get("num_batch") or DEFAULT_BATCH) == recommended.get("num_batch", DEFAULT_BATCH)]
    top = max((c["gen_tps"] or 0) for c in settled) if settled else top_writing

    # Each against the fastest run of its own stage (its fresh run with
    # the limit off, or a limited one that beat it), the same test that
    # ended the step down.
    for stage, field in (("cores", "cores"), ("ram", "ram_gb")):
        rows = [c for c in configs if c.get("stage") == stage]
        speeds = [c["gen_tps"] for c in rows if c.get("gen_tps")]
        unlimited = [c for c in rows if c.get(field) is None]
        chosen = lowest_keeping_up(rows, field, max(speeds) if unlimited else max([top] + speeds))
        if chosen:
            recommended[field] = chosen[field]

    return recommended


def share_gpu_layers(modes: dict) -> dict:
    """Modes that run the same main model get the same GPU layer count:
    the smallest any of them measured.

    The layers that fit are the model's, not the mode's - Balanced and
    Max both run gemma3:12b with the same context. But the last layer
    sits within 50-100 MB of the card's edge, so which modes fit it
    depends on what else held GPU memory while each was measured (47
    fitted for Max and overflowed for Balanced a few minutes apart).
    The smaller count fitted in both runs, so it is the one that holds
    on a busy laptop.
    """

    by_model = {}
    for name, data in modes.items():
        rec = (data or {}).get("recommended") or {}
        if (data or {}).get("main") and rec.get("gpu_layers") is not None:
            by_model.setdefault(data["main"], []).append(name)

    shared = {name: data for name, data in modes.items()}
    for model, names in by_model.items():
        if len(names) < 2:
            continue
        safest = min(names, key=lambda n: shared[n]["recommended"]["gpu_layers"])
        layers = shared[safest]["recommended"]["gpu_layers"]
        vram = shared[safest]["recommended"].get("vram_gb")
        for name in names:
            rec = shared[name]["recommended"]
            if rec["gpu_layers"] != layers:
                # Its speed is the one it measured at that layer count,
                # when it has one, not the speed at its own count.
                speeds = [c["write_tps"] for c in shared[name].get("configs") or []
                          if c.get("stage") == "gpu" and c.get("value") == layers and c.get("write_tps")]
                shared[name] = {**shared[name], "recommended": {
                    **rec, "gpu_layers": layers, "vram_gb": vram,
                    "write_tps": round(statistics.median(speeds), 2) if speeds else rec.get("write_tps"),
                    "measured_gpu_layers": rec["gpu_layers"],
                    "shared_with": safest,
                }}
    return shared


def runs_for(speed, best) -> int:
    """How many runs a mode step needs: three within BORDERLINE of the
    5% line, two to confirm a clear slowdown, one when clearly fine."""

    if not speed or not best:
        return 1
    ratio, line = speed / best, 1 - TOLERANCE
    if abs(ratio - line) <= BORDERLINE:
        return 3
    return 2 if ratio < line else 1


def settled(entries: list) -> list:
    """One entry per stage and setting, at the median speed of its runs."""

    groups = {}
    for entry in entries:
        if entry.get("write_tps"):
            groups.setdefault((entry.get("stage"), entry.get("value")), []).append(entry)
    return [{**runs[0], "write_tps": round(statistics.median(r["write_tps"] for r in runs), 2),
             "runs": len(runs)} for runs in groups.values()]


def recommend_mode(entries: list, profile=None) -> dict:
    """A mode's settings from its answers: the fewest threads, cores and
    RAM that kept full speed, and the GPU layer count that wrote fastest
    (one below it when one more overflowed the card), unless Ollama's
    own split was faster."""

    rec = {}
    speed = lambda e: e.get("write_tps") or 0
    entries = settled(entries)

    threads = [e for e in entries if e.get("stage") == "threads" and e.get("write_tps")]
    if not threads:
        return rec
    top = max(speed(e) for e in threads)
    rec["threads"] = lowest_keeping_up(threads, "value", top, key="write_tps")["value"]

    gpu = [e for e in entries if e.get("stage") == "gpu" and e.get("write_tps")]
    forced = [e for e in gpu if isinstance(e.get("value"), int)]
    ollama = max((speed(e) for e in gpu if e.get("value") == "ollama"), default=None)
    if forced:
        fastest = max(forced, key=speed)
        if any(e["value"] > fastest["value"] for e in forced):
            below = [e for e in forced if e["value"] == fastest["value"] - 1]
            if below:
                fastest = max(below, key=speed)
        if ollama is None or speed(fastest) >= ollama * (1 - TOLERANCE):
            rec["gpu_layers"] = fastest["value"]
            rec["write_tps"] = fastest["write_tps"]
            if profile:
                rec["vram_gb"] = round(gpu_need_gb(profile, fastest["value"]), 2)

    for stage, field in (("cores", "cores"), ("ram", "ram_gb")):
        rows = [e for e in entries if e.get("stage") == stage and e.get("write_tps")]
        if not rows:
            continue
        chosen = lowest_keeping_up([e for e in rows if e.get("value") is not None], "value",
                                   max(speed(e) for e in rows), key="write_tps")
        if chosen:
            rec[field] = chosen["value"]
            rec["write_tps"] = chosen["write_tps"]

    return rec


def describe(recommended: dict) -> str:
    """A recommendation in words, for logs and the panel."""

    parts = []
    if recommended.get("threads"):
        parts.append(f"{recommended['threads']} threads")
    if recommended.get("gpu_layers") is not None:
        parts.append(f"{recommended['gpu_layers']} GPU layers")
    elif recommended.get("vram_gb"):
        parts.append(f"{recommended['vram_gb']:g} GB GPU")
    elif recommended.get("num_gpu") is not None:
        parts.append(f"{recommended['num_gpu']} GPU layers")
    if recommended.get("cores"):
        parts.append(f"{recommended['cores']} cores")
    if recommended.get("num_batch"):
        parts.append(f"batch {recommended['num_batch']}")
    if recommended.get("ubatch"):
        parts.append(f"batch {recommended['ubatch']}")
    if "flash_attn" in recommended:
        parts.append("flash attention " + ("on" if recommended["flash_attn"] else "off"))
    if recommended.get("ram_gb"):
        parts.append(f"RAM {recommended['ram_gb']:g} GB")
    return ", ".join(parts)


def load_results() -> dict:
    try:
        data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_results(results: dict):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")


# ----------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------

def unload_all(client):
    """Unload every model Ollama has in memory and wait until it's gone.

    The first version of this benchmark left each model loaded for two
    minutes, so the next measurement shared the GPU with it: Ollama chose
    fewer layers, or ran out of memory, and identical settings measured
    12 tok/s one run and 17 the next.
    """

    unloaded = False
    try:
        for running in client.ps().get("models") or []:
            name = running.get("model") or running.get("name")
            if name:
                client.generate(model=name, keep_alive=0)
                unloaded = True
    except Exception as error:
        print(f"[BENCHMARK] could not unload models: {error}")

    for _ in range(30):
        try:
            if not (client.ps().get("models") or []):
                break
        except Exception:
            return
        time.sleep(0.5)

    # Ollama lists a model as gone a moment before its runner has handed
    # the GPU memory back; loading in that gap ran out of memory.
    if unloaded:
        _wait_for_vram_to_settle()


def _wait_for_vram_to_settle(timeout: float = 10.0):
    """Wait until free GPU memory stops rising (or it can't be read)."""

    from services.hardware import free_vram_gb

    previous = free_vram_gb()
    deadline = time.time() + timeout
    while previous is not None and time.time() < deadline:
        time.sleep(0.5)
        current = free_vram_gb()
        if current is None or current - previous < 0.05:
            return
        previous = current


def limit_runner(runner: dict):
    """Pin Ollama's runner to `cores` and/or cap its RAM; raises
    RuntimeError if either can't be done here."""

    pids = runner_limits.ollama_runners()
    if not pids:
        raise RuntimeError("Ollama's runner process wasn't found")

    for pid in pids:
        if runner.get("cores"):
            ok, message = runner_limits.set_affinity(pid, runner["cores"])
            if not ok:
                raise RuntimeError(message)
        if runner.get("ram_gb"):
            ok, message = apply_ram_cap(pid, runner["ram_gb"])
            if not ok:
                raise RuntimeError(message)


def bench_ollama(client, model: str, overrides: dict, base_options: dict,
                 runner: dict = None) -> dict:
    """Writing and reading speed for one Ollama model with these settings.

    `overrides` holds num_thread and, optionally, num_gpu and num_batch;
    `runner` optionally holds cores and ram_gb for Ollama's runner.
    Each measurement starts with nothing else in memory.
    """

    options = {**base_options, **overrides, "temperature": 0, "seed": 1}
    extra = {"think": False} if model.startswith("qwen3") else {}

    unload_all(client)

    # Loads the model with these options (each of them restarts Ollama's
    # runner), so the measured call below includes no loading time.
    loaded = client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                         options={**options, "num_predict": 1}, keep_alive="5m", **extra)

    if runner:
        limit_runner(runner)

    question = f"Run {time.time_ns()}.\n{PROMPT}"
    started = time.time()

    # A different first line for each run, so the prompt is read afresh
    # rather than served from the cache of a previous run.
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": question}],
        options={**options, "num_predict": GEN_TOKENS},
        # Unloaded straight after, so the next measurement starts clean.
        keep_alive=0,
        **extra,
    )

    ended = time.time()

    def rate(count, nanoseconds):
        return round(count / (nanoseconds / 1e9), 2) if count and nanoseconds else None

    def seconds(nanoseconds):
        return round(nanoseconds / 1e9, 3) if nanoseconds else None

    details = {
        "question": question,
        "answer": (response.get("message") or {}).get("content", ""),
        "options": options,
        "runner": runner or {},
        "load_seconds": seconds((loaded or {}).get("load_duration")),
        "prompt_tokens": response.get("prompt_eval_count"),
        "prompt_seconds": seconds(response.get("prompt_eval_duration")),
        "output_tokens": response.get("eval_count"),
        "output_seconds": seconds(response.get("eval_duration")),
        "total_seconds": seconds(response.get("total_duration")),
        "wall_seconds": round(ended - started, 3),
        "started": started,
        "ended": ended,
    }

    return {
        "details": details,
        "threads": overrides.get("num_thread"),
        "num_gpu": overrides.get("num_gpu"),
        "num_batch": overrides.get("num_batch"),
        "cores": (runner or {}).get("cores"),
        "ram_gb": (runner or {}).get("ram_gb"),
        "gen_tps": rate(response.get("eval_count"), response.get("eval_duration")),
        "prompt_tps": rate(response.get("prompt_eval_count"), response.get("prompt_eval_duration")),
    }


def loaded_size(client, model: str):
    """(size, size_vram) of a loaded Ollama model, or (None, None)."""

    try:
        for running in client.ps().get("models") or []:
            name = running.get("model") or running.get("name") or ""
            if name in (model, f"{model}:latest"):
                return running.get("size"), running.get("size_vram")
    except Exception:
        pass
    return None, None


def writer_command(exe: str, model_path: str, threads: list, ubatches: list,
                   flash=("on", "off"), n_prompt: int = 2048, n_gen: int = 16) -> list:
    """The llama-bench command for Ultra's writer, matching how it is served."""

    bench = Path(exe).with_name("llama-bench.exe" if sys.platform == "win32" else "llama-bench")

    return [
        str(bench), "-m", model_path, "-o", "json", "-r", "1",
        "-p", str(n_prompt), "-n", str(n_gen),
        "-ngl", "99", "-ot", "exps=CPU",
        "-t", ",".join(str(t) for t in threads),
        "-ub", ",".join(str(u) for u in ubatches),
        "-b", str(max(ubatches)),
        "-fa", ",".join(flash),
    ]


class BenchmarkRunner:
    """Runs one benchmark at a time in the background and reports progress."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._process = None
        self._telemetry = None
        self._log_file = None
        self.log_dir = None
        self.state = {"running": False, "step": "", "done": 0, "total": 0,
                      "error": None, "started_at": None}

    def record(self, entry: dict, start: float = None, end: float = None):
        """Append one entry to this run's log, with the hardware use
        between `start` and `end` when given."""

        if self._log_file is None:
            return
        if self._telemetry is not None and start is not None and end is not None:
            entry["hardware"] = self._telemetry.summary(start, end)
        self._log_file.write(json.dumps({"logged_at": time.time(), **entry}) + "\n")
        self._log_file.flush()

    def open_log(self):
        """A fresh directory, log and hardware timeline for this run."""

        self.log_dir = RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_dir / "runs.jsonl", "a", encoding="utf-8")
        self._telemetry = Telemetry(self.log_dir / "telemetry.csv").start()

    def close_log(self):
        if self._telemetry is not None:
            self._telemetry.stop()
            self._telemetry = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    @property
    def running(self) -> bool:
        return self.state["running"]

    def start(self, models, hardware, include_writer=False, writer=None,
              ollama_client=None, base_options=None, before_writer=None,
              hold=None, release=None, layout=None, modes=(), mode_env=None) -> bool:
        """Begin a run. False if one is already going.

        `hold`/`release` take and give back Athena's turn lock around the
        whole run, so no reply competes with the benchmark for the GPU.
        `layout(model)` gives the model's GPU profile (or (layers,
        size_gb)) for the GPU-layer stage. `modes` are measured through
        Athena with the callables in `mode_env` (see _bench_mode).
        """

        with self._lock:
            if self.state["running"]:
                return False

            threads = thread_steps(hardware)
            # The most there could be: each step down stops once speed falls.
            per_model = 2 * len(threads) + 6 + len(OLLAMA_BATCHES) + len(RAM_FRACTIONS)
            writer_steps = (1 + 2 * len(threads) + len(RAM_FRACTIONS) + 2
                            if include_writer and writer else 0)
            per_mode = 2 * len(threads) + 8 + len(RAM_FRACTIONS)
            total = len(models) * per_model + writer_steps + (len(modes) * per_mode if mode_env else 0)
            self._stop.clear()
            self.state = {"running": True, "step": "Starting", "done": 0, "total": total,
                          "error": None, "started_at": time.time()}

        thread = threading.Thread(
            target=self._run,
            args=(models, hardware, threads, include_writer, writer, ollama_client,
                  base_options or (lambda model: {}), before_writer, hold, release,
                  layout or (lambda model: None), list(modes) if mode_env else [], mode_env),
            daemon=True,
        )
        thread.start()
        return True

    def stop(self):
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def _check_stop(self):
        if self._stop.is_set():
            raise InterruptedError

    def _bench_model(self, client, model, threads, base_options, layout, hardware=None) -> dict:
        hardware = hardware or {}
        configs = []

        def measure(stage, label, overrides, runner=None, note=None):
            self._check_stop()
            self.state["step"] = f"{model}: {label}"
            result = None
            started = time.time()
            try:
                result = bench_ollama(client, model, overrides, base_options(model), runner)
                details = result.pop("details", {})
                result.update(stage=stage, **(note or {}))
                configs.append(result)
                self.record({"kind": "ollama", "model": model, "stage": stage, "step": label,
                             **{k: v for k, v in result.items() if k != "stage"}, **details},
                            details.get("started"), details.get("ended"))
            except Exception as error:
                print(f"[BENCHMARK] {model} ({label}) failed: {error}")
                self.record({"kind": "ollama", "model": model, "stage": stage, "step": label,
                             "settings": overrides, "runner": runner or {}, "error": str(error)},
                            started, time.time())
            self.state["done"] += 1
            return result

        def confirm(tried, result, again, key):
            """Re-measure a step that looks slower; keep the faster run.
            True if it is still slower, and the step down should stop."""
            if not slowed(tried, key):
                return False
            self.state["total"] += 1
            repeat = again()
            if repeat is not None:
                slower, faster = sorted((result, repeat), key=lambda r: r.get(key) or 0)
                configs.remove(slower)
                tried[-1] = faster
            return slowed(tried, key)

        def step_down(stage, values, label, settings, key="gen_tps", baseline=None,
                      stop_on_failure=False):
            tried = [baseline] if baseline else []
            for value in values:
                overrides, runner, note = settings(value)
                result = measure(stage, label(value), overrides, runner, note)
                if result is None:
                    if stop_on_failure:
                        break
                    continue
                tried.append(result)
                if confirm(tried, result, lambda: measure(stage, label(value) + " (again)",
                                                          overrides, runner, note), key):
                    break

        # 1. Threads, with Ollama choosing GPU layers and batch.
        step_down("threads", threads, lambda n: f"{n} threads",
                  lambda n: ({"num_thread": n}, None, None))

        best = pick_best([c for c in configs if c["stage"] == "threads"], "gen_tps")
        if not best:
            return {"kind": "ollama", "configs": configs, "recommended": {}}

        # 2. GPU layers, stepped up until the card overflows and writing
        # slows. Each count's GPU memory is worked out the way Athena
        # turns the slider into layers, for the slider after Apply.
        shape = layout(model)
        if shape:
            tried = []
            for layers in layer_steps_up(shape, hardware.get("vram_gb")):
                overrides = {"num_thread": best["threads"], "num_gpu": layers}
                note = {"vram_gb": round(gpu_need_gb(shape, layers), 2)}
                result = measure("vram", f"{layers} GPU layers", overrides, note=note)
                if result is None:
                    break
                tried.append(result)
                if confirm(tried, result, lambda: measure(
                        "vram", f"{layers} GPU layers (again)", overrides, note=note), "gen_tps"):
                    break

        partial = recommend_ollama(configs)

        def settled(extra=None):
            overrides = {"num_thread": partial["threads"]}
            if partial.get("num_gpu") is not None:
                overrides["num_gpu"] = partial["num_gpu"]
            if partial.get("num_batch"):
                overrides["num_batch"] = partial["num_batch"]
            return {**overrides, **(extra or {})}

        # 3. Batch size, at the best threads and GPU memory so far.
        step_down("batch", OLLAMA_BATCHES, lambda n: f"batch {n}",
                  lambda n: (settled({"num_batch": n}), None, None), key="prompt_tps")

        partial = recommend_ollama(configs)

        # 4 and 5. Cores, then RAM, on Ollama's runner process. Ollama has no
        # setting for either; see limit_runner.
        # Each starts from a fresh run with the limit off: speed drifts a
        # few percent over a benchmark (gemma3:4b ran 74 tok/s in the batch
        # stage and 70 for every run after), and an earlier number would
        # make every step look slower.
        if runner_limits.supported():
            steps = core_steps(hardware, partial["threads"])
            if steps:
                base = measure("cores", "all cores", settled())
                step_down("cores", steps, lambda n: f"{n} cores",
                          lambda n: (settled(), {"cores": n}, None), baseline=base,
                          stop_on_failure=True)

            partial = recommend_ollama(configs)
            cores = partial.get("cores")
            steps = ram_steps(hardware.get("ram_gb"))
            if steps:
                base = measure("ram", "no RAM cap", settled(),
                               {"cores": cores} if cores else None)
                step_down("ram", steps, lambda n: f"RAM {n:g} GB",
                          lambda n: (settled(), {"cores": cores, "ram_gb": n}, None),
                          baseline=base, stop_on_failure=True)

        return {"kind": "ollama", "configs": configs, "recommended": recommend_ollama(configs)}

    def _run_llama_bench(self, command, ram_gb=None, cores=None) -> list:
        """Rows from one llama-bench run, optionally on fewer cores or under
        a RAM cap.

        Raises RuntimeError if either can't be set here.
        """

        log = open(WORKSPACE_DIR / "llama-bench.log", "ab")
        started = time.time()
        try:
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for wanted, limit in ((cores, runner_limits.set_affinity), (ram_gb, apply_ram_cap)):
                if not wanted:
                    continue
                ok, message = limit(self._process.pid, wanted)
                if not ok:
                    self._process.terminate()
                    self._process.communicate()
                    raise RuntimeError(message)
            output, _ = self._process.communicate(timeout=4 * 3600)
        finally:
            log.close()
            self._process = None

        self._check_stop()
        rows = parse_llama_bench(output.decode("utf-8", errors="replace"))
        for row in rows:
            row["ram_gb"] = ram_gb
            row["cores"] = cores
        ended = time.time()
        self.record({"kind": "llama-bench", "step": self.state.get("step"),
                     "command": [str(c) for c in command], "cores": cores, "ram_gb": ram_gb,
                     "wall_seconds": round(ended - started, 1), "rows": rows,
                     "started": started, "ended": ended}, started, ended)
        return rows

    def _bench_writer(self, writer, hardware, threads) -> list:
        label = writer["label"]

        def run(step, threads_, ubatches, flash, n_prompt=0, n_gen=16, ram_gb=None, cores=None):
            self._check_stop()
            self.state["step"] = f"{label}: {step} (a long wait)"
            try:
                return self._run_llama_bench(writer_command(
                    writer["exe"], writer["model_path"], threads_, ubatches,
                    flash=flash, n_prompt=n_prompt, n_gen=n_gen), ram_gb=ram_gb, cores=cores)
            finally:
                self.state["done"] += 1

        def writing(rows):
            return [r for r in rows if r["n_gen"] and not r["n_prompt"]]

        def confirmed(tried, found, again):
            """`found`, or a faster re-run of it if it looked slower."""
            if not found or not slowed(tried + found, "tps"):
                return found
            self.state["total"] += 1
            repeat = again()
            if repeat and (repeat[0].get("tps") or 0) > (found[0].get("tps") or 0):
                return repeat
            return found

        # 1. Flash attention, both ways, at every thread.
        rows = run("flash attention", [threads[0]], [512], ("on", "off"))
        flash = ("on",) if recommend_writer(rows).get("flash_attn", True) else ("off",)
        wanted = flash[0] == "on"

        # 2. Threads, stepping down until writing slows.
        for count in threads[1:]:
            tried = [r for r in writing(rows) if r["flash_attn"] == wanted]
            found = run(f"{count} threads", [count], [512], flash)
            found = confirmed(tried, found,
                              lambda: run(f"{count} threads (again)", [count], [512], flash))
            rows += found
            if slowed(tried + found, "tps"):
                break

        best_threads = recommend_writer(rows).get("threads") or threads[0]
        baseline = [r for r in writing(rows) if r["threads"] == best_threads
                    and r["flash_attn"] == wanted][:1]

        def limited(name, values, step, limits):
            """Step one limit down from the unlimited baseline."""
            nonlocal rows
            tried = list(baseline)
            for value in values:
                try:
                    found = run(step(value), [best_threads], [512], flash, **limits(value))
                    found = confirmed(tried, found, lambda: run(
                        step(value) + " (again)", [best_threads], [512], flash, **limits(value)))
                except RuntimeError as error:
                    print(f"[BENCHMARK] skipping the {name} step: {error}")
                    break
                rows += found
                tried += found
                if slowed(tried, "tps"):
                    break

        # 3. Cores, then 4. RAM (on the chosen cores).
        limited("cores", core_steps(hardware, best_threads), lambda n: f"{n} cores",
                lambda n: {"cores": n})
        cores = recommend_writer(rows).get("cores")
        limited("RAM", ram_steps(hardware.get("ram_gb")), lambda n: f"RAM {n:g} GB",
                lambda n: {"cores": cores, "ram_gb": n})

        # 5. Reading a long prompt: batch size, largest first.
        reading = []
        for ubatch in (2048, 512):
            found = run(f"batch {ubatch}", [best_threads], [ubatch], flash, n_prompt=2048, n_gen=0)
            rows += found
            reading += found
            if slowed(reading, "tps"):
                break

        return rows

    def _bench_mode(self, mode, env, hardware, client) -> dict:
        """Step a mode's caps through complete answers to MODE_PROBE.

        `env` holds what this needs from Athena: make_agent(mode),
        main_model(mode), models(mode), profile(model), floors(mode),
        start_turn(), set_auto_layers(bool), on_fresh(), observers (a list
        that gets a callback for every Ollama call) and labels.
        """

        label = (env.get("labels") or {}).get(mode, mode)
        main = env["main_model"](mode)
        profile = env["profile"](main)
        floors = env["floors"](mode)
        entries, calls = [], []

        def observe(model, options, response, started, ended):
            calls.append({
                "model": model, "num_gpu": options.get("num_gpu"), "num_thread": options.get("num_thread"),
                "prompt_tokens": response.get("prompt_eval_count"),
                "prompt_seconds": round((response.get("prompt_eval_duration") or 0) / 1e9, 3),
                "output_tokens": response.get("eval_count"),
                "output_seconds": round((response.get("eval_duration") or 0) / 1e9, 3),
                "load_seconds": round((response.get("load_duration") or 0) / 1e9, 3),
                "started": started, "ended": ended,
            })

        tuning.OVERRIDE = {}
        resource_limits._current = dict(resource_limits.DEFAULTS)
        env["observers"].append(observe)
        try:
            self.state["step"] = f"{label}: loading"
            unload_all(client)
            agent = env["make_agent"](mode)

            def ask(stage, setting, caps, forced=None, auto=True, fresh=False):
                self._check_stop()
                self.state["step"] = f"{label}: {setting}"
                if fresh:
                    unload_all(client)
                    env["on_fresh"]()
                resource_limits._current = {**resource_limits.DEFAULTS, **caps}
                tuning.OVERRIDE = {main: {"num_gpu": forced}} if forced is not None else {}
                env["set_auto_layers"](auto)
                calls.clear()
                agent.new_conversation()
                env["start_turn"]()

                started, error = time.time(), None
                try:
                    answer = agent.respond(MODE_PROBE)
                except Exception as exc:
                    answer, error = "", f"{type(exc).__name__}: {exc}"
                ended = time.time()

                written = sum(c["output_tokens"] or 0 for c in calls)
                seconds = sum(c["output_seconds"] or 0 for c in calls)
                entry = {"stage": stage, "setting": setting, "caps": dict(caps), "layers": forced,
                         "auto_layers": auto, "write_tps": round(written / seconds, 2) if seconds else None,
                         "output_tokens": written, "model_calls": len(calls),
                         "wall_seconds": round(ended - started, 2), "error": error}
                self.record({"kind": "mode", "mode": mode, **entry, "question": MODE_PROBE,
                             "answer": answer, "calls": list(calls), "started": started, "ended": ended},
                            started, ended)
                entries.append(entry)
                self.state["done"] += 1
                return entry

            def again(entry, *args, **kwargs):
                self.state["total"] += 1
                repeat = ask(*args, **kwargs)
                repeat["value"] = entry["value"]
                return repeat

            def measure_step(stage, label, step_caps, forced, value, tried):
                """One setting: run once, or two or three times when the
                first run is slow or near the line (see runs_for); its
                speed is the median of those runs."""
                runs = [ask(stage, label, step_caps, forced)]
                runs[0]["value"] = value
                best = max([t.get("write_tps") or 0 for t in tried] + [runs[0].get("write_tps") or 0])
                for number in range(2, runs_for(runs[0].get("write_tps"), best) + 1):
                    runs.append(again(runs[0], stage, f"{label} (run {number})", step_caps, forced))
                speeds = [r["write_tps"] for r in runs if r.get("write_tps")]
                return {**runs[0], "write_tps": statistics.median(speeds) if speeds else None}

            def step(stage, values, setting, caps_for, forced=None, baseline=None):
                tried = [baseline] if baseline else []
                for value in values:
                    tried.append(measure_step(stage, setting(value), caps_for(value), forced, value, tried))
                    if slowed(tried, "write_tps"):
                        break

            # 1. Threads, from every thread down.
            step("threads", thread_steps(hardware, floor=floors["cpu_threads"]),
                 lambda n: f"{n} threads", lambda n: {"cpu_threads": n})
            rec = recommend_mode(entries, profile)
            if not rec:
                return {"kind": "mode", "main": main, "models": sorted(env["models"](mode)),
                        "configs": entries, "recommended": {}}
            caps = {"cpu_threads": rec["threads"]}

            # 2. GPU layers: Ollama's own split and Athena's whole-card
            # default, each from a fresh load, then the main model's layers
            # stepped up until the card overflows.
            ask("gpu", "Ollama's split", caps, auto=False, fresh=True)["value"] = "ollama"
            ask("gpu", "whole card", caps, fresh=True)["value"] = "default"
            if profile:
                tried = []
                for layers in layer_steps_up(profile, hardware.get("vram_gb")):
                    tried.append(measure_step("gpu", f"{layers} GPU layers", caps, layers, layers, tried))
                    if slowed(tried, "write_tps"):
                        break
            rec = recommend_mode(entries, profile)
            forced = rec.get("gpu_layers")

            # 3. Cores, then 4. RAM, each from a run without that limit.
            cores = core_steps(hardware, rec["threads"])
            if cores:
                base = ask("cores", "all cores", caps, forced)
                base["value"] = None
                step("cores", cores, lambda c: f"{c} cores", lambda c: {**caps, "cpu_cores": c}, forced, base)
            rec = recommend_mode(entries, profile)
            if rec.get("cores"):
                caps["cpu_cores"] = rec["cores"]

            rams = ram_steps(hardware.get("ram_gb"), floor=floors.get("ram_gb", MIN_RAM_GB))
            if rams:
                base = ask("ram", "no RAM cap", caps, forced)
                base["value"] = None
                step("ram", rams, lambda r: f"RAM {r:g} GB", lambda r: {**caps, "ram_gb": r}, forced, base)

            return {"kind": "mode", "main": main, "models": sorted(env["models"](mode)),
                    "configs": entries, "recommended": recommend_mode(entries, profile)}
        finally:
            env["observers"].remove(observe)
            tuning.OVERRIDE = None
            resource_limits._current = None
            env["set_auto_layers"](True)

    def _run(self, models, hardware, threads, include_writer, writer, client,
             base_options, before_writer, hold, release, layout, modes=(), mode_env=None):

        results = load_results()
        # Of earlier results, only the writer's is kept: models measured on
        # their own by earlier versions are dropped.
        measured = {name: data for name, data in (results.get("models") or {}).items()
                    if isinstance(data, dict) and data.get("kind") == "llama.cpp"}
        measured_modes = dict(results.get("modes") or {})

        try:
            self.open_log()
            self.state["log_dir"] = str(self.log_dir)
            self.record({"kind": "start", "hardware_info": hardware, "models": list(models),
                         "writer": (writer or {}).get("label") if include_writer else None})

            if hold:
                hold()

            for mode in modes:
                measured_modes[mode] = self._bench_mode(mode, mode_env, hardware, client)
                _save_results({**results, "run_at": datetime.now().isoformat(timespec="minutes"),
                               "models": measured, "modes": measured_modes})

            for model in models:
                measured[model] = self._bench_model(client, model, threads, base_options, layout,
                                                    hardware)

            # Kept before the writer's long run, so a failure there can't
            # lose these.
            if models:
                _save_results({**results, "run_at": datetime.now().isoformat(timespec="minutes"),
                               "models": measured, "modes": measured_modes})

            if include_writer and writer:
                self._check_stop()

                if before_writer:
                    before_writer()

                rows = self._bench_writer(writer, hardware, threads)

                if not rows:
                    raise RuntimeError("llama-bench produced no results; see workspace/llama-bench.log")

                measured[writer["label"]] = {
                    "kind": "llama.cpp",
                    "configs": rows,
                    "recommended": recommend_writer(rows),
                }

            results = {
                "run_at": datetime.now().isoformat(timespec="minutes"),
                "hardware": {k: hardware.get(k) for k in
                             ("cpu", "cpu_threads", "cpu_physical", "gpu", "vram_gb", "ram_gb")},
                "models": measured,
                "modes": share_gpu_layers(measured_modes),
            }
            _save_results(results)
            self.record({"kind": "finish", "recommended": {
                name: data.get("recommended") for name, data in {**measured, **results["modes"]}.items()}})
            self.state["done"] = self.state["total"]
            self.state["step"] = "Finished"

        except InterruptedError:
            self.state["step"] = "Stopped"

        except Exception as error:
            print(f"[BENCHMARK] failed: {error}")
            self.state["error"] = str(error)
            self.state["step"] = "Failed"

        finally:
            self._process = None
            self.close_log()
            self.state["running"] = False
            # Leave nothing loaded with benchmark settings.
            if client is not None:
                unload_all(client)
            if release:
                release()


RUNNER = BenchmarkRunner()
