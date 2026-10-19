"""
Benchmark: the least of each resource a model needs to run at full speed.

Each resource starts at the most this machine has and steps down until
the model slows by more than 5%; the lowest value before that is
recommended, and the rest is left free for the user's other programs.
One resource at a time, each winner carried into the next:

    Ollama models
      1. threads      every thread, then fewer, down to 4
      2. GPU memory   what keeps every layer on the GPU (or the whole
                      card), then 1 GB less at a time, against the speed
                      Ollama gets placing layers itself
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
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from config import WORKSPACE_DIR
import math

from services import runner_limits
from services.telemetry import Telemetry
from services.resource_limits import (MIN_CPU_THREADS, MIN_RAM_GB, MIN_VRAM_GB,
                                      apply_ram_cap, full_gpu_gb, gpu_layers)


RESULTS_FILE = WORKSPACE_DIR / "benchmark.json"
RUNS_DIR = WORKSPACE_DIR / "benchmark_runs"

# Tokens written per measurement. 64 finished in about a second on the
# small models, too short for a stable rate; 256 takes 3-10 seconds.
GEN_TOKENS = 256

# Slower than the fastest by more than this counts as slowing down;
# within it, the lighter setting is preferred.
TOLERANCE = 0.05

# Prompt batch sizes tried for Ollama models, largest first (512 is
# Ollama's default).
OLLAMA_BATCHES = (1024, 512, 256)
DEFAULT_BATCH = 512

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


def current_layers(total_layers: int, size: int, size_vram: int):
    """How many layers Ollama put on the GPU, from how much of the model
    sits in VRAM; None if that can't be told."""

    if not total_layers or not size:
        return None

    layers = total_layers + 1   # the output layer counts as one more
    if (size_vram or 0) >= size * 0.98:
        return layers
    return max(0, min(layers, round(layers * (size_vram or 0) / size)))


def layer_steps(current: int) -> list:
    """GPU layer counts to try: Ollama's choice, then 2, 4, 8... fewer."""

    if current is None:
        return []

    steps, drop = [current], 2
    while current - drop > 0:
        steps.append(current - drop)
        drop *= 2
    if current > 0:
        steps.append(0)
    return steps


def vram_steps(size_gb: float, vram_total, floor: float = MIN_VRAM_GB) -> list:
    """GPU memory caps to try, most first: from what keeps every layer
    on the GPU (or just under the whole card, which is no cap), 1 GB at
    a time down to the floor."""

    if not size_gb or not vram_total:
        return []

    top = min(full_gpu_gb(size_gb), vram_total - 0.5)
    cap, steps = math.floor(top * 2) / 2, []
    while cap >= floor:
        steps.append(cap)
        cap -= 1.0
    return steps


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

    # GPU memory: the least that writes as fast as Ollama's own placement
    # (gpt-oss:20b wrote 22 tok/s with a forced layer count, 29 left to
    # itself, so its own choice stands unless a cap keeps up).
    vram_rows = [c for c in configs if c.get("stage") == "vram"
                 and c["threads"] == best["threads"] and c.get("gen_tps")]
    gpu_rows = [c for c in configs if c.get("stage") == "gpu"
                and c["threads"] == best["threads"] and c.get("gen_tps")]
    if vram_rows:
        top = max([best["gen_tps"]] + [c["gen_tps"] for c in vram_rows])
        chosen = lowest_keeping_up(vram_rows, "vram_gb", top)
        if chosen:
            recommended["num_gpu"] = chosen["num_gpu"]
            recommended["vram_gb"] = chosen["vram_gb"]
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


def describe(recommended: dict) -> str:
    """A recommendation in words, for logs and the panel."""

    parts = []
    if recommended.get("threads"):
        parts.append(f"{recommended['threads']} threads")
    if recommended.get("vram_gb"):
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
              hold=None, release=None, layout=None) -> bool:
        """Begin a run. False if one is already going.

        `hold`/`release` take and give back Athena's turn lock around the
        whole run, so no reply competes with the benchmark for the GPU.
        `layout(model)` gives (layers, size_gb) for the GPU-layer stage.
        """

        with self._lock:
            if self.state["running"]:
                return False

            threads = thread_steps(hardware)
            # The most there could be: each step down stops once speed falls.
            per_model = 2 * len(threads) + 6 + len(OLLAMA_BATCHES) + len(RAM_FRACTIONS)
            writer_steps = (1 + 2 * len(threads) + len(RAM_FRACTIONS) + 2
                            if include_writer and writer else 0)
            total = len(models) * per_model + writer_steps
            self._stop.clear()
            self.state = {"running": True, "step": "Starting", "done": 0, "total": total,
                          "error": None, "started_at": time.time()}

        thread = threading.Thread(
            target=self._run,
            args=(models, hardware, threads, include_writer, writer, ollama_client,
                  base_options or (lambda model: {}), before_writer, hold, release,
                  layout or (lambda model: None)),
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

        # 2. GPU memory, 1 GB less at a time. Each cap becomes a layer count
        # the way Athena turns the slider into one; caps that give the same
        # count as the one above run the same, so they aren't measured again.
        shape = layout(model)
        if shape:
            layers, size_gb = shape
            tried, last = [best], None
            for cap in vram_steps(size_gb, hardware.get("vram_gb")):
                on_gpu = gpu_layers(layers, size_gb, cap, None, hardware or None)
                if last is not None and last["num_gpu"] == on_gpu:
                    last = {**last, "vram_gb": cap}
                    configs.append(last)
                    continue
                overrides = {"num_thread": best["threads"], "num_gpu": on_gpu}
                result = measure("vram", f"{cap:g} GB GPU memory", overrides,
                                 note={"vram_gb": cap})
                if result is None:
                    break
                tried.append(result)
                stop = confirm(tried, result, lambda: measure(
                    "vram", f"{cap:g} GB GPU memory (again)", overrides,
                    note={"vram_gb": cap}), "gen_tps")
                last = tried[-1]
                if stop:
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

    def _run(self, models, hardware, threads, include_writer, writer, client,
             base_options, before_writer, hold, release, layout):

        results = load_results()
        measured = dict(results.get("models") or {})

        try:
            self.open_log()
            self.state["log_dir"] = str(self.log_dir)
            self.record({"kind": "start", "hardware_info": hardware, "models": list(models),
                         "writer": (writer or {}).get("label") if include_writer else None})

            if hold:
                hold()

            for model in models:
                measured[model] = self._bench_model(client, model, threads, base_options, layout,
                                                    hardware)

            # Kept before the writer's long run, so a failure there can't
            # lose these.
            if models:
                _save_results({**results, "run_at": datetime.now().isoformat(timespec="minutes"),
                               "models": measured})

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
            }
            _save_results(results)
            self.record({"kind": "finish", "recommended": {
                name: data.get("recommended") for name, data in measured.items()}})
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
