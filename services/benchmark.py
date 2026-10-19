"""
Benchmark: the least of each resource a model needs to run at full speed.

Each setting starts at the most this machine has and steps down until the
model slows by more than 5%; the lowest value before that is recommended.
Whatever is not needed is left free for the user's other programs. One
setting at a time, each winner carried into the next:

    Ollama models
      1. threads      every thread, then fewer, down to 4
      2. GPU layers   Ollama's own choice, then 2, 4, 8... fewer, each
                      against the speed Ollama gets placing layers itself
      3. batch size   1024, 512, 256 prompt tokens at once, by reading speed

    Ultra's writer (llama.cpp's own llama-bench)
      1. flash attention, on and off, at every thread
      2. threads      stepping down as above
      3. RAM          no cap, then 75%, 50%, 25% of the machine's RAM
      4. batch size   2048 then 512, by reading a 2048-token prompt

More is not always faster: on this 8-core, 16-thread laptop gpt-oss:20b
wrote 16 tok/s with 4 threads and 13.5 with 16, since a model split
between GPU and CPU is limited by memory bandwidth. So the step down
carries on while speed holds, and stops only once it falls.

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
from services.resource_limits import MIN_CPU_THREADS, MIN_RAM_GB, apply_ram_cap


RESULTS_FILE = WORKSPACE_DIR / "benchmark.json"

# Tokens written per measurement: enough for a stable rate, few enough
# that a CPU-bound model still finishes in seconds.
GEN_TOKENS = 64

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
    "Read the following notes and summarise them in three sentences.\n\n"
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
            "ram_gb": None,
            "n_prompt": item.get("n_prompt") or 0,
            "n_gen": item.get("n_gen") or 0,
            "tps": item.get("avg_ts"),
        })

    return rows


def recommend_writer(rows: list) -> dict:
    """Threads and flash attention by writing; RAM by writing at those;
    batch size by reading."""

    writing = [r for r in rows if r["n_gen"] and not r["n_prompt"]]
    reading = [r for r in rows if r["n_prompt"] and not r["n_gen"]]

    recommended = {}

    best_writing = pick_best([r for r in writing if r.get("ram_gb") is None], "tps", prefer="threads")
    if best_writing:
        recommended["threads"] = best_writing["threads"]
        recommended["flash_attn"] = best_writing["flash_attn"]

        # The smallest RAM cap that still writes at full speed; no cap
        # (None) stands for all of it.
        same = [r for r in writing if r["threads"] == best_writing["threads"]
                and r["flash_attn"] == best_writing["flash_attn"] and r.get("tps")]
        top = max(r["tps"] for r in same)
        capped = [r for r in same if r.get("ram_gb") and r["tps"] >= top * (1 - TOLERANCE)]
        if capped:
            recommended["ram_gb"] = min(r["ram_gb"] for r in capped)

    # Reading at the flash-attention setting writing chose, where measured.
    same_fa = [r for r in reading if r["flash_attn"] == recommended.get("flash_attn")]
    best_reading = pick_best(same_fa or reading, "tps", prefer="ubatch")
    if best_reading:
        recommended["ubatch"] = best_reading["ubatch"]

    return recommended


def recommend_ollama(configs: list) -> dict:
    """Threads, then GPU layers, then batch size, from staged measurements."""

    recommended = {}

    best = pick_best([c for c in configs if c.get("stage") == "threads"], "gen_tps")
    if not best:
        return recommended
    recommended["threads"] = best["threads"]

    # The fewest GPU layers that write as fast as Ollama's own choice.
    # Forcing a layer count can be slower than Ollama's own placement
    # (gpt-oss:20b wrote 22 tok/s at the 11 layers Ollama appeared to use,
    # 29 left to itself), so its choice stands unless one keeps up.
    gpu_stage = [c for c in configs if c.get("stage") == "gpu"
                 and c["threads"] == best["threads"] and c.get("gen_tps")]
    if gpu_stage:
        top = max([best["gen_tps"]] + [c["gen_tps"] for c in gpu_stage])
        keeps_up = [c for c in gpu_stage if c["gen_tps"] >= top * (1 - TOLERANCE)]
        if keeps_up:
            recommended["num_gpu"] = min(c["num_gpu"] for c in keeps_up)

    # Batch size: the smallest that reads at full speed, among batches
    # that also write within 5% of the best writing speed seen here.
    batch_stage = [c for c in configs if c.get("stage") in ("gpu", "batch", "threads")
                   and c["threads"] == best["threads"]
                   and c.get("num_gpu") == recommended.get("num_gpu")]
    top_writing = max((c["gen_tps"] or 0) for c in batch_stage) if batch_stage else 0
    fast_enough = [c for c in batch_stage if (c["gen_tps"] or 0) >= top_writing * (1 - TOLERANCE)]
    best_batch = pick_best(fast_enough, "prompt_tps", prefer="num_batch", default=DEFAULT_BATCH)
    if best_batch and best_batch.get("num_batch") not in (None, DEFAULT_BATCH):
        recommended["num_batch"] = best_batch["num_batch"]

    return recommended


def describe(recommended: dict) -> str:
    """A recommendation in words, for logs and the panel."""

    parts = []
    if recommended.get("threads"):
        parts.append(f"{recommended['threads']} threads")
    if recommended.get("num_gpu") is not None:
        parts.append(f"{recommended['num_gpu']} GPU layers")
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


def bench_ollama(client, model: str, overrides: dict, base_options: dict) -> dict:
    """Writing and reading speed for one Ollama model with these settings.

    `overrides` holds num_thread and, optionally, num_gpu and num_batch.
    Each measurement starts with nothing else in memory.
    """

    options = {**base_options, **overrides, "temperature": 0, "seed": 1}
    extra = {"think": False} if model.startswith("qwen3") else {}

    unload_all(client)

    # Loads the model with these options (each of them restarts Ollama's
    # runner), so the measured call below includes no loading time.
    client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                options={**options, "num_predict": 1}, keep_alive="5m", **extra)

    # A different first line for each run, so the prompt is read afresh
    # rather than served from the cache of a previous run.
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": f"Run {time.time_ns()}.\n{PROMPT}"}],
        options={**options, "num_predict": GEN_TOKENS},
        # Unloaded straight after, so the next measurement starts clean.
        keep_alive=0,
        **extra,
    )

    def rate(count, nanoseconds):
        return round(count / (nanoseconds / 1e9), 2) if count and nanoseconds else None

    return {
        "threads": overrides.get("num_thread"),
        "num_gpu": overrides.get("num_gpu"),
        "num_batch": overrides.get("num_batch"),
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
        self.state = {"running": False, "step": "", "done": 0, "total": 0,
                      "error": None, "started_at": None}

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
            per_model = len(threads) + 4 + len(OLLAMA_BATCHES)
            writer_steps = (1 + len(threads) + len(RAM_FRACTIONS) + 2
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

    def _bench_model(self, client, model, threads, base_options, layout) -> dict:
        configs = []

        def measure(stage, label, overrides):
            self._check_stop()
            self.state["step"] = f"{model}: {label}"
            result = None
            try:
                result = bench_ollama(client, model, overrides, base_options(model))
                result["stage"] = stage
                configs.append(result)
            except Exception as error:
                print(f"[BENCHMARK] {model} ({label}) failed: {error}")
            self.state["done"] += 1
            return result

        def step_down(stage, values, label, overrides, key="gen_tps", baseline=None):
            tried = [baseline] if baseline else []
            for value in values:
                result = measure(stage, label(value), overrides(value))
                if result:
                    tried.append(result)
                    if slowed(tried, key):
                        break

        # 1. Threads, with Ollama choosing GPU layers and batch.
        step_down("threads", threads, lambda n: f"{n} threads", lambda n: {"num_thread": n})

        best = pick_best([c for c in configs if c["stage"] == "threads"], "gen_tps")
        if not best:
            return {"kind": "ollama", "configs": configs, "recommended": {}}

        # 2. GPU layers, from Ollama's own choice down. Its choice is read
        # from a clean load at the best threads.
        self.state["step"] = f"{model}: reading its GPU split"
        unload_all(client)
        try:
            client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                        options={**base_options(model), "num_thread": best["threads"],
                                 "num_predict": 1}, keep_alive="1m",
                        **({"think": False} if model.startswith("qwen3") else {}))
        except Exception as error:
            print(f"[BENCHMARK] {model}: could not load to read its GPU split: {error}")
        size, size_vram = loaded_size(client, model)
        shape = layout(model)
        start = current_layers(shape[0] if shape else 0, size, size_vram or 0)
        # Measured against Ollama's own choice at the best threads, so a
        # forced count that is already slower ends the step down at once.
        step_down("gpu", layer_steps(start), lambda n: f"{n} GPU layers",
                  lambda n: {"num_thread": best["threads"], "num_gpu": n}, baseline=best)

        partial = recommend_ollama(configs)

        # 3. Batch size, at the best threads and GPU layers so far.
        def batch_overrides(batch):
            overrides = {"num_thread": partial["threads"], "num_batch": batch}
            if partial.get("num_gpu") is not None:
                overrides["num_gpu"] = partial["num_gpu"]
            return overrides

        step_down("batch", OLLAMA_BATCHES, lambda n: f"batch {n}", batch_overrides,
                  key="prompt_tps")

        return {"kind": "ollama", "configs": configs, "recommended": recommend_ollama(configs)}

    def _run_llama_bench(self, command, ram_gb=None) -> list:
        """Rows from one llama-bench run, optionally under a RAM cap.

        Raises RuntimeError if the RAM cap can't be set here.
        """

        log = open(WORKSPACE_DIR / "llama-bench.log", "ab")
        try:
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if ram_gb:
                ok, message = apply_ram_cap(self._process.pid, ram_gb)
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
        return rows

    def _bench_writer(self, writer, hardware, threads) -> list:
        label = writer["label"]

        def run(step, threads_, ubatches, flash, n_prompt=0, n_gen=16, ram_gb=None):
            self._check_stop()
            self.state["step"] = f"{label}: {step} (a long wait)"
            try:
                return self._run_llama_bench(writer_command(
                    writer["exe"], writer["model_path"], threads_, ubatches,
                    flash=flash, n_prompt=n_prompt, n_gen=n_gen), ram_gb=ram_gb)
            finally:
                self.state["done"] += 1

        def writing(rows, ram_gb=None):
            return [r for r in rows if r["n_gen"] and not r["n_prompt"]
                    and r.get("ram_gb") == ram_gb]

        # 1. Flash attention, both ways, at every thread.
        rows = run("flash attention", [threads[0]], [512], ("on", "off"))
        flash = ("on",) if recommend_writer(rows).get("flash_attn", True) else ("off",)
        wanted = flash[0] == "on"

        # 2. Threads, stepping down until writing slows.
        for count in threads[1:]:
            rows += run(f"{count} threads", [count], [512], flash)
            if slowed([r for r in writing(rows) if r["flash_attn"] == wanted], "tps"):
                break

        best_threads = recommend_writer(rows).get("threads") or threads[0]

        # 3. RAM: no cap (measured above), then less and less.
        baseline = [r for r in writing(rows) if r["threads"] == best_threads
                    and r["flash_attn"] == wanted]
        tried = list(baseline[:1])
        for cap in ram_steps(hardware.get("ram_gb")):
            try:
                found = run(f"RAM {cap:g} GB", [best_threads], [512], flash, ram_gb=cap)
            except RuntimeError as error:
                print(f"[BENCHMARK] skipping the RAM step: {error}")
                break
            rows += found
            tried += found
            if slowed(tried, "tps"):
                break

        # 4. Reading a long prompt: batch size, largest first.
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
            if hold:
                hold()

            for model in models:
                measured[model] = self._bench_model(client, model, threads, base_options, layout)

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
            self.state["running"] = False
            # Leave nothing loaded with benchmark settings.
            if client is not None:
                unload_all(client)
            if release:
                release()


RUNNER = BenchmarkRunner()
