"""
Benchmark: find the fastest settings for each model on this machine.

What runs fastest depends on the hardware, and not always the obvious
way. On this 8-core, 16-thread laptop, gpt-oss:20b wrote 17% faster with
4 threads than with 16, because a model split between GPU and CPU is
limited by memory bandwidth and extra threads only fight over it. So
every setting that matters is measured rather than guessed, one at a
time, each winner carried into the next stage:

    Ollama models
      1. threads      half the cores, one per core, every thread
      2. GPU layers   only for models that don't fit entirely on the GPU:
                      a few layers either side of Ollama's own choice,
                      which is cautious and sometimes leaves room unused
      3. batch size   how many prompt tokens are processed at once; it
                      mostly changes reading speed and GPU memory use

    Ultra's writer (llama.cpp's own llama-bench)
      1. threads and flash attention, by writing speed
      2. batch size (and flash attention) by reading a 2048-token prompt:
         a larger batch reads a long prompt in fewer passes over a model
         that lives on the SSD

Writing speed decides threads, GPU layers and flash attention; reading
speed decides batch size, as long as writing is no more than 5% slower.
Near-ties (within 5%) go to the lighter choice: fewer threads, Ollama's
own layer count, the default batch.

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


RESULTS_FILE = WORKSPACE_DIR / "benchmark.json"

# Tokens written per measurement: enough for a stable rate, few enough
# that a CPU-bound model still finishes in seconds.
GEN_TOKENS = 64

# Within this fraction of the fastest, the lighter setting is preferred.
TOLERANCE = 0.05

# Prompt batch sizes tried for Ollama models (512 is Ollama's default).
OLLAMA_BATCHES = (256, 512, 1024)
DEFAULT_BATCH = 512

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

def thread_candidates(hw: dict) -> list:
    """Thread counts worth trying: half the cores, one per core, all threads."""

    threads = hw.get("cpu_threads") or 1
    physical = hw.get("cpu_physical") or max(1, threads // 2)

    return sorted({max(1, physical // 2), physical, threads})


def gpu_layer_candidates(total_layers: int, size: int, size_vram: int) -> list:
    """GPU layer counts to try around Ollama's choice, or [] if it all fits.

    Ollama's choice is estimated from how much of the loaded model sits in
    VRAM. A model entirely on the GPU has nothing to tune.
    """

    if not total_layers or not size or size_vram >= size * 0.98:
        return []

    layers = total_layers + 1   # the output layer counts as one more
    current = round(layers * size_vram / size)

    return sorted({
        n for n in (current - 4, current + 2, current + 4)
        if 0 <= n <= layers and n != current
    })


def pick_best(configs: list, key: str, prefer: str = "threads", default=None):
    """The config with the highest `key`; near-ties go to the lighter one.

    Lighter means the smaller `prefer` value, except that a config whose
    `prefer` is None (Ollama choosing for itself) or equals `default`
    wins any near-tie outright.
    """

    usable = [c for c in configs if c.get(key)]

    if not usable:
        return None

    best = max(c[key] for c in usable)
    close = [c for c in usable if c[key] >= best * (1 - TOLERANCE)]

    def lightness(c):
        value = c.get(prefer)
        if value is None or value == default:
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
            "n_prompt": item.get("n_prompt") or 0,
            "n_gen": item.get("n_gen") or 0,
            "tps": item.get("avg_ts"),
        })

    return rows


def recommend_writer(rows: list) -> dict:
    """Threads and flash attention by writing; batch size by reading."""

    writing = [r for r in rows if r["n_gen"] and not r["n_prompt"]]
    reading = [r for r in rows if r["n_prompt"] and not r["n_gen"]]

    recommended = {}

    best_writing = pick_best(writing, "tps", prefer="threads")
    if best_writing:
        recommended["threads"] = best_writing["threads"]
        recommended["flash_attn"] = best_writing["flash_attn"]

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

    gpu_stage = [c for c in configs if c.get("stage") in ("threads", "gpu")
                 and c["threads"] == best["threads"]]
    best_gpu = pick_best(gpu_stage, "gen_tps", prefer="num_gpu")
    if best_gpu and best_gpu.get("num_gpu") is not None:
        recommended["num_gpu"] = best_gpu["num_gpu"]

    # Batch size: the fastest reading, among batches that write within 5%
    # of the best writing speed seen for this model.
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

            threads = thread_candidates(hardware)
            # An estimate: the GPU stage only runs for models that need it.
            per_model = len(threads) + len(OLLAMA_BATCHES) - 1 + 3
            total = len(models) * per_model + (2 if include_writer and writer else 0)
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
            try:
                result = bench_ollama(client, model, overrides, base_options(model))
                result["stage"] = stage
                configs.append(result)
            except Exception as error:
                print(f"[BENCHMARK] {model} ({label}) failed: {error}")
            self.state["done"] += 1

        # 1. Threads, with Ollama choosing GPU layers and batch.
        for count in threads:
            measure("threads", f"{count} threads", {"num_thread": count})

        best = pick_best([c for c in configs if c["stage"] == "threads"], "gen_tps")
        if not best:
            return {"kind": "ollama", "configs": configs, "recommended": {}}

        # 2. GPU layers, if the model doesn't fit entirely on the GPU. Its
        # own layer choice is read from a clean load at the best threads.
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
        candidates = gpu_layer_candidates(shape[0] if shape else 0, size, size_vram or 0)
        for layers in candidates:
            measure("gpu", f"{layers} GPU layers",
                    {"num_thread": best["threads"], "num_gpu": layers})

        partial = recommend_ollama(configs)

        # 3. Batch size, at the best threads and GPU layers so far.
        for batch in OLLAMA_BATCHES:
            if batch == DEFAULT_BATCH:
                continue
            overrides = {"num_thread": partial["threads"], "num_batch": batch}
            if partial.get("num_gpu") is not None:
                overrides["num_gpu"] = partial["num_gpu"]
            measure("batch", f"batch {batch}", overrides)

        return {"kind": "ollama", "configs": configs, "recommended": recommend_ollama(configs)}

    def _run_llama_bench(self, command) -> list:
        log = open(WORKSPACE_DIR / "llama-bench.log", "ab")
        try:
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            output, _ = self._process.communicate(timeout=4 * 3600)
        finally:
            log.close()
            self._process = None

        self._check_stop()
        return parse_llama_bench(output.decode("utf-8", errors="replace"))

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

                physical = hardware.get("cpu_physical") or max(1, (hardware.get("cpu_threads") or 2) // 2)
                writer_threads = sorted({physical, hardware.get("cpu_threads") or physical})

                # 1. Writing speed: threads x flash attention.
                self.state["step"] = f"{writer['label']}: writing speed (a long wait)"
                rows = self._run_llama_bench(writer_command(
                    writer["exe"], writer["model_path"], writer_threads, [512],
                    n_prompt=0, n_gen=16))
                self.state["done"] += 1

                best_threads = recommend_writer(rows).get("threads") or physical

                # 2. Reading a long prompt: batch size x flash attention.
                self.state["step"] = f"{writer['label']}: reading speed (a long wait)"
                rows += self._run_llama_bench(writer_command(
                    writer["exe"], writer["model_path"], [best_threads], [512, 2048],
                    n_prompt=2048, n_gen=0))
                self.state["done"] += 1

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
