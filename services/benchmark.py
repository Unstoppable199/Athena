"""
Benchmark: find the fastest settings for each model on this machine.

What runs fastest depends on the hardware, and not always the obvious
way. On an 8-core, 16-thread laptop, a model fully on the GPU barely
cares about CPU threads; one split between GPU and CPU may write faster
with one thread per physical core than with all sixteen; and Ultra's
235B writer, waiting on the SSD, can go either way. So each model is
measured rather than guessed:

    Ollama models   writing and prompt-reading speed at a few thread
                    counts (half the cores, one per core, every thread),
                    with the user's GPU cap in force
    Ultra writer    llama.cpp's own llama-bench, at one-per-core and
                    every thread, and at two prompt batch sizes - a
                    larger batch reads a long prompt in fewer passes over
                    the model, which matters when the model is on disk

The fastest writing speed decides the thread count; within 5% of the
best, fewer threads wins, leaving the rest of the CPU to the user. The
fastest prompt reading decides the writer's batch size.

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

# Within this fraction of the fastest, the setting using fewer threads
# (or the smaller batch) is preferred.
TOLERANCE = 0.05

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


def pick_best(configs: list, key: str, prefer: str = "threads"):
    """The config with the highest `key`; near-ties go to the smaller `prefer`."""

    usable = [c for c in configs if c.get(key)]

    if not usable:
        return None

    best = max(c[key] for c in usable)
    close = [c for c in usable if c[key] >= best * (1 - TOLERANCE)]

    return min(close, key=lambda c: c.get(prefer) or 0)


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
            "n_prompt": item.get("n_prompt") or 0,
            "n_gen": item.get("n_gen") or 0,
            "tps": item.get("avg_ts"),
        })

    return rows


def recommend_writer(rows: list) -> dict:
    """Threads from the writing tests, batch size from the reading tests."""

    writing = [{"threads": r["threads"], "tps": r["tps"]} for r in rows if r["n_gen"] and not r["n_prompt"]]
    reading = [{"threads": r["threads"], "ubatch": r["ubatch"], "tps": r["tps"]}
               for r in rows if r["n_prompt"] and not r["n_gen"]]

    recommended = {}

    best_writing = pick_best(writing, "tps", prefer="threads")
    if best_writing:
        recommended["threads"] = best_writing["threads"]

    best_reading = pick_best(reading, "tps", prefer="ubatch")
    if best_reading:
        recommended["ubatch"] = best_reading["ubatch"]

    return recommended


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

def bench_ollama(client, model: str, threads: int, base_options: dict) -> dict:
    """Writing and reading speed for one Ollama model at one thread count."""

    options = {**base_options, "num_thread": threads, "temperature": 0, "seed": 1}
    extra = {"think": False} if model.startswith("qwen3") else {}

    # Loads the model with these options (num_thread restarts the runner),
    # so the measured call below includes no loading time.
    client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                options={**options, "num_predict": 1}, keep_alive="2m", **extra)

    # A different first line for each run, so the prompt is read afresh
    # rather than served from the cache of a previous run.
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": f"Run {time.time_ns()}.\n{PROMPT}"}],
        options={**options, "num_predict": GEN_TOKENS},
        keep_alive="2m",
        **extra,
    )

    def rate(count, nanoseconds):
        return round(count / (nanoseconds / 1e9), 2) if count and nanoseconds else None

    return {
        "threads": threads,
        "gen_tps": rate(response.get("eval_count"), response.get("eval_duration")),
        "prompt_tps": rate(response.get("prompt_eval_count"), response.get("prompt_eval_duration")),
    }


def writer_command(exe: str, model_path: str, threads: list, ubatches: list) -> list:
    """The llama-bench command for Ultra's writer, matching how it is served."""

    bench = Path(exe).with_name("llama-bench.exe" if sys.platform == "win32" else "llama-bench")

    return [
        str(bench), "-m", model_path, "-o", "json", "-r", "1",
        # A 2048-token prompt is a realistic evidence pack, and long
        # enough for the batch size to change how many passes it takes.
        "-p", "2048", "-n", "16",
        "-ngl", "99", "-ot", "exps=CPU",
        "-t", ",".join(str(t) for t in threads),
        "-ub", ",".join(str(u) for u in ubatches),
        "-b", str(max(ubatches)),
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
              hold=None, release=None) -> bool:
        """Begin a run. False if one is already going.

        `hold`/`release` take and give back Athena's turn lock around the
        whole run, so no reply competes with the benchmark for the GPU.
        """

        with self._lock:
            if self.state["running"]:
                return False

            threads = thread_candidates(hardware)
            total = len(models) * len(threads) + (1 if include_writer and writer else 0)
            self._stop.clear()
            self.state = {"running": True, "step": "Starting", "done": 0, "total": total,
                          "error": None, "started_at": time.time()}

        thread = threading.Thread(
            target=self._run,
            args=(models, hardware, threads, include_writer, writer, ollama_client,
                  base_options or (lambda model: {}), before_writer, hold, release),
            daemon=True,
        )
        thread.start()
        return True

    def stop(self):
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def _run(self, models, hardware, threads, include_writer, writer, client,
             base_options, before_writer, hold, release):

        results = load_results()
        measured = dict(results.get("models") or {})

        try:
            if hold:
                hold()

            for model in models:
                configs = []

                for count in threads:
                    if self._stop.is_set():
                        raise InterruptedError

                    self.state["step"] = f"{model}: {count} threads"
                    try:
                        configs.append(bench_ollama(client, model, count, base_options(model)))
                    except Exception as error:
                        print(f"[BENCHMARK] {model} at {count} threads failed: {error}")
                    self.state["done"] += 1

                best = pick_best(configs, "gen_tps")
                measured[model] = {
                    "kind": "ollama",
                    "configs": configs,
                    "recommended": {"threads": best["threads"]} if best else {},
                }

            if include_writer and writer:
                if self._stop.is_set():
                    raise InterruptedError

                if before_writer:
                    before_writer()

                physical = hardware.get("cpu_physical") or max(1, (hardware.get("cpu_threads") or 2) // 2)
                writer_threads = sorted({physical, hardware.get("cpu_threads") or physical})
                command = writer_command(writer["exe"], writer["model_path"], writer_threads, [512, 2048])

                self.state["step"] = f"{writer['label']}: llama-bench (this takes a while)"
                log = open(WORKSPACE_DIR / "llama-bench.log", "ab")
                try:
                    self._process = subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=log,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    output, _ = self._process.communicate(timeout=4 * 3600)
                finally:
                    log.close()

                if self._stop.is_set():
                    raise InterruptedError

                rows = parse_llama_bench(output.decode("utf-8", errors="replace"))

                if not rows:
                    raise RuntimeError("llama-bench produced no results; see workspace/llama-bench.log")

                measured[writer["label"]] = {
                    "kind": "llama.cpp",
                    "configs": rows,
                    "recommended": recommend_writer(rows),
                }
                self.state["done"] += 1

            results = {
                "run_at": datetime.now().isoformat(timespec="minutes"),
                "hardware": {k: hardware.get(k) for k in
                             ("cpu", "cpu_threads", "cpu_physical", "gpu", "vram_gb", "ram_gb")},
                "models": measured,
            }
            _save_results(results)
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
            if release:
                release()


RUNNER = BenchmarkRunner()
