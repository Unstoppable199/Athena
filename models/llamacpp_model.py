"""
llama.cpp server wrapper for Ultra mode's writer.

The writer is a model far larger than this machine's memory. Ollama
refuses to load something that size, but llama.cpp memory-maps the GGUF
and lets the operating system page expert weights in from the SSD as
each token needs them. It is slow - seconds per token - but it runs.

The server is started for each writing round and stopped afterwards, so
it never competes with the gatherer model for VRAM or RAM.
"""

import json
import re
import shlex
import subprocess
import time

import requests

from config import (
    ULTRA_MODEL_LABEL,
    ULTRA_MODEL_PATH,
    ULTRA_SERVER_ARGS,
    ULTRA_SERVER_EXE,
    ULTRA_SERVER_PORT,
    ULTRA_TIMEOUT_SECONDS,
    RESPONSE_MAX_TOKENS,
    WORKSPACE_DIR,
)
from models.base import BaseModel
from models.ollama_model import USAGE
from services import resource_limits


# Loading only copies the attention and shared weights to the GPU; the
# experts stay mapped on disk. A few minutes is normal, half an hour
# means something is wrong.
_START_TIMEOUT_SECONDS = 30 * 60

# How often the caller hears about progress while waiting or writing.
_TICK_SECONDS = 2.0


class LlamaCppModel(BaseModel):

    def __init__(
        self,
        model_path=ULTRA_MODEL_PATH,
        label=ULTRA_MODEL_LABEL,
        exe=ULTRA_SERVER_EXE,
        port=ULTRA_SERVER_PORT,
        extra_args=ULTRA_SERVER_ARGS,
        timeout=ULTRA_TIMEOUT_SECONDS,
    ):
        self.model_path = model_path
        self.label = label
        self.model_name = label
        self.exe = exe
        self.port = port
        self.extra_args = extra_args
        self.timeout = timeout
        self.base_url = f"http://127.0.0.1:{port}"
        self._process = None
        self._log = None
        # What the resource limiter could not apply on the last start,
        # shown in the limits panel.
        self.limit_notes = []

    # ------------------------------------------------------------
    # Server lifecycle
    # ------------------------------------------------------------

    def _command(self, limits=None) -> list:
        # posix=False keeps Windows backslashes intact.
        extra = shlex.split(self.extra_args, posix=False) if self.extra_args else []

        limit_args, self.limit_notes = resource_limits.llama_server_args(
            limits if limits is not None else resource_limits.load(),
            base_args=self.extra_args,
            supported=resource_limits.supported_flags(self.exe),
        )

        for note in self.limit_notes:
            print(f"[LIMITS] {note}")

        return [
            self.exe,
            "-m", self.model_path,
            # Loopback only, like Athena itself.
            "--host", "127.0.0.1",
            "--port", str(self.port),
            *extra,
            # Last, so the user's caps win over the base arguments.
            *limit_args,
        ]

    def apply_ram_cap(self, ram_gb):
        """Cap the running server's RAM now, without a restart."""

        if not self.running:
            return

        ok, message = resource_limits.apply_ram_cap(self._process.pid, ram_gb)
        print(f"[LIMITS] {message}")

        if not ok:
            self.limit_notes.append(message)

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, on_wait=None):
        """Start the server and block until it reports healthy.

        `on_wait(seconds)` is called every couple of seconds while the
        model loads. It may raise (a user stop, say), in which case the
        half-started server is shut down before the error propagates.
        """

        if self.running:
            return

        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        # Written to a file rather than a pipe: llama-server is chatty,
        # and an unread pipe fills up and stalls the server.
        self._log = open(WORKSPACE_DIR / "llama-server.log", "ab")

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        limits = resource_limits.load()

        self._process = subprocess.Popen(
            self._command(limits),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )

        # Applied before the model is mapped, so the cap holds from the
        # first page the server touches.
        if limits.get("ram_gb"):
            self.apply_ram_cap(limits["ram_gb"])

        started = time.perf_counter()

        try:
            while True:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {self._process.returncode}; "
                        f"see {WORKSPACE_DIR / 'llama-server.log'}"
                    )

                try:
                    health = requests.get(f"{self.base_url}/health", timeout=2)

                    # 503 while the model is still loading.
                    if health.status_code == 200:
                        return

                except requests.RequestException:
                    pass

                elapsed = time.perf_counter() - started

                if elapsed > _START_TIMEOUT_SECONDS:
                    raise TimeoutError("llama-server did not become ready in time")

                if on_wait:
                    on_wait(elapsed)

                time.sleep(_TICK_SECONDS)

        except BaseException:
            self.stop()
            raise

    def stop(self):
        """Stop the server, freeing everything it mapped. Safe to repeat."""

        process, self._process = self._process, None

        if process is not None and process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)

        if self._log is not None:
            self._log.close()
            self._log = None

    # ------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------

    def complete(
        self,
        system_prompt,
        message,
        schema=None,
        num_predict=RESPONSE_MAX_TOKENS,
        think=None,
        on_token=None,
    ):
        """Same contract as OllamaModel.complete, plus `on_token`.

        `on_token(tokens, seconds)` is called every couple of seconds:
        `tokens` written so far (0 during prefill) and seconds since the
        request was sent. Raising from it - Stopped, typically - closes
        the stream, which makes llama-server abandon the generation.
        That is what lets a stop interrupt an hour-long answer instead
        of waiting it out.
        """

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }

        if num_predict is not None:
            payload["max_tokens"] = num_predict

        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            }

        started = time.perf_counter()
        last_tick = 0.0
        pieces = []
        tokens = 0
        final = {}

        with requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            # Connect quickly, then allow the whole answer's worth of
            # silence: prefill alone can take a long time.
            timeout=(10, self.timeout),
        ) as response:

            response.raise_for_status()

            for raw in response.iter_lines():
                now = time.perf_counter() - started

                if on_token and now - last_tick >= _TICK_SECONDS:
                    last_tick = now
                    on_token(tokens, now)

                if not raw:
                    continue

                line = raw.decode("utf-8", errors="replace")

                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue

                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")

                    if text:
                        pieces.append(text)
                        tokens += 1

                if chunk.get("usage") or chunk.get("timings"):
                    final = chunk

        USAGE.record(_ollama_shaped_usage(final, tokens))

        print(
            f"[LLAMA.CPP] {self.label}: {tokens} tokens in "
            f"{time.perf_counter() - started:.0f}s"
        )

        text = "".join(pieces)

        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def chat(self, state, message, system_prompt=None, **_):
        """Single-turn chat; Ultra mode only ever calls complete()."""

        answer = self.complete(system_prompt or "", message)

        state.messages.append({"role": "user", "content": message})
        state.messages.append({"role": "assistant", "content": answer})

        return answer


def _ollama_shaped_usage(final: dict, streamed_tokens: int) -> dict:
    """Translate llama.cpp's usage report into the fields UsageTracker
    reads, so the interface's token line covers the writer as well."""

    usage = final.get("usage") or {}
    timings = final.get("timings") or {}

    prompt = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    output = usage.get("completion_tokens") or timings.get("predicted_n") or streamed_tokens
    prompt_ms = timings.get("prompt_ms") or 0

    return {
        "prompt_eval_count": prompt,
        "eval_count": output,
        # Nanoseconds, as Ollama reports them. Zero when unknown, which
        # UsageTracker treats as cached - so fall back to a nominal
        # duration rather than claim a cold prompt was free.
        "prompt_eval_duration": int(prompt_ms * 1e6) if prompt_ms else (1e9 if prompt else 0),
    }
