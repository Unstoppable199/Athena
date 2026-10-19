"""
Ollama model wrapper.
"""

from ollama import Client, ResponseError
import httpx
import math
import json
import time
from models.base import BaseModel
import re
from config import OLLAMA_TIMEOUT_SECONDS, RESPONSE_MAX_TOKENS
from services import resource_limits, tuning
from core.repetition import collapse_repeats


# A local generation should never hold the entire interface forever.
# Three minutes is deliberately generous for the 12B model on this
# machine, while still bounding rare Ollama stalls (one audit call took
# more than thirteen minutes to emit 68 tokens).
_CLIENT = Client(timeout=float(OLLAMA_TIMEOUT_SECONDS))

# Used instead while the user's caps push work onto the CPU. A capped
# reply is slow by request, not stalled, and three minutes cut one off
# mid-answer.
_CAPPED_TIMEOUT_SECONDS = max(OLLAMA_TIMEOUT_SECONDS * 5, 900)
_CAPPED_CLIENT = Client(timeout=float(_CAPPED_TIMEOUT_SECONDS))


class ModelResourceError(Exception):
    """A model call failed for lack of memory or time, not a bug.

    The message is written for the user and contains nothing private,
    so the interface shows it instead of the generic failure.
    """


_OUT_OF_MEMORY = re.compile(
    r"bad_alloc|unable to allocate|out of memory|insufficient memory|"
    r"requires more system memory|cudaMalloc failed",
    re.IGNORECASE,
)


def _call_ollama(model_name, options, **request):
    """One chat request, with resource failures turned into plain words."""

    capped = "num_gpu" in options or "num_thread" in options
    client = _CAPPED_CLIENT if capped else _CLIENT
    seconds = _CAPPED_TIMEOUT_SECONDS if capped else OLLAMA_TIMEOUT_SECONDS

    try:
        return client.chat(model=model_name, options=options, **request)

    except ResponseError as error:
        if _OUT_OF_MEMORY.search(str(error)):
            raise ModelResourceError(
                f"There isn't enough free memory to load {model_name} with the "
                f"current limits. Raise GPU memory in Limits, or close other "
                f"programs, and try again."
            ) from error
        raise

    except httpx.TimeoutException as error:
        hint = (
            " With the current limits much of it runs on the CPU; raising GPU "
            "memory or CPU threads in Limits will speed it up."
            if capped else ""
        )
        raise ModelResourceError(
            f"{model_name} didn't answer within {seconds // 60} minutes.{hint}"
        ) from error


# Above this many prompt tokens per second, the prompt was not really
# read - Ollama reused the key/value cache from an identical prefix and
# only counted them.
#
# Measured on this machine: a cold 2,430-token prompt evaluated in
# 1.14s (~2,100/s); the same prompt again took 0.04s (~60,000/s). The
# gap is more than an order of magnitude, so anything in between is
# still clearly one side or the other.
CACHED_TOKENS_PER_SECOND = 10000


class UsageTracker:
    """Accumulates token counts across every model call in one request.

    A single reply can involve the router, the planner and the
    response model, so per-call numbers are not what the user wants to
    see - the interesting figure is what the whole turn cost.

    It also separates the tokens that were actually computed from the
    ones that were only counted. Ollama caches the prompt prefix, so a
    planner prompt resent on the second planning round costs almost
    nothing - but prompt_eval_count reports all 5,295 of them again.
    A reply showing "9,137 tokens" was mostly reporting work that never
    happened, which made the most prominent number on screen the least
    meaningful one.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.calls = 0

    def record(self, response):
        prompt = response.get("prompt_eval_count") or 0
        seconds = (response.get("prompt_eval_duration") or 0) / 1e9

        self.prompt_tokens += prompt
        self.output_tokens += response.get("eval_count") or 0
        self.calls += 1

        if not prompt:
            return

        # No measurable time for thousands of tokens means they were
        # served from the cache, not read.
        if seconds <= 0 or prompt / seconds > CACHED_TOKENS_PER_SECOND:
            self.cached_tokens += prompt

    @property
    def total(self):
        return self.prompt_tokens + self.output_tokens

    @property
    def prompt_read(self):
        """Prompt tokens the model actually read, cache excluded."""

        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def computed(self):
        """Everything the model really did: read plus written."""

        return self.prompt_read + self.output_tokens


USAGE = UsageTracker()


# How much the model is allowed to read in one call.
#
# Ollama's default is 4096, and it is not a soft limit: anything longer
# is cut from the FRONT and the model is told nothing about it. The
# planner's instructions alone are 4,886 tokens, so at the default they
# never arrived whole - roughly half of them, including the opening
# line, were dropped before the model saw a word of the actual
# question. Asked to repeat its own first instruction it quoted a line
# from the middle, because that was genuinely the start of what it
# received.
#
# 8192 was enough when the planner's instructions were 4,886 tokens.
# They are 5,295 now - every rule added to teach it something costs
# room here - and a real planning call was measured at 7,444 of 8,192
# with an EMPTY conversation and no file open. A few turns and an open
# document would have gone over, and the overflow comes off the front,
# taking the planner's opening instructions with it.
#
# 16384 restores the headroom. Measured cost on this card: qwen3:8b
# goes 5.6 -> 6.3 GB and still sits entirely on the GPU; gemma3:12b
# goes 8.7 -> 8.8 GB and spills 40% to the CPU instead of 39%. That is
# close to free, and far cheaper than a prompt that silently arrives
# with its first half missing.
#
# One value for every call on purpose. Ollama reallocates the context
# when this changes, which means a full model reload - measured at 3.4s
# for the 8b and far worse for the 12b. Varying it per role would pay
# that on nearly every call.
NUM_CTX = 16384

# Individual model replies are shortened only in the copy sent back to
# the model. The complete transcript remains on disk. Older exchanges
# are removed from the prompt only after Agent has represented them in
# its rolling summary; an arbitrary message-count slice would create a
# blind zone whenever summarisation was delayed or failed.
MAX_ASSISTANT_PROMPT_CHARS = 2400


def _history_for_prompt(state):
    """Copy every message not already represented by the summary."""

    summarized = getattr(state, "summarized_upto", 0) or 0
    messages = []

    for stored in state.messages[summarized:]:
        item = dict(stored)
        content = str(item.get("content") or "")

        if item.get("role") == "assistant":
            # A looping reply in the history is copied by every later
            # turn, so only one copy of each repeated block is resent.
            content, _ = collapse_repeats(content)
            item["content"] = content

        if (
            item.get("role") == "assistant"
            and len(content) > MAX_ASSISTANT_PROMPT_CHARS
        ):
            item["content"] = (
                content[:MAX_ASSISTANT_PROMPT_CHARS].rstrip() + " [...]"
            )

        messages.append(item)

    return messages


def _warn_if_truncated(response, label):
    """Say so when a prompt came close to the context limit.

    Truncation is silent - the model simply answers with less than it
    was given, and the only visible symptom is that it starts ignoring
    instructions it appears to have been told. Worth a line in the log
    rather than another afternoon spent rewording a prompt that was
    never being read.
    """

    used = response.get("prompt_eval_count") or 0

    if used >= NUM_CTX * 0.9:
        print(
            f"[CONTEXT] {label}: {used} of {NUM_CTX} tokens - "
            "close to the limit, older content may have been dropped"
        )


# Layer count and size per model, for turning a VRAM cap into num_gpu.
_LAYOUT = {}

# Context, KV cache and compute buffers that sit on the GPU on top of
# the weights. Measured loosely on this card at NUM_CTX; a cap that only
# just fits the layers would spill the context instead.
_GPU_OVERHEAD_GB = resource_limits.GPU_OVERHEAD_GB


def _model_layout(model_name):
    """(layers, size in GB) for an installed Ollama model, or None."""

    if model_name in _LAYOUT:
        return _LAYOUT[model_name]

    layout = None

    try:
        info = _CLIENT.show(model_name).get("modelinfo") or {}
        layers = next(
            (int(v) for k, v in info.items() if k.endswith(".block_count")), None,
        )
        # Ollama lists "llama3.2" as "llama3.2:latest".
        names = {model_name, model_name if ":" in model_name else f"{model_name}:latest"}
        size = next(
            (m.get("size") for m in _CLIENT.list().get("models") or []
             if m.get("model") in names),
            None,
        )

        if layers and size:
            layout = (layers, size / 1024 ** 3)

    except Exception as error:
        print(f"[LIMITS] could not read the layout of {model_name}: {error}")

    # Only a real answer is cached. A failed lookup cached as None meant
    # the GPU cap was never applied again for the rest of the run.
    if layout:
        _LAYOUT[model_name] = layout
    return layout


def model_size_gb(model_name):
    """An installed model's weights in GB, or None if unknown."""

    layout = _model_layout(model_name)
    return layout[1] if layout else None


def _limit_options(model_name, use_tuning: bool = True) -> dict:
    """Ollama options that honour the user's resource caps.

    Empty when nothing is capped, so an uncapped Athena sends exactly
    what it always did. Ollama cannot cap RAM; a model's weights live in
    VRAM or RAM and the split is all num_gpu controls.
    """

    try:
        limits = resource_limits.load()
    except Exception:
        return {}

    options = {}

    # Benchmark settings for this model, if the user applied them. Each
    # stays inside the matching cap.
    # (Left out while benchmarking, so an earlier result can't bias the
    # next one.)
    tuned = tuning.for_model(model_name) if use_tuning else {}

    threads = [t for t in (tuned.get("threads"), limits.get("cpu_threads")) if t]
    if threads:
        options["num_thread"] = int(min(threads))

    if tuned.get("num_batch"):
        options["num_batch"] = int(tuned["num_batch"])

    tuned_layers = tuned.get("num_gpu")

    # A cap of the whole card caps nothing, and it must not force a layer
    # count: gpt-oss:20b wrote 22 tok/s at a forced count and 29 with
    # Ollama placing its own layers.
    vram_total = resource_limits.hardware().get("vram_gb")
    if limits.get("vram_gb") and vram_total and limits["vram_gb"] >= vram_total:
        limits["vram_gb"] = None

    if limits.get("vram_gb") or tuned_layers is not None:
        layout = _model_layout(model_name)

        if layout:
            layers, size_gb = layout
            # The output layer counts as one more on top of the blocks.
            per_layer = size_gb / (layers + 1)
            choices = []

            if tuned_layers is not None:
                choices.append(int(tuned_layers))

            if limits.get("vram_gb"):
                room = max(limits["vram_gb"] - _GPU_OVERHEAD_GB, 0)
                choices.append(int(room / per_layer))

            on_gpu = min(choices)

            # Whatever the cap says, keep enough layers on the GPU that
            # the rest fits in RAM. A cap saved in a light mode can be
            # far too low for a heavier one, and a model that cannot
            # load is worse than a cap that is quietly exceeded.
            spill = size_gb - resource_limits.model_ram_budget_gb(
                resource_limits.hardware()
            )
            if spill > 0:
                on_gpu = max(on_gpu, math.ceil(spill / per_layer))

            options["num_gpu"] = max(0, min(layers + 1, on_gpu))

    return options


def _sampling_options(model_name, thinking, structured=False) -> dict:
    """Qwen3's recommended sampling for the mode it is called in.

    Ollama's qwen3 defaults are the THINKING-mode values (temperature
    0.6, top_p 0.95) with no repetition penalty at all, but Athena calls
    it with thinking off. For that mode Qwen recommends temperature 0.7,
    top_p 0.8 and a presence penalty to stop endless repetition, which
    quantised models are prone to.

    The presence penalty is left out of structured (JSON) calls: it
    penalises every token already used, and JSON repeats quotes, commas
    and braces by design. Other model families keep their defaults.
    """

    if not str(model_name).startswith("qwen3") or thinking:
        return {}

    options = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}

    if not structured:
        options["presence_penalty"] = 1.5

    return options


class OllamaModel(BaseModel):

    def __init__(self, model_name, keep_alive=-1):
        self.model_name = model_name
        self.keep_alive = keep_alive

    def chat(
        self,
        state,
        message,
        system_prompt=None,
        images=None,
        num_predict=RESPONSE_MAX_TOKENS,
    ):

        # Every message not already represented by the rolling summary
        # is sent. Under normal operation the summary bounds this list;
        # if maintenance fails, keeping the unsummarised turns is safer
        # than silently forgetting them.
        messages = _history_for_prompt(state)

        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages

        user_message = {"role": "user", "content": message}

        if images:
            user_message["images"] = images

        messages.append(user_message)

        options = {
            "num_ctx": NUM_CTX,
            **_sampling_options(self.model_name, thinking=False),
            **_limit_options(self.model_name),
        }

        # `is not None` rather than a plain truth test: -1 means "no
        # limit" and 0 means "generate nothing", and both are real
        # settings that a truth test would quietly drop.
        if num_predict is not None:
            options["num_predict"] = num_predict

        response = _call_ollama(
            self.model_name,
            options,
            messages=messages,
            keep_alive=self.keep_alive,
            think=False
        )

        USAGE.record(response)
        _warn_if_truncated(response, "chat")

        assistant = response["message"]["content"]
        assistant = re.sub(r"<think>.*?</think>", "", assistant, flags=re.DOTALL).strip()

        state.messages.append({"role": "user", "content": message})
        state.messages.append({"role": "assistant", "content": assistant})

        return assistant

    def complete(
        self,
        system_prompt,
        message,
        schema=None,
        num_predict=RESPONSE_MAX_TOKENS,
        think=None,
    ):

        options = {
            "num_ctx": NUM_CTX,
            **_sampling_options(self.model_name, thinking=bool(think),
                                structured=bool(schema)),
            **_limit_options(self.model_name),
        }

        # `is not None` rather than a plain truth test: -1 means "no
        # limit" and 0 means "generate nothing", and both are real
        # settings that a truth test would quietly drop.
        if num_predict is not None:
            options["num_predict"] = num_predict

        kwargs = {}

        if schema:
            kwargs["format"] = schema

        if think is not None:
            kwargs["think"] = think

        _call_start = time.perf_counter()

        response = _call_ollama(
            self.model_name,
            options,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ],
            keep_alive=self.keep_alive,
            **kwargs
        )

        print(f"[OLLAMA CALL] {time.perf_counter() - _call_start:.2f}s")

        USAGE.record(response)
        _warn_if_truncated(response, "complete")

        thinking = response.get("message", {}).get("thinking") or ""

        print(
            f"[TOKENS] prompt_eval_count={response.get('prompt_eval_count')} "
            f"eval_count={response.get('eval_count')} "
            f"load_duration={(response.get('load_duration') or 0) / 1e9:.2f}s "
            f"prompt_eval_duration={(response.get('prompt_eval_duration') or 0) / 1e9:.2f}s "
            f"eval_duration={(response.get('eval_duration') or 0) / 1e9:.2f}s "
            f"thinking_chars={len(thinking)}"
        )
        
        return response["message"]["content"]

    def chat_tools(self, messages, tools):
        """One turn of a native tool-calling conversation.

        Returns the assistant message as a plain dict with "content"
        and "tool_calls" (a list of {"name", "arguments"}). Only Ultra
        mode's gatherer uses this; the other modes plan with a JSON
        schema instead, which suits small models better.
        """

        _call_start = time.perf_counter()

        response = _call_ollama(
            self.model_name,
            {"num_ctx": NUM_CTX, **_limit_options(self.model_name)},
            messages=messages,
            tools=tools,
            keep_alive=self.keep_alive,
        )

        print(f"[OLLAMA TOOLS] {time.perf_counter() - _call_start:.2f}s")

        USAGE.record(response)
        _warn_if_truncated(response, "chat_tools")

        message = response.get("message") or {}
        calls = []

        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments") or {}

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {}

            calls.append({"name": function.get("name"), "arguments": dict(arguments)})

        return {"content": message.get("content") or "", "tool_calls": calls}
