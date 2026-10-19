"""
Performance settings the user chose to apply from a benchmark.

Kept apart from the resource limits on purpose. Limits are caps the user
sets ("never more than 8 threads"); tuning is what the benchmark found
fastest on this machine ("Balanced writes fastest with 4 threads and 46
GPU layers"). A model uses its tuned value, never beyond its cap.

Fast, Balanced and Max are tuned per mode, since they were measured
answering as that mode; Balanced and Max share gemma3:12b but each keeps
its own settings. Ultra's models are tuned per model (an Ultra answer
takes far too long to measure step by step). The mode Athena is in
decides which applies; see set_active_mode.

Nothing here is applied unless the user presses Apply after a benchmark.
"""

import json

from config import WORKSPACE_DIR


TUNING_FILE = WORKSPACE_DIR / "tuning.json"

_cache = None
_modes = None
_previous = None
_active_mode = None

# Settings forced for single models while a benchmark measures them, in
# place of anything applied. None outside a benchmark.
OVERRIDE = None


def _read():
    global _cache, _modes, _previous

    if _cache is None:
        try:
            data = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
            data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            data = {}
        _cache = data.get("models") if isinstance(data.get("models"), dict) else {}
        _modes = data.get("modes") if isinstance(data.get("modes"), dict) else {}
        _previous = data.get("previous_limits") if isinstance(data.get("previous_limits"), dict) else None


def load() -> dict:
    """{model name: settings} for applied models."""

    _read()
    return dict(_cache)


def load_modes() -> dict:
    """{mode: settings} for applied modes."""

    _read()
    return dict(_modes)


def load_all() -> dict:
    return {"models": load(), "modes": load_modes()}


def previous_limits():
    """The resource limits from before Apply changed them, or None."""

    _read()
    return dict(_previous) if _previous is not None else None


def set_active_mode(mode):
    """The mode Athena answers in, which picks the mode's own settings."""

    global _active_mode
    _active_mode = mode


def for_model(name: str, mode=None) -> dict:
    """The applied settings for one model in the active mode, or {}.

    A mode's settings cover every model the mode uses: its threads, and
    the GPU layers measured for its main model.
    """

    if OVERRIDE is not None:
        return dict(OVERRIDE.get(name) or {})

    mode = mode or _active_mode
    entry = load_modes().get(mode) if mode else None
    if isinstance(entry, dict) and name in (entry.get("models") or []):
        settings = {}
        if entry.get("threads"):
            settings["threads"] = entry["threads"]
        layers = (entry.get("gpu_layers") or {}).get(name)
        if layers is not None:
            settings["num_gpu"] = layers
        return settings

    value = load().get(name)
    return dict(value) if isinstance(value, dict) else {}


def save(models: dict, previous_limits: dict = None, modes: dict = None):
    """Store applied settings, and the limits to restore on Undo."""

    global _cache, _modes, _previous

    data = {"models": models, "modes": modes or {}}
    if previous_limits is not None:
        data["previous_limits"] = previous_limits

    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    TUNING_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _cache = dict(models)
    _modes = dict(modes or {})
    _previous = dict(previous_limits) if previous_limits is not None else None


def clear():
    save({})
