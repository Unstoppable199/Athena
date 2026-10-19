"""
Per-model performance settings the user chose to apply from a benchmark.

Kept apart from the resource limits on purpose. Limits are caps the user
sets ("never more than 8 threads"); tuning is what the benchmark found
fastest for each model on this machine ("qwen3:8b writes fastest with 8
threads"). A model uses its tuned value, never beyond its cap.

Nothing here is applied unless the user presses Apply after a benchmark.
"""

import json

from config import WORKSPACE_DIR


TUNING_FILE = WORKSPACE_DIR / "tuning.json"

_cache = None
_previous = None


def load() -> dict:
    """{model name: {"threads": n, "ubatch": n}} for applied models."""

    global _cache, _previous

    if _cache is None:
        try:
            data = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
            data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            data = {}
        _cache = data.get("models") if isinstance(data.get("models"), dict) else {}
        _previous = data.get("previous_limits") if isinstance(data.get("previous_limits"), dict) else None

    return dict(_cache)


def previous_limits():
    """The resource limits from before Apply changed them, or None."""

    load()
    return dict(_previous) if _previous is not None else None


def for_model(name: str) -> dict:
    """The applied settings for one model, or {}."""

    value = load().get(name)
    return dict(value) if isinstance(value, dict) else {}


def save(models: dict, previous_limits: dict = None):
    """Store applied settings, and the limits to restore on Undo."""

    global _cache, _previous

    data = {"models": models}
    if previous_limits is not None:
        data["previous_limits"] = previous_limits

    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    TUNING_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _cache = dict(models)
    _previous = dict(previous_limits) if previous_limits is not None else None


def clear():
    save({})
