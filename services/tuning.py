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


def load() -> dict:
    """{model name: {"threads": n, "ubatch": n}} for applied models."""

    global _cache

    if _cache is None:
        try:
            data = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
            _cache = data.get("models") if isinstance(data, dict) else {}
            _cache = _cache if isinstance(_cache, dict) else {}
        except (OSError, ValueError):
            _cache = {}

    return dict(_cache)


def for_model(name: str) -> dict:
    """The applied settings for one model, or {}."""

    value = load().get(name)
    return dict(value) if isinstance(value, dict) else {}


def save(models: dict):
    global _cache

    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    TUNING_FILE.write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")
    _cache = dict(models)


def clear():
    save({})
