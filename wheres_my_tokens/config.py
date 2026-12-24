"""Configuration loading and profile discovery."""

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

from .models import Profile

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def load_config(config_path: Path | None = None) -> dict:
    """Load config.yaml with model pricing and settings."""
    # Start with defaults
    config = _default_config()

    # Load config
    base_path = config_path or DEFAULT_CONFIG_PATH
    if base_path.exists():
        with open(base_path) as f:
            base = yaml.safe_load(f) or {}
        for key, value in base.items():
            if key in config and isinstance(config[key], dict) and isinstance(value, dict):
                config[key].update(value)
            else:
                config[key] = value

    return config


def _default_config() -> dict:
    return {
        "pricing": {
            "_default": {
                "input": 3.0, "output": 15.0,
                "cache_creation": 3.75, "cache_read": 0.30,
            }
        },
        "output_dir": "./output",
        "top_n": 20,
    }


@lru_cache(maxsize=None)
def _base_model(model: str) -> str:
    """Drop the context suffix and snapshot date from a model ID.

    "claude-opus-4-6[1m]" -> "claude-opus-4-6"
    "claude-haiku-4-5-20251001" -> "claude-haiku-4-5"
    """
    return re.sub(r"-\d{8}$", "", model.split("[")[0])


def find_pricing(config: dict, model: str) -> tuple[dict, str]:
    """Find the prices for a model, and the name of the entry they came from.

    A model that is not listed borrows the prices of another model in its
    family, or failing that the "_default" ones. Either way they are a guess:
    see guessed_pricing.
    """
    pricing = config.get("pricing", {})
    if model in pricing:
        return pricing[model], model
    base = _base_model(model)
    listed = [key for key in pricing if not key.startswith("_")]
    for key in listed:
        if _base_model(key) == base:
            return pricing[key], key
    for key in listed:
        if _base_model(key).split("-")[:-1] == base.split("-")[:-1]:
            return pricing[key], key
    default = pricing.get("_default") or _default_config()["pricing"]["_default"]
    return default, "_default"


def get_pricing(config: dict, model: str) -> dict:
    """Get pricing for a model, falling back to its family, then the default."""
    return find_pricing(config, model)[0]


def guessed_pricing(config: dict, models: Iterable[str]) -> dict[str, str]:
    """Map each model with no prices of its own to the entry used instead."""
    guessed = {}
    for model in sorted(set(models)):
        if not model or model == "<synthetic>":
            continue
        entry = find_pricing(config, model)[1]
        if _base_model(entry) != _base_model(model):
            guessed[model] = entry
    return guessed


def estimate_cost(config: dict, model: str,
                  input_tokens: int, output_tokens: int,
                  cache_creation_tokens: int, cache_read_tokens: int) -> float:
    """Estimate the API-equivalent cost in USD of ONE request.

    Do not pass totals summed over requests: some models charge more for a long
    prompt, and many short prompts added up look like a long one.
    """
    p = get_pricing(config, model)
    long_prompt = p.get("long_prompt")
    if long_prompt:
        prompt_tokens = input_tokens + cache_creation_tokens + cache_read_tokens
        if prompt_tokens > long_prompt["over_tokens"]:
            p = long_prompt
    return (
        input_tokens * p["input"] / 1_000_000 +
        output_tokens * p["output"] / 1_000_000 +
        cache_creation_tokens * p["cache_creation"] / 1_000_000 +
        cache_read_tokens * p["cache_read"] / 1_000_000
    )


def discover_profiles(explicit_paths: list[str] | None = None) -> list[Profile]:
    """Find Claude Code profile directories."""
    if explicit_paths:
        profiles = []
        for p in explicit_paths:
            path = Path(p).expanduser()
            if path.is_dir():
                profiles.append(_make_profile(path))
        return profiles

    home = Path.home()
    profiles = []
    for candidate in sorted(home.iterdir()):
        if (candidate.name.startswith(".claude") and
                not candidate.name.endswith(".bak") and
                candidate.is_dir() and
                (candidate / "projects").is_dir()):
            profiles.append(_make_profile(candidate))
    return profiles


def _make_profile(path: Path) -> Profile:
    """Create a Profile from a directory, reading account info if available."""
    email = None
    # Check for .claude.json inside the profile dir (e.g. ~/.claude-other/.claude.json)
    # and also at ~/.claude.json for the default profile (~/.claude)
    candidates = [path / ".claude.json"]
    if path.name == ".claude":
        candidates.append(path.parent / ".claude.json")
    for config_file in candidates:
        if config_file.exists():
            try:
                with open(config_file) as f:
                    data = json.load(f)
                email = data.get("oauthAccount", {}).get("emailAddress")
                if email:
                    break
            except (json.JSONDecodeError, KeyError):
                pass
    return Profile(path=path, name=path.name, email=email)
