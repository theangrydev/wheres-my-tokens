"""Configuration loading and profile discovery."""

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

from .models import Profile, Turn

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"

PRICES = ("input", "output", "cache_creation", "cache_read")


class ConfigError(Exception):
    """A mistake in the settings or the options, for the user to put right."""


def load_config(config_path: Path | None = None) -> dict:
    """Load the shipped settings, with those of the user's file on top.

    The user's prices are added to the shipped ones. An entry for a model that
    is already listed replaces that whole entry.
    """
    config = _read_yaml(DEFAULT_CONFIG_PATH)
    if config_path:
        user = _read_yaml(config_path)
        _check_names(config_path, user, config)
        # A setting with nothing after it is one that was left out
        user = {key: value for key, value in user.items() if value is not None}
        pricing = user.pop("pricing", {})
        _check_pricing(config_path, pricing)
        if type(user.get("top_n", 1)) is not int or user.get("top_n", 1) < 1:
            raise ConfigError(f"{config_path}: top_n is not a whole number above 0")
        if not isinstance(user.get("output_dir", ""), str):
            raise ConfigError(f"{config_path}: output_dir is not a folder's name: "
                              f"put it in quotes")
        config.update(user)
        # A dated and an undated name are the same model, so the user's wins
        replaced = {_undated(model) for model in pricing}
        config["pricing"] = pricing | {
            model: prices for model, prices in config["pricing"].items()
            if _undated(model) not in replaced
        }
    return config


def _read_yaml(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            settings = yaml.safe_load(f)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ConfigError(f"Can't read the settings in {path}: {e}") from e
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise ConfigError(f"{path} has no settings: it should look like the shipped config.yaml")
    return settings


def _check_names(where, given: Iterable, known: Iterable[str]) -> None:
    """A name with a typing mistake would otherwise change nothing, in silence."""
    for name in given:
        if name not in known:
            raise ConfigError(f"{where}: there is no setting {name!r}, only {', '.join(known)}")


def _check_pricing(path: Path, pricing) -> None:
    if not isinstance(pricing, dict):
        raise ConfigError(f"{path}: pricing should list models, each with its prices")
    for model, entry in pricing.items():
        where = f"{path}: pricing of {model}"
        if not isinstance(model, str):
            raise ConfigError(f"{where}: the model's name needs quotes")
        _check_prices(where, entry, ("long_prompt",))
        if entry.get("long_prompt"):
            _check_prices(f"{where}, long_prompt", entry["long_prompt"], ("over_tokens",))
            _check_number(f"{where}, long_prompt", entry["long_prompt"], "over_tokens")


def _check_prices(where: str, entry, extra: tuple[str, ...]) -> None:
    if not isinstance(entry, dict):
        raise ConfigError(f"{where}: needs {', '.join(PRICES)}")
    both = ("cache_creation_5m", "cache_creation_1h")
    _check_names(where, entry, (*PRICES, *both, *extra))
    needed = set(PRICES) | (set(both) & set(entry))
    if set(both) & set(entry) and "cache_creation" not in entry:
        needed = needed - {"cache_creation"} | set(both)
    for name in sorted(needed):
        _check_number(where, entry, name)


def _check_number(where: str, entry: dict, name: str) -> None:
    value = entry.get(name)
    if type(value) not in (int, float) or not 0 <= value < float("inf"):
        raise ConfigError(f"{where}: {name} is missing or is not a number of 0 or more")


@lru_cache(maxsize=None)
def _undated(model: str) -> str:
    """Drop the snapshot date: "claude-haiku-4-5-20251001" -> "claude-haiku-4-5"."""
    return re.sub(r"-\d{8}(?=$|\[)", "", model)


@lru_cache(maxsize=None)
def _base_model(model: str) -> str:
    """Drop the context suffix too: "claude-opus-4-6[1m]" -> "claude-opus-4-6"."""
    return _undated(model.split("[")[0])


@lru_cache(maxsize=None)
def _family(model: str) -> str:
    """Drop the last part of the version: "claude-opus-5-6" -> "claude-opus-5"."""
    return _base_model(model).rpartition("-")[0]


def find_pricing(config: dict, model: str) -> tuple[dict, str]:
    """Find the prices for a model, and the name of the entry they came from.

    A model that is not listed borrows the prices of another model in its
    family, or failing that the "_default" ones. Either way they are a guess:
    see guessed_pricing.
    """
    pricing = config["pricing"]
    if model in pricing:
        return pricing[model], model
    listed = [key for key in pricing if not key.startswith("_")]
    for same in (_undated, _base_model, _family):
        for key in listed:
            if same(key) == same(model) != "":
                return pricing[key], key
    return pricing["_default"], "_default"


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


def turn_cost(config: dict, turn: Turn) -> float:
    """Estimate the API-equivalent cost in USD of one request.

    There is no version for totals: some models charge more for a long prompt,
    and many short prompts added up look like a long one.
    """
    p = get_pricing(config, turn.model)
    long_prompt = p.get("long_prompt")
    if long_prompt and turn.context_tokens > long_prompt["over_tokens"]:
        p = long_prompt
    either = p.get("cache_creation")
    five_minutes = p.get("cache_creation_5m", either)
    one_hour = p.get("cache_creation_1h", either)
    # Cache writes that the transcript doesn't split by how long they are kept
    unsplit = max(0, turn.cache_creation_input_tokens
                  - turn.ephemeral_5m_tokens - turn.ephemeral_1h_tokens)
    return (
        turn.input_tokens * p["input"] +
        turn.output_tokens * p["output"] +
        turn.ephemeral_5m_tokens * five_minutes +
        turn.ephemeral_1h_tokens * one_hour +
        unsplit * (five_minutes if either is None else either) +
        turn.cache_read_input_tokens * p["cache_read"]
    ) / 1_000_000


def discover_profiles(explicit_paths: list[str] | None = None) -> list[Profile]:
    """Find Claude Code profile directories."""
    if explicit_paths:
        paths = {}  # By the real folder, so that naming one twice counts it once
        for p in explicit_paths:
            path = Path(p).expanduser()
            if not path.is_dir():
                raise ConfigError(f"There is no profile folder at {path}")
            paths.setdefault(path.resolve(), path)
        names = [path.name for path in paths.values()]
        return [
            # Usage is counted by name, so two folders called .claude need more
            _make_profile(path, path.name if names.count(path.name) == 1 else _with_tilde(path))
            for path in paths.values()
        ]

    home = Path.home()
    profiles = []
    for candidate in sorted(home.iterdir()):
        if (candidate.name.startswith(".claude") and
                not candidate.name.endswith(".bak") and
                candidate.is_dir() and
                (candidate / "projects").is_dir()):
            profiles.append(_make_profile(candidate, candidate.name))
    return profiles


def _with_tilde(path: Path) -> str:
    path, home = path.resolve(), Path.home().resolve()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)


def _make_profile(path: Path, name: str) -> Profile:
    """Create a Profile from a directory, reading account info if available."""
    email = None
    # Check for .claude.json inside the profile dir (e.g. ~/.claude-other/.claude.json)
    # and also at ~/.claude.json for the default profile (~/.claude)
    candidates = [path / ".claude.json"]
    if path.name == ".claude":
        candidates.append(path.parent / ".claude.json")
    for config_file in candidates:
        try:
            with open(config_file, encoding="utf-8") as f:
                # oauthAccount is null when the login is an API key
                email = (json.load(f).get("oauthAccount") or {}).get("emailAddress")
        except (OSError, ValueError, AttributeError):
            continue  # Missing, or not in the form that we know
        if email:
            break
    return Profile(path=path, name=name, email=email)
