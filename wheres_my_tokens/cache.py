"""Pickle-based caching for parsed Turn data, one entry per transcript file."""

import os
import pickle
import sys
from pathlib import Path

from . import loader
from .models import Profile, Turn

# Raise this whenever a Turn, or the way that it is read, changes
CACHE_VERSION = 2


def get_cache_path() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "wheres-my-tokens" / "turns.pkl"


def load_with_cache(profiles: list[Profile], use_cache: bool = True,
                    refresh: bool = False) -> list[Turn]:
    """Load turns, parsing only the files that are new or have changed.

    If use_cache is False, skips cache entirely.
    If refresh is True, re-parses everything and updates cache.
    """
    if not use_cache:
        return loader.load_all_turns(profiles)

    files = _read_cache()
    changed = 0

    def read(path: Path, profile_name: str) -> list[Turn]:
        nonlocal changed
        # The profile is part of the key, as it is written into each Turn
        key = (profile_name, str(path))
        # Before parsing: a line added meanwhile then makes the entry out of date
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        entry = files.get(key)
        if refresh or entry is None or entry[0] != stamp:
            entry = files[key] = (stamp, loader.extract_turns_from_file(path, profile_name))
            changed += 1
        return entry[1]

    turns = loader.load_all_turns(profiles, read=read)

    # Entries of the profiles that this run left out are kept
    deleted = [key for key in files if not os.path.exists(key[1])]
    for key in deleted:
        del files[key]

    if changed or deleted:
        _write_cache(files)
    print(f"  Cache: {changed} files parsed, the rest unchanged", file=sys.stderr)
    return turns


def _read_cache() -> dict:
    """The cached files: (profile name, path) -> (stamp, turns)."""
    try:
        with open(get_cache_path(), "rb") as f:
            data = pickle.load(f)
        return data["files"] if data["version"] == CACHE_VERSION else {}
    except Exception:
        return {}  # Missing, damaged, or from another version


def _write_cache(files: dict) -> None:
    """Replace the cache in one step, so that a reader never sees half of it."""
    cache_path = get_cache_path()
    partial = cache_path.with_name(f"{cache_path.name}.{os.getpid()}")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(partial, "wb") as f:
                pickle.dump({"version": CACHE_VERSION, "files": files}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(partial, cache_path)
        finally:
            partial.unlink(missing_ok=True)
    except OSError as e:
        print(f"  Could not save the cache: {e}", file=sys.stderr)
