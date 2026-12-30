"""JSONL streaming parser — extracts Turn records from Claude Code conversation files."""

import json
import sys
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

from .models import Profile, Turn


def find_transcripts(profile: Profile) -> list[Path]:
    """Every conversation file of a profile, subagents included."""
    projects_dir = profile.path / "projects"
    return sorted(projects_dir.rglob("*.jsonl")) if projects_dir.is_dir() else []


def load_all_turns(profiles: list[Profile], progress: bool = True,
                   read: Callable[[Path, str], list[Turn]] | None = None) -> list[Turn]:
    """Load Turn records from all profiles, each request once.

    `read` gets the turns of one file. The cache passes its own.
    """
    read = read or extract_turns_from_file
    all_turns = []
    for profile in profiles:
        files = find_transcripts(profile)
        if progress and files:
            print(f"  Loading {len(files)} session files from {profile.label}...",
                  file=sys.stderr, end="", flush=True)
        turns = []
        errors = 0
        for f in files:
            try:
                turns.extend(read(f, profile.name))
            except Exception:
                errors += 1
        if progress and files:
            print(f" {len(turns)} turns loaded" +
                  (f" ({errors} files skipped)" if errors else ""),
                  file=sys.stderr)
        all_turns.extend(turns)
    return unique_turns(all_turns)


def unique_turns(turns: Iterable[Turn]) -> list[Turn]:
    """Keep one Turn for each request.

    Resuming or forking a session copies its history to a new file, and two
    profiles can share a projects folder, so one request can be in many files.
    It was paid for once. If the copies differ, the one with the most output is
    the finished one, and one in a subagent's file is the copy.
    """
    def rank(turn):
        return turn.output_tokens, not turn.is_sidechain

    unique: dict[str, Turn] = {}
    for turn in turns:
        seen = unique.get(turn.request_id)
        if seen is None or rank(turn) > rank(seen):
            unique[turn.request_id] = turn
    return list(unique.values())


def extract_turns_from_file(filepath: Path, profile_name: str) -> list[Turn]:
    """Extract Turn records from a single conversation JSONL file.

    Claude Code writes a line for each content block of a response, all with the
    same requestId. The last line has the final token counts, but each line has
    its own tool use or thinking, so those are collected from all of them.
    """
    project_dir = _project_dir(filepath)

    turns: dict[str, Turn] = {}
    seen_blocks: dict[str, set] = {}  # requestId -> the blocks counted so far
    # The requests of the main conversation and of subagents, in order. Older
    # versions of Claude Code wrote both to one file.
    order: dict[bool, dict[str, int]] = {False: {}, True: {}}
    session_id = None
    first_cwd = None
    last_time = None

    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            # Grab session_id and cwd from first available message
            session_id = session_id or msg.get("sessionId")
            first_cwd = first_cwd or msg.get("cwd")
            last_time = parse_time(msg.get("timestamp")) or last_time

            if msg.get("type") != "assistant":
                continue

            message = msg.get("message")
            if not isinstance(message, dict):
                continue

            # Skip <synthetic> messages — client-side error/rate-limit placeholders
            if message.get("model") == "<synthetic>":
                continue

            usage = message.get("usage")
            if not isinstance(usage, dict) or all(usage.get(k) is None for k in (
                    "input_tokens", "output_tokens",
                    "cache_creation_input_tokens", "cache_read_input_tokens")):
                continue

            # Older files may lack requestId, and a few lines have no id at all.
            # The line's own place keeps those apart from each other.
            request_id = str(msg.get("requestId") or message.get("id")
                             or f"{filepath.stem}:{line_number}")

            earlier = turns.get(request_id)
            tool_uses = earlier.tool_uses if earlier else []
            has_thinking = earlier.has_thinking if earlier else False
            thinking_len = earlier.thinking_text_len if earlier else 0
            seen = seen_blocks.setdefault(request_id, set())

            content = message.get("content")
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "tool_use" and block.get("name"):
                    key = block.get("id")
                    if key is None or key not in seen:
                        tool_uses.append(block["name"])
                        seen.add(key)
                elif kind in ("thinking", "redacted_thinking"):
                    has_thinking = True
                    text = block.get("thinking") or ""
                    if text not in seen:
                        thinking_len += len(text)
                        seen.add(text)

            cache_creation = usage.get("cache_creation")
            if not isinstance(cache_creation, dict):
                cache_creation = {}

            is_sidechain = bool(msg.get("isSidechain", False))
            positions = order[is_sidechain]
            position = positions.setdefault(request_id, len(positions))

            turns[request_id] = Turn(
                request_id=request_id,
                session_id=session_id or filepath.stem,  # The file is named after it
                profile_name=profile_name,
                project_dir=project_dir,
                project_path=first_cwd or decode_project_path(project_dir),
                model=message.get("model") or "unknown",
                timestamp=last_time or _modified_time(filepath),
                input_tokens=usage.get("input_tokens") or 0,
                output_tokens=usage.get("output_tokens") or 0,
                cache_creation_input_tokens=usage.get("cache_creation_input_tokens") or 0,
                cache_read_input_tokens=usage.get("cache_read_input_tokens") or 0,
                ephemeral_5m_tokens=cache_creation.get("ephemeral_5m_input_tokens") or 0,
                ephemeral_1h_tokens=cache_creation.get("ephemeral_1h_input_tokens") or 0,
                stop_reason=message.get("stop_reason") or "",
                tool_uses=tool_uses,
                has_thinking=has_thinking,
                thinking_text_len=thinking_len,
                is_sidechain=is_sidechain,
                version=msg.get("version") or "",
                cwd=msg.get("cwd") or first_cwd or "",
                conversation=next(iter(positions)),
                position=position,
            )

    return list(turns.values())


def parse_time(text) -> datetime | None:
    """Parse a transcript's timestamp, or None if it isn't one."""
    try:
        time = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return time if time.tzinfo else time.replace(tzinfo=timezone.utc)


def _modified_time(filepath: Path) -> datetime:
    return datetime.fromtimestamp(filepath.stat().st_mtime, timezone.utc)


def _project_dir(filepath: Path) -> str:
    """The project's folder: projects/<project>/<session>.jsonl.

    A subagent's file is deeper, in <project>/<session>/subagents.
    """
    folders = filepath.parent.parts
    if "projects" in folders[:-1]:
        last = len(folders) - 1 - folders[::-1].index("projects", 1)
        return folders[last + 1]
    return filepath.parent.name


def decode_project_path(dirname: str) -> str:
    """Decode an encoded project directory name to a filesystem path.

    Claude Code encodes paths like /home/user/project as -home-user-project.
    This is ambiguous for names containing hyphens, so this is a best-effort decode.
    """
    if not dirname or not dirname.startswith("-"):
        return dirname
    # Replace leading dash with / and subsequent dashes with /
    # This is lossy — dirs with actual hyphens will be wrong.
    # The loader prefers cwd from the first message when available.
    return "/" + dirname[1:].replace("-", "/")
