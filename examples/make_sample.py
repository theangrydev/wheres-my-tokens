"""Write a made-up Claude Code profile, to try the reports without your own data.

    python3 examples/make_sample.py sample
    wheres-my-tokens --profile sample/.claude limits

It has two projects. In one, somebody stays in a single long session. In the
other, they start a fresh session for each task, and use a subagent.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

START = datetime(2026, 12, 14, 9, tzinfo=timezone.utc)


def session(name, project, day, turns, model, tools, subagent=False):
    """The lines of one session, whose context grows with every turn."""
    time = START + timedelta(days=day)
    context = 20_000  # The system prompt and the tools
    written = context
    for turn in range(turns):
        time += timedelta(minutes=1)
        answer = 400 + 100 * (turn % 5)
        yield {
            "type": "assistant", "requestId": f"{name}-{turn}", "sessionId": name,
            "timestamp": time.isoformat(), "cwd": project, "isSidechain": subagent,
            "message": {
                "model": model,
                "content": [{"type": "tool_use", "id": f"{name}-{turn}",
                             "name": tools[turn % len(tools)], "input": {}}],
                "usage": {
                    "input_tokens": 5, "output_tokens": answer,
                    "cache_read_input_tokens": context - written,
                    "cache_creation_input_tokens": written,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0,
                                       "ephemeral_1h_input_tokens": written},
                },
            },
        }
        written = answer + 2_000  # This answer, and what the tool gave back
        context += written


def make_sample(folder):
    projects = Path(folder) / ".claude" / "projects"
    work = ["Read", "Bash", "Edit", "Bash", "Edit"]
    sessions = [("long", "/home/ada/shop", 0, 150, "claude-opus-5-6", work)]
    sessions += [(f"short-{n}", "/home/ada/blog", n, 30, "claude-opus-5-6", work)
                 for n in range(5)]
    sessions += [("helper", "/home/ada/blog", 4, 20, "claude-haiku-5-5", ["Grep", "Read"], True)]
    for name, project, *rest in sessions:
        path = projects / project.replace("/", "-") / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(line) + "\n"
                                for line in session(name, project, *rest)), encoding="utf-8")
    return projects.parent


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 examples/make_sample.py FOLDER")
    print(f"Wrote {make_sample(sys.argv[1])}")
