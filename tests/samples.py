"""Made-up Claude Code transcripts for the tests."""

import json
from pathlib import Path

from wheres_my_tokens.models import Profile

TEXT = {"type": "text", "text": "Done."}
THINKING = {"type": "thinking", "thinking": "Hmm, let me see."}


def tool(name, id="t1"):
    return {"type": "tool_use", "id": id, "name": name, "input": {}}


def line(request="r1", *content, session="s1", time="2026-12-20T10:00:00Z",
         model="claude-opus-5-6", cwd="/demo", usage=None, **extra):
    """One assistant line of a transcript."""
    counts = {"input_tokens": 10, "output_tokens": 20,
              "cache_creation_input_tokens": 30, "cache_read_input_tokens": 40}
    counts.update(usage or {})
    return {"type": "assistant", "requestId": request, "sessionId": session,
            "timestamp": time, "cwd": cwd,
            "message": {"id": f"msg-{request}", "model": model,
                        "content": list(content), "usage": counts}, **extra}


def write(path, *lines):
    """Write a transcript. A string is written as it is, for broken lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((l if isinstance(l, str) else json.dumps(l)) + "\n" for l in lines),
                    encoding="utf-8")
    return path


def profile(root, name=".claude", email=None):
    path = Path(root) / name
    (path / "projects" / "-demo").mkdir(parents=True, exist_ok=True)
    return Profile(path=path, name=name, email=email)
