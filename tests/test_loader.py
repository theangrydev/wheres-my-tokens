"""Tests for reading the transcripts."""

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from samples import TEXT, THINKING, line, profile, tool, write
from wheres_my_tokens.loader import extract_turns_from_file, load_all_turns


class LoaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def turns(self, *lines):
        path = write(self.root / "projects" / "-demo" / "s1.jsonl", *lines)
        return extract_turns_from_file(path, ".claude")


class OneRequestOnManyLinesTest(LoaderTest):
    """Claude Code writes a line for each block of a response."""

    def test_tools_and_thinking_of_every_line_are_kept(self):
        turn, = self.turns(line("r1", THINKING), line("r1", tool("Edit", "t1")),
                           line("r1", tool("Bash", "t2")), line("r1", TEXT))
        self.assertEqual(turn.tool_uses, ["Edit", "Bash"])
        self.assertTrue(turn.has_thinking)
        self.assertEqual(turn.thinking_text_len, len(THINKING["thinking"]))

    def test_a_block_that_is_written_twice_counts_once(self):
        turn, = self.turns(line("r1", THINKING, tool("Edit", "t1")),
                           line("r1", THINKING, tool("Edit", "t1"), tool("Edit", "t2")))
        self.assertEqual(turn.tool_uses, ["Edit", "Edit"])
        self.assertEqual(turn.thinking_text_len, len(THINKING["thinking"]))

    def test_the_last_line_has_the_token_counts(self):
        turn, = self.turns(line("r1", usage={"output_tokens": 1}),
                           line("r1", usage={"output_tokens": 500}))
        self.assertEqual((turn.input_tokens, turn.output_tokens), (10, 500))

    def test_the_session_and_how_long_cache_writes_are_kept(self):
        turn, = self.turns(line("r1", session="s2", usage={"cache_creation": {
            "ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 20}}))
        self.assertEqual(turn.session_id, "s2")
        self.assertEqual((turn.ephemeral_5m_tokens, turn.ephemeral_1h_tokens), (10, 20))

    def test_a_message_that_claude_code_wrote_itself_is_no_turn(self):
        self.assertEqual(self.turns(line("r1", TEXT, model="<synthetic>")), [])

    def test_redacted_thinking_is_thinking(self):
        turn, = self.turns(line("r1", {"type": "redacted_thinking", "data": "x"}))
        self.assertTrue(turn.has_thinking)


class BrokenLineTest(LoaderTest):
    """One odd line must not cost the rest of the file."""

    def test_lines_that_are_not_objects_are_skipped(self):
        self.assertEqual(len(self.turns(line("r1"), "[]", "7", "null", "{broken", line("r2"))), 2)

    def test_a_file_that_is_not_all_utf8_is_read(self):
        path = write(self.root / "projects" / "-demo" / "s1.jsonl", line("r1"))
        with open(path, "ab") as f:
            f.write(b'{"type": "user", "text": "\xff\xfe"}\n')
        self.assertEqual(len(extract_turns_from_file(path, ".claude")), 1)

    def test_null_counts_are_zero(self):
        turn, = self.turns(line("r1", usage={"cache_creation_input_tokens": None,
                                             "output_tokens": None, "cache_creation": None}))
        self.assertEqual(turn.total_tokens, 50)

    def test_a_line_with_no_counts_is_skipped(self):
        nothing = dict.fromkeys(["input_tokens", "output_tokens", "cache_creation_input_tokens",
                                 "cache_read_input_tokens"])
        self.assertEqual(self.turns(line("r1", usage=nothing)), [])

    def test_null_text_fields(self):
        turn, = self.turns(line("r1", {"type": "thinking", "thinking": None}, model=None,
                                cwd=None, version=None))
        self.assertEqual((turn.model, turn.version, turn.project_path),
                         ("unknown", "", "/demo"))

    def test_requests_without_ids_are_all_kept(self):
        lines = []
        for _ in range(50):
            without = line(None)
            del without["message"]["id"]
            lines.append(without)
        self.assertEqual(len(self.turns(*lines)), 50)


class TimestampTest(LoaderTest):
    def test_a_missing_time_is_taken_from_the_line_before(self):
        # It used to become the time of the run, so old usage showed up today
        turns = self.turns(line("r1"), line("r2", time=None), line("r3", time="soon"))
        self.assertEqual({t.timestamp for t in turns},
                         {datetime(2026, 12, 20, 10, tzinfo=timezone.utc)})

    def test_with_no_time_at_all_the_file_has_one(self):
        path = write(self.root / "projects" / "-demo" / "s1.jsonl", line("r1", time=None))
        os.utime(path, (1_700_000_000, 1_700_000_000))
        turn, = extract_turns_from_file(path, ".claude")
        self.assertEqual(turn.timestamp, datetime.fromtimestamp(1_700_000_000, timezone.utc))

    def test_a_time_without_a_zone_is_utc(self):
        turn, = self.turns(line("r1", time="2026-12-20T10:00:00"))
        self.assertEqual(turn.timestamp, datetime(2026, 12, 20, 10, tzinfo=timezone.utc))


class ProjectTest(LoaderTest):
    def test_a_subagent_belongs_to_the_project_it_ran_in(self):
        path = write(self.root / "projects" / "-demo" / "s1" / "subagents" / "agent-1.jsonl",
                     line("r1", cwd=None))
        turn, = extract_turns_from_file(path, ".claude")
        self.assertEqual((turn.project_dir, turn.project_path), ("-demo", "/demo"))


class SameRequestInManyFilesTest(LoaderTest):
    """Resuming or forking a session copies its history to a new file."""

    def test_a_copied_request_counts_once(self):
        p = profile(self.root)
        write(p.path / "projects/-demo/a.jsonl", line("r1"), line("r2"))
        write(p.path / "projects/-demo/b.jsonl", line("r1", session="s2"), line("r2", session="s2"),
              line("r3", session="s2"))
        turns = load_all_turns([p], progress=False)
        self.assertEqual(sorted(t.request_id for t in turns), ["r1", "r2", "r3"])

    def test_profiles_that_share_a_folder_count_once(self):
        p = profile(self.root)
        write(p.path / "projects/-demo/a.jsonl", line("r1"))
        linked = self.root / ".claude-linked"
        linked.mkdir()
        (linked / "projects").symlink_to(p.path / "projects")
        other = type(p)(path=linked, name=linked.name)
        self.assertEqual(len(load_all_turns([p, other], progress=False)), 1)

    def test_the_copy_with_the_most_output_is_the_finished_one(self):
        p = profile(self.root)
        write(p.path / "projects/-demo/a.jsonl", line("r1", usage={"output_tokens": 1}))
        write(p.path / "projects/-demo/b.jsonl", line("r1", usage={"output_tokens": 900}))
        turn, = load_all_turns([p], progress=False)
        self.assertEqual(turn.output_tokens, 900)

    def test_a_copy_in_a_subagents_file_is_the_main_conversation(self):
        p = profile(self.root)
        write(p.path / "projects/-demo/s1.jsonl", line("r1"))
        write(p.path / "projects/-demo/s1/subagents/agent.jsonl",
              line("r1", isSidechain=True), line("r2", isSidechain=True))
        self.assertEqual({t.request_id: t.is_sidechain for t in load_all_turns([p], progress=False)},
                         {"r1": False, "r2": True})

    def test_requests_without_ids_in_two_files_are_both_kept(self):
        p = profile(self.root)
        without = line(None)
        del without["message"]["id"]
        write(p.path / "projects/-demo/a.jsonl", without)
        write(p.path / "projects/-demo/b.jsonl", without)
        self.assertEqual(len(load_all_turns([p], progress=False)), 2)


if __name__ == "__main__":
    unittest.main()
