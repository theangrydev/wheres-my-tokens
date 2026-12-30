"""Tests for the cache of parsed transcripts."""

import contextlib
import io
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samples import line, profile, write
from wheres_my_tokens import cache, loader


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")})
        env.start()
        self.addCleanup(env.stop)

        self.one = profile(self.root, ".claude")
        self.two = profile(self.root, ".claude-two")
        self.a = write(self.one.path / "projects/-demo/a.jsonl", line("a1"))
        self.b = write(self.one.path / "projects/-demo/b.jsonl", line("b1"))
        self.c = write(self.two.path / "projects/-demo/c.jsonl", line("c1"))

    def load(self, *profiles, **options):
        """The ids of the requests, and the files that had to be parsed."""
        parsed = []

        def spy(path, name):
            parsed.append(path.name)
            return original(path, name)

        original = loader.extract_turns_from_file
        with mock.patch.object(loader, "extract_turns_from_file", spy), \
                contextlib.redirect_stderr(io.StringIO()):
            turns = cache.load_with_cache(list(profiles), **options)
        return sorted(t.request_id for t in turns), sorted(parsed)

    def test_the_second_run_parses_nothing(self):
        self.assertEqual(self.load(self.one), (["a1", "b1"], ["a.jsonl", "b.jsonl"]))
        self.assertEqual(self.load(self.one), (["a1", "b1"], []))

    def test_only_the_changed_file_is_parsed_again(self):
        self.load(self.one)
        write(self.b, line("b1"), line("b2"))
        self.assertEqual(self.load(self.one), (["a1", "b1", "b2"], ["b.jsonl"]))

    def test_a_file_of_the_same_size_or_time_is_a_changed_file(self):
        self.load(self.one)
        old = self.b.stat()
        write(self.b, line("b9"))  # The same size
        self.assertEqual(self.load(self.one)[0], ["a1", "b9"])
        write(self.b, line("b9"), line("b10"))
        os.utime(self.b, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.load(self.one)
        write(self.b, line("b9"))
        os.utime(self.b, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertEqual(self.load(self.one)[0], ["a1", "b9"])

    def test_a_file_that_got_older_is_a_changed_file(self):
        # Restored from a backup, for example
        self.load(self.one)
        write(self.b, line("b9"))
        os.utime(self.b, (1_000_000_000, 1_000_000_000))
        self.assertEqual(self.load(self.one)[0], ["a1", "b9"])

    def test_one_profile_after_all_of_them_gives_that_one(self):
        # It used to give every profile that was in the cache
        self.load(self.one, self.two)
        self.assertEqual(self.load(self.two), (["c1"], []))

    def test_profiles_keep_each_others_place(self):
        self.load(self.one)
        self.load(self.two)
        self.assertEqual(self.load(self.one, self.two), (["a1", "b1", "c1"], []))

    def test_a_cached_turn_has_the_name_of_the_profile_that_asks(self):
        renamed = type(self.one)(path=self.one.path, name="~/one/.claude")
        self.load(self.one)
        with contextlib.redirect_stderr(io.StringIO()):
            turns = cache.load_with_cache([renamed])
        self.assertEqual({t.profile_name for t in turns}, {"~/one/.claude"})

    def test_a_deleted_file_is_forgotten(self):
        self.load(self.one)
        self.b.unlink()
        self.assertEqual(self.load(self.one), (["a1"], []))

    def test_refresh_parses_everything(self):
        self.load(self.one)
        self.assertEqual(self.load(self.one, refresh=True)[1], ["a.jsonl", "b.jsonl"])

    def test_without_the_cache_nothing_is_written(self):
        self.assertEqual(self.load(self.one, use_cache=False)[0], ["a1", "b1"])
        self.assertFalse(cache.get_cache_path().exists())

    def test_a_damaged_or_old_cache_is_ignored(self):
        path = cache.get_cache_path()
        path.parent.mkdir(parents=True)
        for content in (b"rubbish", pickle.dumps([1]), pickle.dumps({"version": 1, "turns": []})):
            path.write_bytes(content)
            self.assertEqual(self.load(self.one)[0], ["a1", "b1"], content)

    def test_a_cache_that_cannot_be_written_does_not_stop_the_report(self):
        (self.root / "cache").write_text("a file where the folder should be")
        self.assertEqual(self.load(self.one)[0], ["a1", "b1"])

    def test_no_half_written_cache_is_left(self):
        self.load(self.one)
        self.assertEqual([p.name for p in cache.get_cache_path().parent.iterdir()], ["turns.pkl"])


if __name__ == "__main__":
    unittest.main()
