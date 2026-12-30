"""Tests for the command line: options, filters and whole reports."""

import contextlib
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from samples import line, profile, write
from wheres_my_tokens import visualizations
from wheres_my_tokens.cli import main
from wheres_my_tokens.reports import analyze, daily, limit_impact, summary


def sum_of_whole_numbers(items):
    """Since Python 3.12, sum() adds decimals more exactly, so a cost could be a cent apart."""
    total = sum(items)
    if isinstance(total, float):
        raise AssertionError("Add decimals with math.fsum, which is the same on every Python")
    return total


class CliTest(unittest.TestCase):
    def setUp(self):
        for module in (analyze, daily, limit_impact, summary, visualizations):
            checked = mock.patch.object(module, "sum", sum_of_whole_numbers, create=True)
            checked.start()
            self.addCleanup(checked.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.zone("UTC")
        self.profile = profile(self.root)

    def zone(self, name):
        """Run the rest of the test in a time zone."""
        if not hasattr(time, "tzset"):
            self.skipTest("Windows can't change the time zone of a running program")
        env = mock.patch.dict(os.environ, {"TZ": name})
        env.start()
        time.tzset()
        self.addCleanup(time.tzset)
        self.addCleanup(env.stop)

    def transcript(self, *lines, name="a"):
        write(self.profile.path / "projects" / "-demo" / f"{name}.jsonl", *lines)

    def run_main(self, *args):
        """What a command printed: its report, and its messages."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main(["--no-cache", "--profile", str(self.profile.path), *args])
                self.exit = 0
            except SystemExit as e:
                self.exit = e.code
        return out.getvalue(), err.getvalue()


class DateFilterTest(CliTest):
    def setUp(self):
        super().setUp()
        self.transcript(line("r1", time="2026-12-19T23:30:00Z"),
                        line("r2", time="2026-12-20T00:30:00Z"),
                        line("r3", time="2026-12-20T23:30:00Z"),
                        line("r4", time="2026-12-21T00:30:00Z"))

    def analyzed(self, *args):
        err = self.run_main(*args, "summary")[1]
        return int(err.split("Analyzing ")[1].split()[0])

    def test_until_includes_the_day_it_names(self):
        self.assertEqual(self.analyzed("--until", "2026-12-20"), 3)

    def test_since_and_until_the_same_day_is_that_day(self):
        self.assertEqual(self.analyzed("--since", "2026-12-20", "--until", "2026-12-20"), 2)

    def test_days_are_local(self):
        self.zone("Asia/Tokyo")  # Nine hours ahead: 15:00 UTC is the next day
        self.assertEqual(self.analyzed("--since", "2026-12-20", "--until", "2026-12-20"), 2)
        self.assertEqual(self.analyzed("--since", "2026-12-21"), 2)
        daily = self.run_main("daily")[0]
        self.assertIn("2026-12-21", daily)
        self.assertNotIn("2026-12-19", daily)

    def test_a_date_that_is_not_one(self):
        err = self.run_main("--since", "20/12/2026", "summary")[1]
        self.assertEqual(self.exit, 2)
        self.assertIn("20/12/2026", err)
        self.assertIn("YYYY-MM-DD", err)


class OptionTest(CliTest):
    def test_the_number_of_items_must_be_positive(self):
        for n in ("0", "-3"):
            self.run_main("-n", n, "limits")
            self.assertEqual(self.exit, 2)


if __name__ == "__main__":
    unittest.main()
