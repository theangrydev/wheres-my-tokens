"""Tests for the numbers in the summary and daily reports, and for the filters."""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from samples import line, profile, write
from test_cli import CliTest

# On Opus 5.6 each of these is a round number of dollars per million tokens:
# $4 input, $20 output, $5 cache writes, $0.20 cache reads
TOKENS = {"input_tokens": 1_000_000, "output_tokens": 100_000,
          "cache_creation_input_tokens": 200_000, "cache_read_input_tokens": 5_000_000}
COST = 4 + 2 + 1 + 1


def row(text, name):
    found = next(l for l in text.splitlines() if l.strip().startswith(name))
    return re.split(r"\s{2,}", found.strip())[1:]


class SummaryTest(CliTest):
    def test_totals(self):
        self.transcript(line("r1", usage=TOKENS), line("r2", usage=TOKENS))
        out, _ = self.run_main("summary")
        self.assertEqual(row(out, "Input tokens"), ["2.0M", "2,000,000", "15.9%"])
        self.assertEqual(row(out, "Output tokens"), ["200.0K", "200,000", "1.6%"])
        self.assertEqual(row(out, "Cache creation"), ["400.0K", "400,000", "3.2%"])
        self.assertEqual(row(out, "Cache read"), ["10.0M", "10,000,000", "79.4%"])
        self.assertEqual(row(out, "claude-opus-5-6"),
                         ["2", "12.6M", "10.0M", "200.0K", f"${2 * COST}.00"])

    def test_profiles(self):
        self.transcript(line("r1", usage=TOKENS))
        other = profile(self.root, ".claude-two")
        write(other.path / "projects/-demo/b.jsonl", line("r2", session="s2", usage=TOKENS),
              line("r3", session="s2", usage=TOKENS))
        out, _ = self.run_main("--profile", str(other.path), "summary")
        table = out.split("By Profile")[1]
        self.assertEqual(row(table, ".claude "), ["1", "1", "6.3M", f"${COST}.00"])
        self.assertEqual(row(table, ".claude-two"), ["1", "2", "12.6M", f"${2 * COST}.00"])


class DailyTest(CliTest):
    def test_days_and_weekdays(self):
        self.transcript(  # Two Mondays and a Tuesday
            line("r1", time="2026-12-14T12:00:00Z", usage=TOKENS),
            line("r2", time="2026-12-21T12:00:00Z", usage=TOKENS),
            line("r3", time="2026-12-21T13:00:00Z", session="s2", usage=TOKENS),
            line("r4", time="2026-12-22T12:00:00Z", usage=TOKENS), name="a")
        out, _ = self.run_main("daily")
        self.assertEqual(row(out, "2026-12-21")[:5], ["1", "2", "12.6M", "200.0K", f"${2 * COST}.00"])
        weekdays = out.split("Day of Week")[1]
        self.assertEqual(row(weekdays, "Monday"), ["2", "18.9M", "9.4M"])
        self.assertEqual(row(weekdays, "Tuesday"), ["1", "6.3M", "6.3M"])
        self.assertEqual(row(weekdays, "Sunday"), ["0", "0", "0"])
        spikes = out.split("Spike Days")[1]
        self.assertLess(spikes.index("2026-12-21"), spikes.index("2026-12-14"))


class SessionTest(CliTest):
    def setUp(self):
        super().setUp()
        for name, turns in ("a-small", 1), ("b-large", 3), ("c-middle", 2):
            self.transcript(*(line(f"{name}{i}", session=name, cwd=f"/work/{name}", usage=TOKENS)
                              for i in range(turns)), name=name)

    def test_the_most_expensive_come_first(self):
        table = self.run_main("limits")[0].split("Most Expensive Sessions")[1]
        self.assertEqual(row(table, "b-large"),
                         ["/work/b-large", "claude-opus-5-6", "3", f"${3 * COST}.00", "50.0%",
                          f"${COST}.00"])
        self.assertLess(table.index("b-large"), table.index("c-middle"))
        self.assertLess(table.index("c-middle"), table.index("a-small"))

    def test_n_limits_the_lists(self):
        out = self.run_main("-n", "1", "limits")[0]
        self.assertIn("/work/b-large", out)
        self.assertNotIn("/work/c-middle", out)


class FilterTest(CliTest):
    def turns(self, *args):
        self.out, self.err = self.run_main(*args, "summary")
        found = re.search(r"API turns: +(\d+)", self.out)
        return found and int(found[1])

    def test_project_and_model(self):
        self.transcript(line("r1", cwd="/work/Shop"), line("r2", model="claude-haiku-5-5"), name="a")
        self.transcript(line("r3", cwd="/work/blog"), name="b")
        self.assertEqual(self.turns(), 3)
        self.assertEqual(self.turns("--project", "shop"), 2)
        self.assertEqual(self.turns("--model", "HAIKU"), 1)
        self.assertIsNone(self.turns("--project", "nothing"))
        self.assertIn("No data after applying filters", self.err)

    def test_profile(self):
        self.transcript(line("r1"), line("r2"))
        other = profile(self.root, ".claude-work")
        write(other.path / "projects/-demo/b.jsonl", line("r3"))
        both = ["--profile", str(other.path)]
        self.assertEqual(self.turns(*both), 3)
        self.assertEqual(self.turns(*both, "--profile-filter", "work"), 1)
        self.assertIsNone(self.turns(*both, "--profile-filter", "nothing"))
        self.assertIn(".claude, .claude-work", self.err)

    def test_a_profile_that_shares_its_projects_with_another(self):
        # The requests count for the first profile, but the filter wants the second
        self.transcript(line("r1"))
        linked = self.root / ".claude-work"
        linked.mkdir()
        (linked / "projects").symlink_to(self.profile.path / "projects")
        both = ["--profile", str(linked)]
        self.assertEqual(self.turns(*both), 1)
        self.assertEqual(self.turns(*both, "--profile-filter", "work"), 1)

    def test_output_that_cannot_show_the_bars(self):
        self.transcript(line("r1"))
        done = subprocess.run(
            [sys.executable, "-m", "wheres_my_tokens", "--no-cache", "--profile",
             str(self.profile.path), "limits"], capture_output=True,
            cwd=Path(__file__).parent.parent, env=os.environ | {"PYTHONIOENCODING": "cp1252"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(b"What to Change", done.stdout)


del CliTest  # Its own tests run in test_cli

if __name__ == "__main__":
    unittest.main()
