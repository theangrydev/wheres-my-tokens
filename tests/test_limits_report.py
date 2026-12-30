"""Tests for the limits report, from transcripts to printed text."""

import re
import unittest

from samples import THINKING, line, tool
from test_cli import CliTest

# A request that costs $1 on Opus 5.6 ($20 per million output tokens)
ONE_DOLLAR = {"input_tokens": 0, "output_tokens": 50_000,
              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def costs(dollars, **more):
    return {key: int(n * dollars) for key, n in ONE_DOLLAR.items()} | more


class LimitsReportTest(CliTest):
    def report(self, *lines):
        self.transcript(*lines)
        out, err = self.run_main("limits")
        self.assertEqual(self.exit, 0, err)
        return out

    def section(self, report, title):
        return report.split(f"--- {title}")[1].split("\n---")[0]

    def row(self, text, name):
        return re.split(r"\s{2,}", next(l for l in text.splitlines() if l.startswith(name)))

    def session(self, n, dollars=0.01, start=0, **more):
        """n requests, one a minute."""
        return [line(f"r{start + i}-{more.get('session')}",
                     time=f"2026-12-20T{10 + (start + i) // 60}:{(start + i) % 60:02}:00Z",
                     usage=costs(dollars), **more) for i in range(n)]


class ActionTest(LimitsReportTest):
    def test_older_and_newer_tool_names(self):
        report = self.report(
            line("r1", tool("Task"), usage=costs(1)), line("r2", tool("Agent"), usage=costs(1)),
            line("r3", tool("MultiEdit"), usage=costs(1)),
            line("r4", tool("NotebookEdit"), usage=costs(1)), line("r5", tool("Edit"), usage=costs(1)),
            line("r6", tool("mcp__x__y"), usage=costs(1)))
        actions = self.section(report, "Limit Cost by Action Type")
        self.assertEqual(self.row(actions, "Spawning subagent")[1:4], ["$2.00", "33.3%", "2"])
        self.assertEqual(self.row(actions, "Writing/editing code")[1:4], ["$3.00", "50.0%", "3"])
        self.assertEqual(self.row(actions, "MCP tool calls")[1:4], ["$1.00", "16.7%", "1"])

    def test_the_bars_are_in_dollars(self):
        actions = self.section(self.report(line("r1", usage=costs(3))), "Limit Cost by Action Type")
        self.assertIn("█ $3.00", actions)


class ProjectTest(LimitsReportTest):
    def test_cache_writes_are_shown_for_each_project(self):
        report = self.report(line("r1", usage=costs(1, cache_creation_input_tokens=1_500_000)))
        projects = self.section(report, "Where Your Limit Budget Goes")
        self.assertIn("Cache Written", projects)
        self.assertEqual(self.row(projects, "/demo")[3], "1.5M")


class GrowthTest(LimitsReportTest):
    def test_subagents_do_not_count_as_later_turns(self):
        # Their small conversations made the main one look as if it got cheaper
        main = self.session(30, 1, session="s")
        side = self.session(30, 0.01, start=30, session="s", isSidechain=True)
        growth = self.section(self.report(*main, *side), "Cost Growth Over Session Length")
        self.assertEqual(self.row(growth, "turns 26-50")[1:3], ["5", "$1.00"])

    def test_a_fork_goes_on_from_where_its_history_ends(self):
        # The report must not depend on which of the two files is read first
        def growth_and_advice(original, fork):
            main = [line(f"r{i}", session="s", time=f"2026-12-20T10:{i:02}:00Z",
                         usage=costs(0.02 * (i + 1))) for i in range(60)]
            more = [line(f"f{i}", session="f", time=f"2026-12-20T11:{i:02}:00Z",
                         usage=costs(0.02 * (i + 61))) for i in range(40)]
            self.transcript(*main, name=original)
            self.transcript(*(l | {"sessionId": "f"} for l in main), *more, name=fork)
            out, _ = self.run_main("limits")
            return self.section(out, "Cost Growth"), self.section(out, "What to Change")

        growth, advice = growth_and_advice("a", "b")
        self.assertEqual(self.row(growth, "turns 1-10")[1:3], ["10", "$0.11"])
        self.assertEqual(self.row(growth, "turns 51-100")[1:3], ["50", "$1.51"])
        self.assertEqual(growth_and_advice("b", "a"), (growth, advice))

    def test_a_filter_that_leaves_out_the_start(self):
        lines = [line(f"r{i}", time=f"2026-12-{20 + i // 30}T10:{i % 30:02}:00Z", usage=costs(1))
                 for i in range(60)]
        self.transcript(*lines)
        out, _ = self.run_main("--since", "2026-12-21", "limits")
        self.assertEqual(self.row(self.section(out, "Cost Growth"), "turns 26-50")[1:],
                         ["20", "$1.00", "n/a"])
        self.assertNotIn("Start fresh sessions", out)

    def test_no_long_session(self):
        growth = self.section(self.report(line("r1")), "Cost Growth Over Session Length")
        self.assertIn("No session with 20 turns or more", growth)


class AdviceTest(LimitsReportTest):
    TITLE = "What to Change"

    def advice(self, *lines):
        return self.section(self.report(*lines), self.TITLE)

    def test_subagents_are_a_share_and_not_a_saving(self):
        # The main conversation would have done that work, at some cost
        advice = self.advice(line("r1", usage=costs(1)),
                             line("r2", usage=costs(3), isSidechain=True))
        self.assertIn("Reduce subagent spawning (75% of the budget goes here)", advice)
        self.assertNotIn("saves", advice)

    def test_writing_whole_files_is_compared_with_editing(self):
        lines = [line(f"w{i}", tool("Write"), usage=costs(3)) for i in range(5)]
        lines += [line(f"e{i}", tool("Edit"), usage=costs(1)) for i in range(5)]
        advice = self.advice(*lines)
        # Five turns that cost $3 and not $1 are $10 of $20
        self.assertIn("Prefer Edit over Write for modifications (up to 50% less)", advice)

    def test_edits_alone_are_no_reason_to_write_less(self):
        lines = [line(f"e{i}", tool("Edit"), usage=costs(3)) for i in range(5)]
        lines += [line(f"b{i}", tool("Bash"), usage=costs(1)) for i in range(5)]
        self.assertNotIn("Prefer Edit", self.advice(*lines))

    def test_there_is_no_combined_total(self):
        # The parts overlap, and used to add up to more than 100%
        lines = [line(f"t{i}", THINKING, tool("Write"), usage=costs(5), isSidechain=True)
                 for i in range(5)]
        lines += [line(f"e{i}", tool("Edit"), usage=costs(1)) for i in range(5)]
        advice = self.advice(*lines)
        self.assertNotIn("Combined", advice)
        self.assertIn("overlap", advice)

    def test_long_sessions_leave_subagents_out(self):
        main = self.session(60, 0.01, session="s")
        side = self.session(60, 1, start=60, session="s", isSidechain=True)
        self.assertNotIn("Start fresh sessions", self.advice(*main, *side))

    def test_long_sessions(self):
        lines = self.session(50, 0.01, session="s") + self.session(10, 0.05, start=50, session="s")
        # Ten turns that cost $0.05 and not $0.01 are $0.40 of $1.00
        self.assertIn("Start fresh sessions more often (up to 40% less)", self.advice(*lines))

    def test_the_largest_comes_first(self):
        lines = [line("r1", usage=costs(1), isSidechain=True)]
        lines += [line(f"w{i}", tool("Write"), usage=costs(3)) for i in range(5)]
        lines += [line(f"e{i}", tool("Edit"), usage=costs(1)) for i in range(5)]
        lines[0]["message"]["usage"]["output_tokens"] *= 2
        advice = self.advice(*lines)
        self.assertLess(advice.index("1. Prefer Edit"), advice.index("2. Reduce subagent"))

    def test_the_cost_of_thinking(self):
        report = self.report(line("r1", THINKING, usage=costs(3)), line("r2", usage=costs(1)),
                             line("r3", usage=costs(1)))
        self.assertIn("Turns with thinking:    1 ($3.00 total, avg $3.00/turn)", report)
        self.assertIn("Turns without thinking: 2 ($2.00 total, avg $1.00/turn)", report)
        self.assertIn("costs 3.0x as much", report)

    def test_usage_without_any_cost(self):
        nothing = {"input_tokens": 0, "output_tokens": 0,
                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        self.assertIn("No significant", self.advice(line("r1", usage=nothing, isSidechain=True)))


class SummaryTest(CliTest):
    def test_the_insight_is_true(self):
        self.transcript(line("r1"))
        out, _ = self.run_main("summary")
        self.assertNotIn("exponential", out)
        self.assertIn("twice as long", out)

    def test_all_runs_every_text_report(self):
        self.transcript(line("r1"))
        out, _ = self.run_main("all")
        for title in ("LIMIT IMPACT ANALYSIS", "Summary Dashboard", "Daily Usage Report"):
            self.assertIn(title, out)


del CliTest  # Its own tests run in test_cli

if __name__ == "__main__":
    unittest.main()
