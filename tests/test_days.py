"""Tests for usage by day, in the daily report and the charts."""

import importlib.util
import unittest
from datetime import date, datetime, timezone

from samples import line
from test_cli import CliTest
from wheres_my_tokens.models import Turn
from wheres_my_tokens.visualizations import bubble_sizes, daily_model_tokens, daily_token_types


def turn(day, model="m", **tokens):
    return Turn(f"{day}-{model}", "s", "p", "d", "/d", model,
                datetime(2026, 12, day, 12, tzinfo=timezone.utc), **tokens)


class ChartDataTest(unittest.TestCase):
    def test_a_day_without_usage_is_zero(self):
        # The chart used to draw a straight line across it, as if it had some
        days, types = daily_token_types([turn(4, input_tokens=7), turn(1, input_tokens=5)])
        self.assertEqual(days, [date(2026, 12, d) for d in (1, 2, 3, 4)])
        self.assertEqual(types, {"input": [5, 0, 0, 7], "output": [0] * 4,
                                 "cache_create": [0] * 4, "cache_read": [0] * 4})

    def test_models_after_the_first_ones_are_added_up(self):
        # They used to be left out, so the bars were too short
        turns = [turn(1, "big", input_tokens=100), turn(2, "big", input_tokens=100),
                 turn(2, "middle", input_tokens=50),
                 turn(1, "small", input_tokens=3), turn(2, "tiny", input_tokens=2)]
        days, models = daily_model_tokens(turns, top=2)
        self.assertEqual(models, {"big": [100, 100], "middle": [0, 50], "Other models": [3, 2]})

    def test_no_other_models_when_all_are_shown(self):
        self.assertEqual(list(daily_model_tokens([turn(1, "big", input_tokens=1)], top=2)[1]),
                         ["big"])


class BubbleTest(unittest.TestCase):
    def test_the_longest_session_does_not_cover_the_chart(self):
        # Three points a turn made a session of 50,000 turns wider than the chart
        self.assertEqual(bubble_sizes([50_000, 25_000, 1]), [1200, 600, 10])
        self.assertEqual(bubble_sizes([2]), [1200])


class DailyReportTest(CliTest):
    def test_the_trend_has_a_place_for_every_day(self):
        self.transcript(line("r1", time="2026-12-01T12:00:00Z"),
                        line("r2", time="2026-12-05T12:00:00Z"))
        self.assertIn("2026-12-01 █▁▁▁█ 2026-12-05", self.run_main("daily")[0])

    def test_the_last_30_days_are_days_of_the_calendar(self):
        self.transcript(line("r1", time="2026-10-01T12:00:00Z"),
                        line("r2", time="2026-12-05T12:00:00Z"))
        table = self.run_main("daily")[0].split("Last 30 Days")[1].split("Trend")[0]
        self.assertIn("2026-12-05", table)
        self.assertNotIn("2026-10-01", table)


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
class ChartFileTest(CliTest):
    def test_every_chart_is_written(self):
        self.transcript(*(line(f"r{i}", time=f"2026-12-{i:02}T12:00:00Z", model=f"m{i % 7}")
                          for i in range(1, 20)))
        out = self.root / "charts"
        _, err = self.run_main("--output-dir", str(out), "visualize")
        self.assertEqual(self.exit, 0, err)
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["daily_usage.png", "model_timeline.png", "session_bubble.png"])


del CliTest  # Its own tests run in test_cli

if __name__ == "__main__":
    unittest.main()
