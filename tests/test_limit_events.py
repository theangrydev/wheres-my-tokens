"""Tests for telling limit events apart, and for the numbers fitted to them."""

import contextlib
import importlib.util
import io
import json
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from samples import line, profile, write
from test_cli import CliTest
from wheres_my_tokens.models import Turn
from wheres_my_tokens.reports.analyze import (
    _correlations, _find_rate_limit_events, _limit_window_key, _reset_delta_hours, _Usage,
)

SESSION = "You've hit your session limit · resets 4pm (UTC)"
WEEKLY = "You've hit your weekly limit · resets Dec 24 at 9pm (UTC)"


def limit(text, time, error="rate_limit"):
    return {"type": "assistant", "timestamp": time, "sessionId": "s1", "error": error,
            "message": {"model": "<synthetic>", "content": [{"type": "text", "text": text}]}}


def at(iso):
    return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)


class EventTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.one = profile(self.root, ".claude-one", "one@example.com")
        self.two = profile(self.root, ".claude-two", "two@example.com")

    def log(self, profile, *lines, name="a"):
        write(profile.path / "projects" / "-demo" / f"{name}.jsonl", *lines)

    def events(self, *profiles):
        with contextlib.redirect_stdout(io.StringIO()) as self.printed:
            return _find_rate_limit_events(list(profiles))


class RetryTest(EventTest):
    """Retries are one event. Different limits are not, however close."""

    def test_retries_are_one_event(self):
        self.log(self.one, *(limit(SESSION, f"2026-12-20T12:0{i}:00Z") for i in range(5)))
        self.assertEqual(len(self.events(self.one)), 1)

    def test_ten_minutes_later_is_another_event(self):
        self.log(self.one, limit(SESSION, "2026-12-20T12:00:00Z"),
                 limit(SESSION, "2026-12-20T12:10:00Z"))
        self.assertEqual(len(self.events(self.one)), 2)

    def test_two_accounts_at_the_same_time(self):
        self.log(self.one, limit(SESSION, "2026-12-20T12:00:00Z"))
        self.log(self.two, limit(SESSION, "2026-12-20T12:01:00Z"))
        self.assertEqual([e["profile"] for e in self.events(self.one, self.two)],
                         [".claude-one", ".claude-two"])

    def test_two_limits_of_one_account_at_the_same_time(self):
        self.log(self.one, limit(SESSION, "2026-12-20T12:00:00Z"),
                 limit(WEEKLY, "2026-12-20T12:01:00Z"))
        self.assertEqual([e["limit_type"] for e in self.events(self.one)], ["5-hour", "weekly"])

    def test_telemetry_does_not_replace_the_message(self):
        self.log(self.one, limit(SESSION, "2026-12-20T12:00:00Z"))
        folder = self.one.path / "telemetry"
        folder.mkdir()
        (folder / "1p_failed_events.1.json").write_text(json.dumps([{"event_data": {
            "event_name": "tengu_claudeai_limits_status_changed",
            "client_timestamp": "2026-12-20T12:01:00Z",
            "additional_metadata": {"status": "allowed", "hoursTillReset": 3}}}]))
        self.assertIn("conversation", [e["source"] for e in self.events(self.one)])

    def test_two_kinds_of_telemetry(self):
        folder = self.one.path / "telemetry"
        folder.mkdir()
        (folder / "1p_failed_events.1.json").write_text(json.dumps([{"event_data": {
            "event_name": "tengu_claudeai_limits_status_changed",
            "client_timestamp": f"2026-12-20T12:0{i}:00Z",
            "additional_metadata": {"status": status, "hoursTillReset": 3}}}
            for i, status in enumerate(["allowed", "allowed_warning"])]))
        self.assertEqual([e["status"] for e in self.events(self.one)],
                         ["allowed", "allowed_warning"])


class ReadingTest(EventTest):
    def test_an_odd_line_does_not_cost_the_rest_of_the_file(self):
        path = self.one.path / "projects" / "-demo" / "a.jsonl"
        write(path, "[]", limit(SESSION, "2026-12-20T12:00:00Z"))
        with open(path, "ab") as f:
            f.write(b'"\xff"\n' + json.dumps(limit(WEEKLY, "2026-12-20T13:00:00Z")).encode())
        self.assertEqual(len(self.events(self.one)), 2)

    def test_other_limits_are_not_usage_limits(self):
        # They were counted as unknown wording, which set off the alarm
        for text in ("prompt is too long: 210000 tokens exceeds the 200000 token limit",
                     "image exceeds the 5 MB limit"):
            self.log(self.one, limit(text, "2026-12-20T12:00:00Z", error="invalid_request"))
            self.assertEqual(self.events(self.one), [], text)

    def test_a_new_wording_still_sets_off_the_alarm(self):
        self.log(self.one, limit("You ran out of puff · resets 4pm (UTC)", "2026-12-20T12:00:00Z"))
        self.assertEqual(self.events(self.one)[0]["limit_type"], "unknown")
        self.assertIn("could not be classified", self.printed.getvalue())


class ResetTimeTest(unittest.TestCase):
    """The quoted reset is the identity of a limit, so read it as a moment."""

    def key(self, text, time):
        return _limit_window_key({"text": text, "timestamp": at(time),
                                  "group": "acct", "profile": "p"})

    def test_one_limit_across_midnight(self):
        self.assertEqual(self.key("resets 3am (UTC)", "2026-12-20T23:30:00"),
                         self.key("resets 3am (UTC)", "2026-12-21T00:30:00"))

    def test_the_same_reset_with_and_without_its_date(self):
        self.assertEqual(self.key("resets Dec 24 at 9pm (UTC)", "2026-12-20T12:00:00"),
                         self.key("resets 9pm (UTC)", "2026-12-24T12:00:00"))

    def test_the_time_zone_in_the_message_is_used(self):
        # 3pm in New York is 8pm UTC. Read as UTC, it was 5 minutes after the
        # first of these, and 23.5 hours after the second.
        text = "resets 3pm (America/New_York)"
        self.assertEqual(self.key(text, "2026-12-20T14:55:00"),
                         self.key(text, "2026-12-20T15:30:00"))
        self.assertAlmostEqual(_reset_delta_hours(text, at("2026-12-20T15:30:00")), 4.5)

    def test_an_unknown_time_zone_is_read_as_utc(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertAlmostEqual(
                _reset_delta_hours("resets 3pm (Mars/Olympus)", at("2026-12-20T14:00:00")), 1)
        self.assertIn("Mars/Olympus", err.getvalue())

    def test_a_retry_just_after_the_reset_is_about_that_reset(self):
        self.assertEqual(self.key("resets 4pm (UTC)", "2026-12-20T15:50:00"),
                         self.key("resets 4pm (UTC)", "2026-12-20T16:00:20"))
        self.assertAlmostEqual(
            _reset_delta_hours("resets 4pm (UTC)", at("2026-12-20T16:30:00")), 23.5)

    def test_a_reset_on_the_other_side_of_new_year(self):
        self.assertAlmostEqual(
            _reset_delta_hours("resets Jan 2 at 3am (UTC)", at("2026-12-31T12:00:00")), 39)
        self.assertAlmostEqual(
            _reset_delta_hours("resets Dec 31 at 11pm (UTC)", at("2027-01-01T00:00:00")), -1)


class ControlWindowTest(unittest.TestCase):
    """The windows that a fit is told had no limit hit."""

    HOUR = timedelta(hours=1)

    def setUp(self):
        self.start = at("2026-12-20T00:00:00")
        self.turns = [Turn(f"{name}{i}", "s", name, "d", "/d", "m", self.start + i * self.HOUR)
                      for i in range(21) for name in ("one", "two")]

    def ends(self, usage, group, events, stride=5, hits=(0, 20)):
        return [(end - self.start) // self.HOUR
                for end, _ in usage.controls(group, events, 5 * self.HOUR, stride * self.HOUR,
                                             [self.start + hour * self.HOUR for hour in hits])]

    def limit(self, hour, group):
        return {"timestamp": self.start + hour * self.HOUR, "group": group, "profile": group}

    def test_a_window_with_a_limit_is_left_out(self):
        usage = _Usage(self.turns)
        self.assertEqual(self.ends(usage, "one", []), [5, 10, 15])
        self.assertEqual(self.ends(usage, "one", [self.limit(7, "one")]), [5, 15])
        self.assertEqual(self.ends(usage, "one", [self.limit(10, "one")]), [5])
        self.assertEqual(self.ends(usage, "one", [self.limit(7, "two")]), [5, 10, 15])

    def test_any_kind_of_limit_leaves_its_window_out(self):
        # Work that one model's own limit cut short isn't ordinary use either
        for kind in ("5-hour", "weekly", "model", "extra-usage", "credits", "unknown"):
            event = self.limit(7, "one") | {"limit_type": kind}
            self.assertEqual(self.ends(_Usage(self.turns), "one", [event]), [5, 15], kind)

    def test_only_while_the_limit_is_known_to_be_in_force(self):
        # Months after a limit was lifted counted as months of not hitting it
        usage = _Usage(self.turns)
        self.assertEqual(self.ends(usage, "one", [], hits=(12, 6)), [10])
        self.assertEqual(self.ends(usage, "one", [], hits=(5, 10)), [5, 10])
        self.assertEqual(self.ends(usage, "one", [], hits=()), [])

    def test_windows_can_overlap(self):
        self.assertEqual(self.ends(_Usage(self.turns), "one", [], stride=4), [5, 9, 13, 17])

    def test_a_window_has_the_turns_of_its_whole_group(self):
        usage = _Usage(self.turns, {"one": "account", "two": "account"})
        window = usage.window("account", self.start, self.start + 2 * self.HOUR)
        self.assertEqual([t.request_id for t in window], ["one0", "two0", "one1", "two1", "one2", "two2"])
        self.assertEqual(usage.window("other", self.start, self.start), [])
        self.assertEqual(self.ends(usage, "nobody", []), [])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
class CorrelationTest(unittest.TestCase):
    def points(self, **changes):
        base = {"cost": 1.0, "total_tokens": 10, "cache_read_tokens": 4, "output_tokens": 3,
                "cache_creation_tokens": 2, "input_tokens": 0, "turns": 1}
        return [base | {k: v[i] for k, v in changes.items()} for i in range(3)]

    def test_a_feature_that_never_changes_has_no_correlation(self):
        # It was nan, with warnings, and put the table in a random order
        rows = _correlations(self.points(cost=[1.0, 2.0, 3.0], output_tokens=[1, 2, 3],
                                         turns=[3, 2, 1]))
        self.assertEqual(rows[0][0], "output_tokens")
        self.assertAlmostEqual(dict(rows)["turns"], -1)
        self.assertIsNone(dict(rows)["input_tokens"])
        self.assertIsNone(rows[-1][1])

    def test_when_every_cost_is_the_same(self):
        rows = _correlations(self.points(output_tokens=[1, 2, 3]))
        self.assertEqual({r for _, r in rows}, {None})


class AnalyzeTest(CliTest):
    def setUp(self):
        super().setUp()
        start = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
        lines = []
        for day in range(30):
            time = start + timedelta(days=day)
            busy = day % 3 == 0
            for i in range(8):
                lines.append(line(f"r{day}-{i}", time=(time + timedelta(minutes=i)).isoformat(),
                                  usage={"cache_creation_input_tokens":
                                         1000 * (day + 1) * (9 if busy else 1)}))
            if busy:
                lines.append(limit("You've hit your session limit · resets 4pm (UTC)",
                                   (time + timedelta(minutes=9)).isoformat()))
        self.transcript(*lines)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
    @mock.patch("wheres_my_tokens.reports.analyze._logistic_regression_analysis")
    def test_the_budget_at_each_limit(self, _):
        # Another folder of the same account, with half of the usage on the
        # first day, and a retry of its limit an hour later
        self.account(self.profile)
        other = profile(self.root, ".claude-two")
        self.account(other)
        write(other.path / "projects/-demo/b.jsonl",
              *(line(f"o{i}", time=f"2026-11-01T12:0{i}:00Z",
                     usage={"cache_creation_input_tokens": 9000}) for i in range(8)),
              limit("You've hit your session limit · resets 4pm (UTC)", "2026-11-01T13:09:00Z"))
        out, err = self.run_main("--profile", str(other.path), "--output-dir",
                                 str(self.root / "out"), "analyze", "--window", "5h")
        self.assertEqual(self.exit, 0, err)
        self.assertIn("2 profile dirs share this budget", out)
        self.assertIn("5-hour limit events: 11 raw, 10 unique windows", out)
        budgets = [re.split(r"\s{2,}", l)[2:4] for l in out.splitlines() if l.startswith("2026-11-")]
        # 16 turns that each write 9,000 tokens at $5 per million, and a little more
        self.assertEqual(budgets[0], ["$0.73", "16"])
        self.assertEqual([turns for _, turns in budgets[1:]], ["8"] * 9)
        self.assertIn(str(self.root / "out" / "5h"), out)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
    @mock.patch("wheres_my_tokens.reports.analyze._logistic_regression_analysis")
    def test_a_weekly_limit_has_the_usage_of_a_week(self, _):
        self.transcript(*(limit(f"You've hit your weekly limit · resets Nov {day} at 9pm (UTC)",
                                f"2026-11-{day}T13:00:00Z") for day in (10, 14, 18, 22, 26)),
                        name="b")
        out, err = self.run_main("--output-dir", str(self.root / "out"), "analyze", "--window", "1w")
        self.assertEqual(self.exit, 0, err)
        turns = [re.split(r"\s{2,}", l)[3] for l in out.splitlines() if l.startswith("2026-11-")]
        self.assertEqual(turns, ["56"] * 5)

    def account(self, profile):
        (profile.path / ".claude.json").write_text(
            json.dumps({"oauthAccount": {"emailAddress": "ada@example.com"}}))

    def test_few_events_are_not_enough(self):
        out, err = self.run_main("--output-dir", str(self.root / "out"),
                                 "analyze", "--window", "1w")
        self.assertEqual(self.exit, 0, err)
        self.assertIn("10 5-hour", out)
        self.assertIn("Not enough weekly limit events", out)

    def test_filters_are_refused(self):
        _, err = self.run_main("--model", "opus", "analyze")
        self.assertEqual(self.exit, 1)
        self.assertIn("cannot be used", err)
        self.assertNotIn("Loaded", err)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib")
                         and importlib.util.find_spec("sklearn"), "needs matplotlib and sklearn")
    def test_the_whole_report(self):
        folder = self.root / "out"
        out, err = self.run_main("--output-dir", str(folder), "analyze", "--window", "5h")
        self.assertEqual(self.exit, 0, err)
        self.assertNotIn("Could not generate", out)
        self.assertIn("Best model", out)
        self.assertEqual(sorted(p.name for p in (folder / "5h").iterdir()),
                         ["budget_timeline.png", "calibration_scatter.png",
                          "logistic_regression.png"])


del CliTest  # Its own tests run in test_cli

if __name__ == "__main__":
    unittest.main()
