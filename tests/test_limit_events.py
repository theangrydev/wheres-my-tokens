"""Tests for telling limit events apart, and for the numbers fitted to them."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from samples import line, profile, write
from test_cli import CliTest
from wheres_my_tokens.reports.analyze import (
    _correlations, _find_rate_limit_events, _limit_window_key, _reset_delta_hours,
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
        self.assertAlmostEqual(
            _reset_delta_hours("resets 3pm (Mars/Olympus)", at("2026-12-20T14:00:00")), 1)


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
