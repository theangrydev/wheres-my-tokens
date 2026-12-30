"""Tests for the clean command.

It used to delete the whole output folder, so `--output-dir ~/Documents clean`
deleted ~/Documents.
"""

import contextlib
import io
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from wheres_my_tokens import cli
from wheres_my_tokens.cli import main


class CleanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        env = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")})
        env.start()
        self.addCleanup(env.stop)

    def make(self, *names):
        for name in names:
            path = self.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")

    def clean(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            main(["--output-dir", str(self.out), "clean"])
        return printed.getvalue()

    def test_other_files_are_kept(self):
        self.make("daily_usage.png", "5h/budget_timeline.png",
                  "thesis.docx", "5h/notes.txt", "photos/cat.png")
        printed = self.clean()
        left = sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_file())
        self.assertEqual(left, ["5h/notes.txt", "photos/cat.png", "thesis.docx"])
        self.assertIn("2 charts", printed)

    def test_the_folder_goes_when_only_charts_were_in_it(self):
        self.make("daily_usage.png", "session_bubble.png", "model_timeline.png",
                  "5h/calibration_scatter.png", "5h/budget_timeline.png",
                  "5h/logistic_regression.png", "1w/logistic_regression.png")
        self.clean()
        self.assertFalse(self.out.exists())

    def test_every_chart_in_the_code_is_known_to_clean(self):
        package = Path(cli.__file__).parent
        written = set()
        for source in package.rglob("*.py"):
            if source.name != "cli.py":
                written |= set(re.findall(r'"(\w+\.png)"', source.read_text(encoding="utf-8")))
        self.assertEqual(written, {Path(chart).name for chart in cli.CHARTS})

    def test_the_cache_is_deleted(self):
        cache = self.root / "cache" / "wheres-my-tokens" / "turns.pkl"
        cache.parent.mkdir(parents=True)
        cache.write_text("x")
        self.clean()
        self.assertFalse(cache.exists())

    def test_nothing_to_clean(self):
        self.assertIn("Nothing to clean", self.clean())

    def test_folders_without_a_chart_go_too(self):
        # analyze leaves them when there are too few limits to draw anything
        for name in ("5h", "1w"):
            (self.out / name).mkdir(parents=True)
        self.clean()
        self.assertFalse(self.out.exists())

    def test_a_tilde_is_the_home_folder(self):
        self.make("daily_usage.png")
        settings = self.root / "mine.yaml"
        settings.write_text("output_dir: ~/output\n")
        with mock.patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root)}), \
                contextlib.redirect_stdout(io.StringIO()):
            main(["--config", str(settings), "clean"])
        self.assertFalse(self.out.exists())

    def test_a_folder_with_no_charts_is_left_alone(self):
        self.make("thesis.docx")
        self.assertIn("Nothing to clean", self.clean())
        self.assertTrue((self.out / "thesis.docx").exists())


if __name__ == "__main__":
    unittest.main()
