"""Tests for the settings file and for finding profiles."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import wheres_my_tokens
from test_cli import CliTest
from samples import line, profile
from wheres_my_tokens.config import (
    DEFAULT_CONFIG_PATH, ConfigError, discover_profiles, get_pricing, load_config,
)

PRICES = "{input: 1, output: 2, cache_creation: 3, cache_read: 4}"


class SettingsFileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "mine.yaml"

    def load(self, text):
        self.file.write_text(text, encoding="utf-8")
        return load_config(self.file)

    def test_the_price_list_is_part_of_the_package(self):
        # Outside it, an install put the file at the top of site-packages
        self.assertEqual(DEFAULT_CONFIG_PATH.parent, Path(wheres_my_tokens.__file__).parent)

    def test_your_prices_are_added_to_the_shipped_ones(self):
        config = self.load(f"pricing:\n  my-model: {PRICES}\n")
        self.assertEqual(get_pricing(config, "my-model")["output"], 2)
        self.assertEqual(get_pricing(config, "claude-opus-5-6")["output"], 20)

    def test_your_price_wins_with_or_without_the_snapshot_date(self):
        config = self.load(f"pricing:\n  claude-opus-4-5: {PRICES}\n")
        self.assertEqual(get_pricing(config, "claude-opus-4-5-20251101")["output"], 2)

    def test_settings_that_you_leave_out_keep_their_defaults(self):
        for text in ("top_n: 5\n", "top_n: 5\noutput_dir:\npricing:\n"):
            config = self.load(text)
            self.assertEqual((config["top_n"], config["output_dir"]), (5, "./output"))
            self.assertEqual(get_pricing(config, "claude-opus-5-6")["output"], 20)

    def test_an_empty_file_changes_nothing(self):
        self.assertEqual(self.load(""), load_config())

    def test_a_missing_file_is_an_error(self):
        with self.assertRaisesRegex(ConfigError, "mine.yaml"):
            load_config(self.file)

    def test_mistakes_say_what_is_wrong(self):
        for text, message in [
            ("pricing: [", "mine.yaml"),
            ("- a\n- b\n", "mine.yaml"),
            ("pricing: 3\n", "pricing"),
            ("pricing:\n  my-model: 3\n", "my-model"),
            ("pricing:\n  my-model: {input: 1, output: 2, cache_read: 4}\n",
             "my-model.*cache_creation"),
            ("pricing:\n  my-model: {input: 1, output: 2, cache_read: 4, cache_creation_5m: 3}\n",
             "my-model.*cache_creation_1h"),
            ("pricing:\n  my-model: {input: cheap, output: 2, cache_creation: 3, cache_read: 4}\n",
             "my-model.*input"),
            ("pricing:\n  m: {input: 1, output: 2, cache_creation: 3, cache_read: 4, "
             "long_prompt: {input: 1}}\n", "m.*long_prompt.*over_tokens"),
            ("top_n: 0\n", "top_n"),
            ("top_n: many\n", "top_n"),
        ]:
            with self.subTest(text), self.assertRaisesRegex(ConfigError, message):
                self.load(text)


class SettingsOptionTest(CliTest):
    def test_a_missing_settings_file_stops_the_run(self):
        self.transcript(line("r1"))
        for command in ("summary", "clean"):
            _, err = self.run_main("--config", str(self.root / "nope.yaml"), command)
            self.assertEqual(self.exit, 1)
            self.assertIn("nope.yaml", err)
            self.assertNotIn("Traceback", err)

    def test_a_missing_profile_stops_the_run(self):
        _, err = self.run_main("--profile", str(self.root / "nope"), "summary")
        self.assertEqual(self.exit, 1)
        self.assertIn("nope", err)


class ProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def account(self, path, content):
        path.write_text(content if isinstance(content, str) else json.dumps(content))

    def test_profiles_in_the_home_folder_are_found(self):
        profile(self.root)
        profile(self.root, ".claude-work")
        profile(self.root, ".claude.bak")
        (self.root / ".claude-empty").mkdir()
        self.assertEqual([p.name for p in discover_profiles()], [".claude", ".claude-work"])

    def test_the_account_is_read(self):
        one, two = profile(self.root), profile(self.root, ".claude-work")
        self.account(self.root / ".claude.json", {"oauthAccount": {"emailAddress": "a@example.com"}})
        self.account(two.path / ".claude.json", {"oauthAccount": {"emailAddress": "b@example.com"}})
        self.assertEqual([p.email for p in discover_profiles()], ["a@example.com", "b@example.com"])

    def test_an_odd_account_file_is_no_account(self):
        # An API key login leaves oauthAccount null, which used to crash
        one = profile(self.root)
        for content in ({"oauthAccount": None}, {}, [], "{broken"):
            self.account(one.path / ".claude.json", content)
            self.assertIsNone(discover_profiles()[0].email, content)

    def test_two_folders_with_the_same_name_are_two_profiles(self):
        a, b = profile(self.root / "a"), profile(self.root / "b")
        names = [p.name for p in discover_profiles([str(a.path), str(b.path)])]
        self.assertEqual(names, ["~/a/.claude", "~/b/.claude"])

    def test_the_same_folder_twice_is_one_profile(self):
        a = profile(self.root)
        self.assertEqual(len(discover_profiles([str(a.path), str(a.path) + "/"])), 1)

    def test_a_folder_that_is_not_there(self):
        with self.assertRaisesRegex(ConfigError, "nope"):
            discover_profiles([str(self.root / "nope")])


del CliTest  # Its own tests run in test_cli

if __name__ == "__main__":
    unittest.main()
