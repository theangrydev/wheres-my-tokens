"""Tests that the README and the version say what is true."""

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

import wheres_my_tokens
from wheres_my_tokens.cli import main
from wheres_my_tokens.config import load_config

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")

sys.path.insert(0, str(ROOT / "examples"))
from make_sample import make_sample  # noqa: E402


def blocks(language):
    return re.findall(rf"```{language}\n(.*?)```", README, re.DOTALL)


def lines(text):
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


class ReadmeTest(unittest.TestCase):
    def test_the_worked_example_is_what_the_tool_prints(self):
        with tempfile.TemporaryDirectory() as folder, \
                contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            main(["--no-cache", "--profile", str(make_sample(folder)), "limits"])
        self.assertEqual(len(blocks("text")), 3)
        for block in blocks("text"):
            self.assertIn(lines(block), lines(out.getvalue()))

    def test_every_command_is_accepted(self):
        commands = re.findall(r"^wheres-my-tokens (.*?)(?:\s+#.*)?$",
                              "\n".join(blocks("bash")), re.MULTILINE)
        self.assertGreater(len(commands), 10)
        for command in commands:
            # Options are read before the profile is looked for, and a wrong one exits with 2
            with self.subTest(command), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as stopped:
                main(["--profile", "/no/such/profile", "--config", "/no/such/file",
                      *command.split()])
            self.assertEqual(stopped.exception.code, 1, err.getvalue())

    def test_the_settings_example_works(self):
        block, = blocks("yaml")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mine.yaml"
            path.write_text(block, encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config["top_n"], 10)
        self.assertIn("my-model", config["pricing"])


class VersionTest(unittest.TestCase):
    def test_one_version_everywhere(self):
        version = wheres_my_tokens.__version__
        self.assertIn(f'\nversion = "{version}"\n',
                      (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(re.search(r"^## (\S+)", changes, re.MULTILINE).group(1), version)


if __name__ == "__main__":
    unittest.main()
