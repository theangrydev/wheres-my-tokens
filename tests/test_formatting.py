"""Tests for the text charts and tables."""

import unittest

from wheres_my_tokens.formatting import bar_chart, format_cost, sparkline, table


class BarChartTest(unittest.TestCase):
    def bars(self, *values, **options):
        lines = bar_chart(["x"] * len(values), list(values), **options).splitlines()
        return [line.split()[1] if len(line.split()) > 2 else "" for line in lines]

    def test_the_longest_bar_fills_the_width(self):
        # It used to be 5 characters long, as eighths were counted as whole ones
        self.assertEqual(self.bars(100, 50, 25), ["█" * 40, "█" * 20, "█" * 10])

    def test_parts_of_a_character(self):
        self.assertEqual(self.bars(16, 9, 1, width=2), ["██", "█▏", "▏"])

    def test_nothing_has_no_bar(self):
        self.assertEqual(self.bars(10, 0), ["█" * 40, ""])
        self.assertEqual(self.bars(0, 0), ["", ""])

    def test_values_are_shown_in_their_own_unit(self):
        self.assertIn("$1,234.50", bar_chart(["a"], [1234.5], format_value=format_cost))
        self.assertIn("1.2K", bar_chart(["a"], [1234.5]))


class SparklineTest(unittest.TestCase):
    def test_lowest_and_highest(self):
        self.assertEqual(sparkline([0, 7, 14]), "▁▄█")

    def test_all_the_same_and_none(self):
        self.assertEqual((sparkline([3, 3]), sparkline([])), ("▅▅", ""))


class TableTest(unittest.TestCase):
    def test_columns_are_as_wide_as_their_longest_cell(self):
        self.assertEqual(table(["Name", "N"], [["a", "10"], ["long name", "5"]], "lr").splitlines(),
                         ["Name        N", "─────────  ──", "a          10", "long name   5"])


if __name__ == "__main__":
    unittest.main()
