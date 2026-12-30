"""Tests for model price lookup and cost estimates.

A model missing from config.yaml used to be priced silently at another model's
rate, so costs could be wrong by 30x with nothing to show for it.

Run with:  python3 -m unittest discover tests
"""

import unittest
from datetime import datetime, timezone

from wheres_my_tokens.config import (
    find_pricing, get_pricing, guessed_pricing, load_config, turn_cost,
)
from wheres_my_tokens.models import Turn

MILLION = 1_000_000


class PriceLookupTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def assert_prices(self, model, input_price, output_price):
        p = get_pricing(self.config, model)
        self.assertEqual((p["input"], p["output"]), (input_price, output_price), model)

    def test_current_models(self):
        self.assert_prices("claude-fable-5-2", 8.0, 40.0)
        self.assert_prices("claude-opus-5-6", 4.0, 20.0)
        self.assert_prices("claude-opus-5-5", 4.0, 20.0)
        self.assert_prices("claude-sonnet-5-6", 2.0, 10.0)
        self.assert_prices("claude-sonnet-5-5", 2.0, 10.0)
        self.assert_prices("claude-haiku-5-5", 0.10, 0.50)

    def test_context_suffix_and_snapshot_date_are_ignored(self):
        self.assert_prices("claude-opus-5-6[1m]", 4.0, 20.0)
        self.assert_prices("claude-haiku-4-5", 1.0, 5.0)
        self.assert_prices("claude-opus-4-6-20260101", 5.0, 25.0)

    def test_every_entry_has_every_price(self):
        for model, p in self.config["pricing"].items():
            for prices in filter(None, (p, p.get("long_prompt"))):
                for kind in ("input", "output", "cache_creation_5m", "cache_creation_1h",
                             "cache_read"):
                    self.assertGreater(prices[kind], 0, (model, kind))
                # The same for every model on the price page
                self.assertAlmostEqual(prices["cache_creation_5m"], 1.25 * prices["input"])
                self.assertAlmostEqual(prices["cache_creation_1h"], 2 * prices["input"])


class CacheWriteTest(unittest.TestCase):
    """A write kept for an hour costs more than one kept for five minutes."""

    def cost(self, pricing, **tokens):
        turn = Turn("r", "s", "p", "d", "/d", "m", datetime.now(timezone.utc), **tokens)
        return turn_cost({"pricing": {"m": {"input": 0, "output": 0, "cache_read": 0} | pricing}},
                         turn) * MILLION

    def test_each_kind_has_its_own_price(self):
        both = {"cache_creation_5m": 5, "cache_creation_1h": 8}
        self.assertAlmostEqual(
            self.cost(both, cache_creation_input_tokens=100, ephemeral_5m_tokens=60,
                      ephemeral_1h_tokens=40), 60 * 5 + 40 * 8)

    def test_writes_of_an_unknown_kind_are_priced_as_five_minutes(self):
        both = {"cache_creation_5m": 5, "cache_creation_1h": 8}
        self.assertAlmostEqual(self.cost(both, cache_creation_input_tokens=100), 100 * 5)
        self.assertAlmostEqual(
            self.cost(both, cache_creation_input_tokens=100, ephemeral_1h_tokens=40),
            60 * 5 + 40 * 8)

    def test_one_price_can_stand_for_both(self):
        self.assertAlmostEqual(
            self.cost({"cache_creation": 7}, cache_creation_input_tokens=100,
                      ephemeral_5m_tokens=20, ephemeral_1h_tokens=30), 100 * 7)


class GuessedPriceTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_unlisted_model_borrows_from_its_family_and_is_reported(self):
        self.assertEqual(guessed_pricing(self.config, ["claude-opus-5-99"]),
                         {"claude-opus-5-99": "claude-opus-5-6"})

    def test_unknown_family_uses_the_default_and_is_reported(self):
        self.assertEqual(find_pricing(self.config, "some-new-model")[1], "_default")
        self.assertEqual(guessed_pricing(self.config, ["some-new-model"]),
                         {"some-new-model": "_default"})

    def test_listed_and_synthetic_models_are_not_reported(self):
        models = ["claude-opus-5-6", "claude-opus-5-6[1m]", "claude-haiku-4-5", "<synthetic>", ""]
        self.assertEqual(guessed_pricing(self.config, models), {})


class LongPromptTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def cost(self, *tokens):
        return turn_cost(self.config, Turn("r", "s", "p", "d", "/d", "claude-haiku-5-5",
                                           datetime.now(timezone.utc), *tokens))

    def test_prompt_at_the_threshold_pays_the_lower_prices(self):
        self.assertAlmostEqual(self.cost(100_000, 1_000, 0, 0),
                               (100_000 * 0.10 + 1_000 * 0.50) / MILLION)

    def test_cache_tokens_count_towards_the_threshold(self):
        self.assertAlmostEqual(
            self.cost(1, 1_000, 50_000, 50_000),
            (1 * 0.50 + 1_000 * 2.50 + 50_000 * 0.625 + 50_000 * 0.05) / MILLION)

    def test_output_does_not_count_towards_the_threshold(self):
        self.assertAlmostEqual(self.cost(1_000, 120_000, 0, 0),
                               (1_000 * 0.10 + 120_000 * 0.50) / MILLION)


if __name__ == "__main__":
    unittest.main()
