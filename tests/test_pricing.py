"""Tests for model price lookup and cost estimates.

A model missing from config.yaml used to be priced silently at another model's
rate, so costs could be wrong by 30x with nothing to show for it.

Run with:  python3 -m unittest discover tests
"""

import unittest

from wheres_my_tokens.config import (
    estimate_cost, find_pricing, get_pricing, guessed_pricing, load_config,
)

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
                for kind in ("input", "output", "cache_creation", "cache_read"):
                    self.assertGreater(prices[kind], 0, (model, kind))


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
        return estimate_cost(self.config, "claude-haiku-5-5", *tokens)

    def test_prompt_at_the_threshold_pays_the_lower_prices(self):
        self.assertAlmostEqual(self.cost(100_000, 1_000, 0, 0),
                               (100_000 * 0.10 + 1_000 * 0.50) / MILLION)

    def test_cache_tokens_count_towards_the_threshold(self):
        self.assertAlmostEqual(
            self.cost(1, 1_000, 50_000, 50_000),
            (1 * 0.50 + 1_000 * 2.50 + 50_000 * 1.00 + 50_000 * 0.05) / MILLION)

    def test_output_does_not_count_towards_the_threshold(self):
        self.assertAlmostEqual(self.cost(1_000, 120_000, 0, 0),
                               (1_000 * 0.10 + 120_000 * 0.50) / MILLION)


if __name__ == "__main__":
    unittest.main()
