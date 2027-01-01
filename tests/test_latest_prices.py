import json
from pathlib import Path
import unittest

from scripts.sync_prices import apply_aliases, collect_provider_models


class LatestPriceTests(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).resolve().parents[1] / "config.json"
        self.config = json.loads(config.read_text(encoding="utf-8"))

    def test_standard_and_highspeed_cards_are_distinct(self):
        cards = self.config["custom_models"]
        fields = ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost")
        for name, expected in (
            ("minimax-m4", (8e-7, 3.1e-6, 5e-8)),
            ("minimax-m4-highspeed", (1.6e-6, 6.2e-6, 1e-7)),
        ):
            with self.subTest(name=name):
                self.assertEqual(tuple(cards[name][field] for field in fields), expected)

    def test_stale_provider_aliases_follow_the_configured_cards(self):
        upstream = {
            "moonshot/kimi-latest": {"alias_of": "moonshot/kimi-k3"},
            "moonshot/kimi-k3": {"input_cost_per_token": 3e-6},
            "minimax/minimax-latest": {"alias_of": "minimax/MiniMax-M3"},
            "minimax/MiniMax-M3": {"input_cost_per_token": 3e-7},
        }
        picked = collect_provider_models(upstream, {}, self.config)
        data = {**self.config["custom_models"], **picked}
        for key, target in (("kimi-latest", "kimi-k3.1-pro"), ("minimax-latest", "minimax-m4")):
            with self.subTest(key=key):
                apply_aliases(data, {key: self.config["aliases"][key]}, frozenset(picked))
                self.assertEqual(data[key], data[target])
                self.assertIsNot(data[key], data[target])

    def test_new_target_or_real_upstream_prices_win(self):
        key = "kimi-latest"
        rule = {key: self.config["aliases"][key]}
        for entry in ({"alias_of": "kimi-new"}, {"input_cost_per_token": 0},
                      {"alias_of": "kimi-k3", "output_cost_per_token": 1}):
            with self.subTest(entry=entry):
                data = {key: entry, "kimi-k3.1-pro": {"input_cost_per_token": 2e-6}}
                apply_aliases(data, rule, frozenset([key]))
                self.assertEqual(data[key], entry)

    def test_missing_target_keeps_existing_pointer(self):
        key = "minimax-latest"
        data = {key: {"alias_of": "minimax-m3"}}
        apply_aliases(data, {key: self.config["aliases"][key]}, frozenset([key]))
        self.assertEqual(data[key], {"alias_of": "minimax-m3"})
