import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import sync_prices as sp  # noqa: E402


BASE_CONFIG = {
    "upstream_url": "https://example.invalid/prices.json",
    "output_file": "model_prices_and_context_window.json",
    "hash_file": "model_prices_and_context_window.sha256",
    "sync_mode": "additive",
    "update_existing": True,
    "prefix_filters": ["claude-", "gpt-", "gemini-", "deepseek-"],
    "provider_sources": [
        {"provider": "gemini/", "prefixes": ["gemini-"]},
        {"provider": "vertex_ai/", "prefixes": ["gemini-"]},
        {"provider": "xai/", "prefixes": ["grok-"]},
        {"provider": "moonshot/", "prefixes": ["kimi-"]},
        {"provider": "minimax/", "prefixes": ["minimax-"], "lowercase": True},
        {"provider": "deepseek/", "prefixes": ["deepseek-"]},
    ],
    "exclude_patterns": ["sample_spec"],
    "cache_1hr_auto_fill": {"model_prefix": "claude-", "ratio": 1.6},
    "aliases": {},
    "custom_models": {},
}


class TestAliasOfResolution(unittest.TestCase):
    def _filter_and_resolve(self, upstream: dict, config: dict | None = None):
        cfg = config or BASE_CONFIG
        filtered = sp.filter_upstream(upstream, cfg)
        filtered.update(sp.collect_provider_models(upstream, filtered, cfg))
        return sp.resolve_upstream_aliases(filtered, upstream, cfg)

    def test_bare_and_provider_alias_of_expanded(self):
        upstream = {
            "claude-opus-5-6": {
                "input_cost_per_token": 4e-6,
                "output_cost_per_token": 2e-5,
                "mode": "chat",
            },
            "claude-opus-latest": {
                "alias_of": "claude-opus-5-6",
            },
            "gemini/gemini-helium": {
                "input_cost_per_token": 1.5e-6,
                "output_cost_per_token": 7.5e-6,
                "litellm_provider": "gemini",
                "mode": "chat",
            },
            "gemini/gemini-4-helium": {
                "alias_of": "gemini/gemini-helium",
            },
        }
        resolved, deps = self._filter_and_resolve(upstream)

        self.assertEqual(resolved["claude-opus-latest"], resolved["claude-opus-5-6"])
        self.assertNotIn("alias_of", resolved["claude-opus-latest"])
        self.assertIsNot(resolved["claude-opus-latest"], resolved["claude-opus-5-6"])

        self.assertEqual(resolved["gemini-4-helium"], resolved["gemini-helium"])
        self.assertNotIn("alias_of", resolved["gemini-4-helium"])
        self.assertIsNot(resolved["gemini-4-helium"], resolved["gemini-helium"])

        self.assertEqual(deps["claude-opus-latest"], ("claude-opus-5-6", {}))
        self.assertEqual(deps["gemini-4-helium"], ("gemini-helium", {}))

    def test_lowercase_provider_and_bare_winner_precedence(self):
        upstream = {
            "minimax/MiniMax-M3": {
                "input_cost_per_token": 3e-7,
                "output_cost_per_token": 1.2e-6,
            },
            "minimax/minimax-latest": {
                "alias_of": "minimax/MiniMax-M3",
            },
            "deepseek-flash": {
                "input_cost_per_token": 3e-7,
                "source": "bare",
            },
            "deepseek/deepseek-flash": {
                "input_cost_per_token": 3e-7,
                "source": "provider",
            },
            "deepseek/deepseek-flash-latest": {
                "alias_of": "deepseek/deepseek-flash",
            },
        }
        resolved, deps = self._filter_and_resolve(upstream)

        self.assertEqual(resolved["minimax-latest"], resolved["minimax-m3"])
        self.assertEqual(deps["minimax-latest"], ("minimax-m3", {}))

        # Bare deepseek-flash wins over deepseek/deepseek-flash, and
        # deepseek-flash-latest must resolve to that canonical output entry.
        self.assertEqual(resolved["deepseek-flash"]["source"], "bare")
        self.assertEqual(resolved["deepseek-flash-latest"], resolved["deepseek-flash"])
        self.assertEqual(deps["deepseek-flash-latest"], ("deepseek-flash", {}))

    def test_multi_hop_chain_and_extra_field_overrides(self):
        upstream = {
            "gpt-6": {"input_cost_per_token": 2e-6, "rpm": 100, "tpm": 1000},
            "gpt-6-current": {"alias_of": "gpt-6", "rpm": 200, "tier": "mid"},
            "gpt-latest": {"alias_of": "gpt-6-current", "rpm": 300},
        }
        resolved, deps = self._filter_and_resolve(upstream)

        self.assertEqual(
            resolved["gpt-6-current"],
            {"input_cost_per_token": 2e-6, "rpm": 200, "tpm": 1000, "tier": "mid"},
        )
        self.assertEqual(
            resolved["gpt-latest"],
            {"input_cost_per_token": 2e-6, "rpm": 300, "tpm": 1000, "tier": "mid"},
        )
        self.assertNotIn("alias_of", resolved["gpt-6-current"])
        self.assertNotIn("alias_of", resolved["gpt-latest"])
        self.assertEqual(deps["gpt-6-current"], ("gpt-6", {"rpm": 200, "tier": "mid"}))
        self.assertEqual(deps["gpt-latest"], ("gpt-6-current", {"rpm": 300}))

    def test_unexported_upstream_target_and_intermediate_hop_back_to_output(self):
        upstream = {
            # Target does not match "gemini-" prefix, so not exported directly,
            # but valid in upstream.
            "gemini/nano-banana-3": {
                "input_cost_per_image": 0.04,
                "mode": "image_generation",
            },
            "gemini/gemini-banana-latest": {
                "alias_of": "gemini/nano-banana-3",
            },
            # Case-sensitive intermediate hop in upstream landing back on a
            # lowercased output model.
            "minimax/MiniMax-M3": {
                "input_cost_per_token": 3e-7,
            },
            "minimax/Internal-M3": {
                "alias_of": "minimax/MiniMax-M3",
                "rpm": 500,
            },
            "minimax/MiniMax-Latest": {
                "alias_of": "minimax/Internal-M3",
            },
        }
        resolved, deps = self._filter_and_resolve(upstream)

        self.assertNotIn("nano-banana-3", resolved)
        self.assertEqual(
            resolved["gemini-banana-latest"],
            {"input_cost_per_image": 0.04, "mode": "image_generation"},
        )
        self.assertNotIn("gemini-banana-latest", deps)

        self.assertEqual(
            resolved["minimax-latest"],
            {"input_cost_per_token": 3e-7, "rpm": 500},
        )
        self.assertEqual(deps["minimax-latest"], ("minimax-m3", {"rpm": 500}))

    def test_bare_key_aliasing_same_named_provider_key_does_not_false_cycle(self):
        upstream = {
            "gemini-helium": {
                "alias_of": "gemini/gemini-helium",
            },
            "gemini/gemini-helium": {
                "input_cost_per_token": 1.5e-6,
                "output_cost_per_token": 7.5e-6,
            },
            "gemini/gemini-4-helium": {
                "alias_of": "gemini/gemini-helium",
            },
        }
        resolved, deps = self._filter_and_resolve(upstream)

        expected = {"input_cost_per_token": 1.5e-6, "output_cost_per_token": 7.5e-6}
        self.assertEqual(resolved["gemini-helium"], expected)
        self.assertEqual(resolved["gemini-4-helium"], expected)
        self.assertNotIn("gemini-helium", deps)
        self.assertEqual(deps["gemini-4-helium"], ("gemini-helium", {}))

    def test_cycles_dangling_and_malformed_aliases_dropped_safely(self):
        upstream = {
            "gpt-self": {"alias_of": "gpt-self"},
            "gpt-cycle-a": {"alias_of": "gpt-cycle-b"},
            "gpt-cycle-b": {"alias_of": "gpt-cycle-a"},
            "gpt-dangling": {"alias_of": "gpt-nonexistent"},
            "gemini/gemini-dangling": {"alias_of": "gemini/nonexistent"},
            "gpt-null-only": {"alias_of": None},
            "gpt-empty-str": {"alias_of": "   "},
            "gpt-bad-type": {"alias_of": 123},
            "gpt-null-with-real-fields": {
                "alias_of": None,
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
            },
        }
        resolved, deps = self._filter_and_resolve(upstream)

        self.assertEqual(list(resolved.keys()), ["gpt-null-with-real-fields"])
        self.assertEqual(
            resolved["gpt-null-with-real-fields"],
            {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
        )
        self.assertEqual(deps, {})

    def test_end_to_end_pipeline_custom_cache_aliases_and_idempotency(self):
        upstream = {
            "claude-opus-5-6": {
                "input_cost_per_token": 4e-6,
                "output_cost_per_token": 2e-5,
                "cache_creation_input_token_cost": 5e-6,
            },
            "claude-opus-latest": {
                "alias_of": "claude-opus-5-6",
            },
            "gemini/gemini-helium": {
                "input_cost_per_token": 1.5e-6,
                "output_cost_per_token": 7.5e-6,
            },
            "gemini/gemini-4-helium": {
                "alias_of": "gemini/gemini-helium",
            },
            "gemini/gemini-4-helium-latest": {
                "alias_of": "gemini/gemini-4-helium",
            },
            "gemini/gemini-broken-upstream": {
                "alias_of": "gemini/missing-model",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = json.loads(json.dumps(BASE_CONFIG))
            cfg["custom_models"] = {
                # Backfills missing field on target; stale input_cost must lose to upstream.
                "gemini-helium": {
                    "input_cost_per_token": 9.9e-6,
                    "cache_creation_input_token_cost": 1.5e-6,
                    "base_only_tag": True,
                },
                # Custom entry directly on upstream alias overrides target's custom field,
                # but still cannot override upstream's input_cost_per_token.
                "gemini-4-helium": {
                    "input_cost_per_token": 8.8e-6,
                    "cache_creation_input_token_cost": 2.0e-6,
                },
            }
            cfg["aliases"] = {
                # Config alias pointing to an upstream alias_of entry.
                "gemini-helium-custom-alias": {
                    "source": "gemini-4-helium",
                },
                # Collides with valid upstream alias_of -> upstream must win.
                "claude-opus-latest": {
                    "source": "gemini-helium",
                },
                # Collides with broken upstream alias_of -> config alias fallback works.
                "gemini-broken-upstream": {
                    "source": "gemini-helium",
                },
            }

            cfg_path = os.path.join(tmpdir, "config.json")
            out_path = os.path.join(tmpdir, cfg["output_file"])
            hash_path = os.path.join(tmpdir, cfg["hash_file"])

            # Pre-seed existing output with legacy unexpanded alias_of entries,
            # including one deleted upstream under additive sync_mode.
            preexisting = {
                "gemini-4-helium": {"alias_of": "gemini-helium"},
                "claude-legacy-deleted-alias": {"alias_of": "claude-opus-5-6"},
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(preexisting, f)

            def run_once() -> str:
                buf = io.StringIO()
                with (
                    mock.patch.object(sp, "fetch_upstream", return_value=upstream),
                    mock.patch.object(
                        sys,
                        "argv",
                        ["sync_prices.py", "--config", "config.json", "--repo-root", tmpdir],
                    ),
                    redirect_stdout(buf),
                ):
                    sp.main()
                return buf.getvalue()

            stdout1 = run_once()
            self.assertIn("CHANGED=true", stdout1)

            with open(out_path, "r", encoding="utf-8") as f:
                result = json.load(f)

            # No entry anywhere may contain alias_of.
            for model_name, model_val in result.items():
                self.assertNotIn("alias_of", model_val, f"{model_name} still has alias_of")

            # claude-opus-latest got 1hr cache auto-fill and upstream won over config alias.
            self.assertEqual(
                result["claude-opus-5-6"]["cache_creation_input_token_cost_above_1hr"],
                8e-6,
            )
            self.assertEqual(result["claude-opus-latest"], result["claude-opus-5-6"])

            # gemini-helium got upstream input_cost + custom cache_creation + base_only_tag.
            self.assertEqual(result["gemini-helium"]["input_cost_per_token"], 1.5e-6)
            self.assertEqual(
                result["gemini-helium"]["cache_creation_input_token_cost"], 1.5e-6
            )
            self.assertTrue(result["gemini-helium"]["base_only_tag"])

            # gemini-4-helium inherited base_only_tag, kept upstream input_cost,
            # and applied its own custom cache_creation override (2.0e-6).
            self.assertEqual(result["gemini-4-helium"]["input_cost_per_token"], 1.5e-6)
            self.assertEqual(
                result["gemini-4-helium"]["cache_creation_input_token_cost"], 2.0e-6
            )
            self.assertTrue(result["gemini-4-helium"]["base_only_tag"])

            # Chained alias gemini-4-helium-latest and config alias inherited gemini-4-helium.
            self.assertEqual(result["gemini-4-helium-latest"], result["gemini-4-helium"])
            self.assertEqual(result["gemini-helium-custom-alias"], result["gemini-4-helium"])

            # Broken upstream alias fell back to config alias.
            self.assertEqual(result["gemini-broken-upstream"], result["gemini-helium"])

            # Stale additive-only alias from existing file was also expanded.
            self.assertEqual(
                result["claude-legacy-deleted-alias"], result["claude-opus-5-6"]
            )

            # Second run with identical upstream must be idempotent (CHANGED=false).
            with open(hash_path, "r", encoding="utf-8") as f:
                hash1 = f.read().strip()
            stdout2 = run_once()
            self.assertIn("CHANGED=false", stdout2)
            self.assertIn(f"HASH={hash1}", stdout2)

    def test_legacy_update_existing_false_cleans_existing_alias_of(self):
        upstream = {
            "gemini/gemini-helium": {
                "input_cost_per_token": 1.5e-6,
                "output_cost_per_token": 7.5e-6,
            },
            "gemini/gemini-4-helium": {
                "alias_of": "gemini/gemini-helium",
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = json.loads(json.dumps(BASE_CONFIG))
            cfg["update_existing"] = False
            cfg_path = os.path.join(tmpdir, "config.json")
            out_path = os.path.join(tmpdir, cfg["output_file"])

            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"gemini-4-helium": {"alias_of": "gemini-helium"}}, f)

            buf = io.StringIO()
            with (
                mock.patch.object(sp, "fetch_upstream", return_value=upstream),
                mock.patch.object(
                    sys,
                    "argv",
                    ["sync_prices.py", "--config", "config.json", "--repo-root", tmpdir],
                ),
                redirect_stdout(buf),
            ):
                sp.main()

            with open(out_path, "r", encoding="utf-8") as f:
                result = json.load(f)

            self.assertNotIn("alias_of", result["gemini-4-helium"])
            self.assertEqual(result["gemini-4-helium"], result["gemini-helium"])

    def test_cross_provider_alias_and_full_sync_mode(self):
        upstream = {
            "gemini/gemini-4-neon": {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 1.5e-5,
            },
            # Only published under vertex_ai/, but aliases gemini/ entry.
            "vertex_ai/gemini-4-neon-vertex-alias": {
                "alias_of": "gemini/gemini-4-neon",
            },
        }
        cfg = json.loads(json.dumps(BASE_CONFIG))
        cfg["sync_mode"] = "full"
        resolved, deps = self._filter_and_resolve(upstream, cfg)
        self.assertEqual(
            resolved["gemini-4-neon-vertex-alias"], resolved["gemini-4-neon"]
        )
        self.assertEqual(
            deps["gemini-4-neon-vertex-alias"], ("gemini-4-neon", {})
        )


if __name__ == "__main__":
    unittest.main()
