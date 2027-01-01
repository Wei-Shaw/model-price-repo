#!/usr/bin/env python3
"""Sync model pricing from upstream litellm, applying prefix filters,
aliases, and custom model definitions.

Usage:
    python3 scripts/sync_prices.py --config config.json --repo-root .
"""

import argparse
import copy
from decimal import Decimal
import hashlib
import json
import logging
import os
import sys
import urllib.error
import urllib.request

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = [
    "upstream_url",
    "output_file",
    "hash_file",
    "sync_mode",
    "prefix_filters",
]


def load_config(path: str) -> dict:
    """Read and validate config.json."""
    if not os.path.isfile(path):
        log.error("Config file not found: %s", path)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        log.error("Config missing required keys: %s", ", ".join(missing))
        sys.exit(1)
    if cfg["sync_mode"] not in ("additive", "full"):
        log.error("Invalid sync_mode '%s'; must be 'additive' or 'full'", cfg["sync_mode"])
        sys.exit(1)
    return cfg


# ---------------------------------------------------------------------------
# Existing data
# ---------------------------------------------------------------------------


def load_existing(path: str) -> dict:
    """Load the current output file, or return {} on first run."""
    if not os.path.isfile(path):
        log.info("No existing output file; starting fresh.")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_existing_hash(path: str) -> str:
    """Read the stored SHA-256 hex digest, or return empty string."""
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


# ---------------------------------------------------------------------------
# Upstream fetch
# ---------------------------------------------------------------------------


def fetch_upstream(url: str) -> dict:
    """Download the full upstream pricing JSON."""
    log.info("Fetching upstream: %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "model-price-repo/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except (urllib.error.URLError, OSError) as exc:
        log.error("Failed to fetch upstream: %s", exc)
        sys.exit(1)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        log.error("Upstream JSON is invalid: %s", exc)
        sys.exit(1)

    if not isinstance(data, dict):
        log.error("Upstream JSON is not an object (got %s)", type(data).__name__)
        sys.exit(1)

    log.info("Upstream contains %d model entries.", len(data))
    return data


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def filter_upstream(data: dict, config: dict) -> dict:
    """Apply prefix_filters and exclude_patterns to upstream data."""
    prefixes = tuple(config.get("prefix_filters", []))
    excludes = config.get("exclude_patterns", [])

    filtered = {}
    for key, value in data.items():
        # Exclude first
        if any(pat in key for pat in excludes):
            continue
        # Then check prefix match
        if prefixes and not key.startswith(prefixes):
            continue
        if not isinstance(value, dict):
            continue
        filtered[key] = copy.deepcopy(value)

    log.info("Filtered to %d models (from %d upstream).", len(filtered), len(data))
    return filtered


def collect_provider_models(data: dict, filtered: dict, config: dict) -> dict:
    """Pick up models that upstream only publishes under a provider prefix.

    Each entry of ``provider_sources`` is ``{"provider": "gemini/",
    "prefixes": ["gemini-"]}``: upstream keys ``<provider><name>`` whose
    ``<name>`` starts with one of ``prefixes`` are exposed as ``<name>``.

    Precedence: bare upstream keys (already in ``filtered``) always win, then
    provider sources in the order they are listed. ``exclude_patterns`` apply
    to the stripped name. ``alias_of`` targets pointing at the same provider
    are rewritten to the stripped name when that target is present in the
    filtered output (otherwise kept raw for upstream fallback resolution).
    ``"lowercase": true`` lower-cases the stripped name (e.g.
    ``minimax/MiniMax-M3`` -> ``minimax-m3``).
    """
    sources = config.get("provider_sources", [])
    if not sources:
        return {}
    excludes = config.get("exclude_patterns", [])

    picked: dict = {}
    origin: dict = {}
    strip_fn_by_name: dict = {}
    provider_by_name: dict = {}
    for src in sources:
        provider = src.get("provider", "")
        name_prefixes = tuple(src.get("prefixes", []))
        lowercase = bool(src.get("lowercase", False))
        if not provider.endswith("/") or not name_prefixes:
            log.warning("provider_sources entry %r is invalid; skipping.", src)
            continue

        def strip(full_key: str, _p: str = provider, _lc: bool = lowercase) -> str:
            stripped = full_key[len(_p):]
            return stripped.lower() if _lc else stripped

        for key, value in data.items():
            if not key.startswith(provider):
                continue
            name = strip(key)
            # Only plain model names (no nested provider paths, no @version tags)
            if not name or "/" in name or "@" in name:
                continue
            if not name.startswith(name_prefixes):
                continue
            if any(pat in name for pat in excludes):
                continue
            if name in filtered or name in picked:
                continue
            if not isinstance(value, dict):
                continue
            picked[name] = copy.deepcopy(value)
            origin[name] = key
            strip_fn_by_name[name] = strip
            provider_by_name[name] = provider

    for name, value in picked.items():
        target = value.get("alias_of")
        provider = provider_by_name[name]
        if isinstance(target, str) and target.startswith(provider):
            stripped_target = strip_fn_by_name[name](target)
            if stripped_target in filtered or stripped_target in picked:
                value["alias_of"] = stripped_target

    for name in sorted(picked):
        log.info("Provider model '%s' <- '%s'.", name, origin[name])
    log.info("Collected %d provider-prefixed models.", len(picked))
    return picked


MAX_ALIAS_DEPTH = 32


def _map_target_to_output(
    raw_target: str,
    output_models: dict,
    provider_sources: list[dict],
) -> str | None:
    """Map an upstream ``alias_of`` target to a key in ``output_models`` if present."""
    if raw_target in output_models:
        return raw_target
    for src in provider_sources:
        provider = src.get("provider", "")
        if not provider.endswith("/") or not raw_target.startswith(provider):
            continue
        stripped = raw_target[len(provider):]
        if src.get("lowercase", False):
            stripped = stripped.lower()
        if stripped in output_models:
            return stripped
    return None


def _inspect_alias_entry(entry: object) -> tuple[str, str | None, dict]:
    """Classify a model dict as ``('normal', None, clean_dict)``,
    ``('alias', target, extra_fields)``, or ``('invalid', None, {})``.
    """
    if not isinstance(entry, dict) or not entry:
        return "invalid", None, {}
    if "alias_of" not in entry:
        return "normal", None, entry

    raw_target = entry["alias_of"]
    extra = {k: v for k, v in entry.items() if k != "alias_of"}
    if isinstance(raw_target, str) and raw_target.strip():
        return "alias", raw_target, extra
    if raw_target is None and extra:
        return "normal", None, extra
    return "invalid", None, {}


def resolve_upstream_aliases(
    selected: dict,
    upstream: dict,
    config: dict,
) -> tuple[dict, dict[str, tuple[str, dict]]]:
    """Expand ``alias_of`` entries into full pricing objects.

    Resolves targets against ``selected`` first (rewriting provider prefixes via
    ``provider_sources`` when needed) so canonical output precedence is
    respected, falling back to raw ``upstream`` for unexported targets.
    Supports multi-hop chains and detects cycles. Unresolvable alias entries
    are logged and dropped so ``alias_of`` never leaks into the output.

    Returns ``(resolved_selected, output_alias_deps)`` where
    ``output_alias_deps`` maps ``alias_key -> (target_output_key, extra_fields)``
    for aliases whose target lives in ``resolved_selected``.
    """
    provider_sources = config.get("provider_sources", [])

    def resolve_node(
        scope: str,
        key: str,
        trail: tuple[tuple[str, str], ...],
    ) -> tuple[dict, tuple[str, dict] | None, str] | None:
        if len(trail) > MAX_ALIAS_DEPTH:
            return None
        source_map = selected if scope == "output" else upstream
        if key not in source_map:
            return None

        status, raw_target, fields = _inspect_alias_entry(source_map[key])
        if status == "invalid":
            return None
        if status == "normal":
            return copy.deepcopy(fields), None, key

        assert raw_target is not None
        next_trail = trail + ((scope, key),)
        child_res = None
        next_scope = ""
        next_key = ""

        mapped_output = _map_target_to_output(raw_target, selected, provider_sources)
        if mapped_output is not None and ("output", mapped_output) not in next_trail:
            child_res = resolve_node("output", mapped_output, next_trail)
            if child_res is not None:
                next_scope = "output"
                next_key = mapped_output

        if (
            child_res is None
            and raw_target in upstream
            and ("upstream", raw_target) not in next_trail
        ):
            child_res = resolve_node("upstream", raw_target, next_trail)
            if child_res is not None:
                next_scope = "upstream"
                next_key = raw_target

        if child_res is None:
            return None

        child_dict, child_dep, child_label = child_res
        resolved_dict = copy.deepcopy(child_dict)
        resolved_dict.update(copy.deepcopy(fields))

        if next_scope == "output":
            dep: tuple[str, dict] | None = (next_key, copy.deepcopy(fields))
            label = next_key
        else:
            if child_dep is not None:
                dep_target, dep_extra = child_dep
                merged_extra = copy.deepcopy(dep_extra)
                merged_extra.update(copy.deepcopy(fields))
                dep = (dep_target, merged_extra)
                label = dep_target
            else:
                dep = None
                label = child_label

        return resolved_dict, dep, label

    resolved: dict = {}
    output_alias_deps: dict[str, tuple[str, dict]] = {}
    to_drop: list[tuple[str, object]] = []

    for name in list(selected.keys()):
        entry = selected[name]
        if not isinstance(entry, dict) or "alias_of" not in entry:
            resolved[name] = entry
            continue

        status, raw_target, clean_fields = _inspect_alias_entry(entry)
        if status == "normal":
            resolved[name] = copy.deepcopy(clean_fields)
            continue
        if status == "invalid":
            to_drop.append((name, entry.get("alias_of")))
            continue

        res = resolve_node("output", name, ())
        if res is None:
            to_drop.append((name, raw_target))
            continue

        resolved_dict, dep, label = res
        resolved[name] = resolved_dict
        if dep is not None:
            output_alias_deps[name] = dep
        log.info("Resolved upstream alias '%s' -> '%s'.", name, label)

    for name, bad_target in to_drop:
        log.warning(
            "Upstream alias '%s' -> %r has no resolvable target; skipping.",
            name,
            bad_target,
        )
        output_alias_deps.pop(name, None)

    if output_alias_deps:
        output_alias_deps = {
            k: v for k, v in output_alias_deps.items() if v[0] in resolved
        }

    return resolved, output_alias_deps


def _order_alias_dependencies(
    alias_deps: dict[str, tuple[str, dict]],
) -> list[tuple[str, str, dict]]:
    """Return ``(alias_key, target_key, extra_fields)`` in topological order
    so targets are always finalized before aliases that copy from them.
    """
    ordered: list[tuple[str, str, dict]] = []
    visited: set[str] = set()

    def visit(key: str, active: set[str]) -> None:
        if key in visited or key not in alias_deps or key in active:
            return
        target_key, extra = alias_deps[key]
        visit(target_key, active | {key})
        visited.add(key)
        ordered.append((key, target_key, extra))

    for alias_key in sorted(alias_deps):
        visit(alias_key, set())
    return ordered


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def merge_models(
    existing: dict,
    filtered: dict,
    sync_mode: str,
    update_existing: bool,
) -> tuple[dict, dict]:
    """Merge filtered upstream into existing data.

    Returns (merged_dict, stats_dict).
    """
    stats = {"added": 0, "updated": 0, "unchanged": 0, "total_upstream": len(filtered)}

    if sync_mode == "full":
        # Full mode: replace entirely with filtered upstream
        stats["added"] = len(filtered)
        return dict(filtered), stats

    # Additive mode
    merged = dict(existing)
    for key, value in filtered.items():
        if key not in merged:
            merged[key] = value
            stats["added"] += 1
        elif update_existing:
            # Upstream is the source of truth: the stored entry is rebuilt from
            # upstream every run (custom fields / derived fields are layered on
            # later), so stale fields upstream dropped do not linger.
            if merged[key] != value:
                merged[key] = value
                stats["updated"] += 1
            else:
                stats["unchanged"] += 1
        else:
            # update_existing=False: preserve existing fields, but absorb new fields from upstream
            if isinstance(merged[key], dict) and isinstance(value, dict):
                had_alias_of = "alias_of" in merged[key] and "alias_of" not in value
                if had_alias_of:
                    del merged[key]["alias_of"]
                new_fields = {k: v for k, v in value.items() if k not in merged[key]}
                if new_fields:
                    merged[key].update(new_fields)
                    log.info("Model '%s': absorbed %d new field(s) from upstream: %s", key, len(new_fields), list(new_fields))
                if had_alias_of or new_fields:
                    stats["updated"] += 1
                else:
                    stats["unchanged"] += 1
            else:
                stats["unchanged"] += 1

    return merged, stats


# ---------------------------------------------------------------------------
# Aliases & custom models
# ---------------------------------------------------------------------------


def apply_aliases(data: dict, aliases: dict, upstream_keys: frozenset = frozenset()) -> dict:
    """Deep-copy source model data into alias keys.

    Aliases whose key is in ``upstream_keys`` (upstream now ships a real entry
    for that name) are skipped so the upstream entry wins.
    """
    for alias_key, alias_cfg in aliases.items():
        if alias_key in upstream_keys:
            # Replace only the exact stale pointer. A real price card or a
            # newer upstream target must take precedence on the next sync.
            stale = alias_cfg.get("replace_if_alias_of")
            if not stale or data.get(alias_key) != {"alias_of": stale}:
                log.info("Alias '%s' skipped: upstream provides this model directly.", alias_key)
                continue
        source = alias_cfg.get("source", "")
        if source not in data:
            log.warning(
                "Alias '%s': source model '%s' not found; skipping.",
                alias_key,
                source,
            )
            continue
        data[alias_key] = copy.deepcopy(data[source])
        log.info("Alias '%s' -> '%s' applied.", alias_key, source)
    return data


def apply_custom_models(data: dict, custom: dict, upstream: dict, upstream_wins: bool) -> dict:
    """Inject custom model definitions.

    - Model not provided by upstream: the custom definition is injected as-is
      (merged over any previously stored entry).
    - Model provided by upstream and ``upstream_wins``: custom fields are only
      applied where upstream does not provide that field (upstream > custom).
    - Model provided by upstream and not ``upstream_wins``: custom fields
      override (legacy behaviour).
    """
    for key, value in custom.items():
        existing = data.get(key)
        if not (isinstance(existing, dict) and isinstance(value, dict)):
            data[key] = copy.deepcopy(value)
            log.info("Custom model '%s' injected.", key)
            continue
        upstream_value = upstream.get(key)
        if upstream_wins and isinstance(upstream_value, dict):
            fill = {k: copy.deepcopy(v) for k, v in value.items() if k not in upstream_value}
            existing.update(fill)
            log.info("Custom model '%s' applied %d field(s) not provided upstream.", key, len(fill))
        else:
            existing.update(copy.deepcopy(value))
            log.info("Custom model '%s' merged (deep).", key)
    return data


def fill_cache_1hr_pricing(data: dict, config: dict) -> int:
    """Auto-fill missing cache_creation_input_token_cost_above_1hr for matching models.

    Uses a fixed ratio (default 1.6x) of the 5-minute cache write cost.
    Returns the number of models auto-filled.
    """
    auto_fill_cfg = config.get("cache_1hr_auto_fill")
    if not auto_fill_cfg:
        return 0

    prefix = auto_fill_cfg.get("model_prefix", "claude-")
    ratio = auto_fill_cfg.get("ratio", 1.6)
    count = 0

    for key, value in data.items():
        if not key.startswith(prefix):
            continue
        if not isinstance(value, dict):
            continue
        cost_5m = value.get("cache_creation_input_token_cost")
        if cost_5m is None:
            continue
        if value.get("cache_creation_input_token_cost_above_1hr") is not None:
            continue
        value["cache_creation_input_token_cost_above_1hr"] = float(
            Decimal(str(cost_5m)) * Decimal(str(ratio))
        )
        log.info("Auto-filled cache 1hr cost for '%s': %s * %s = %s", key, cost_5m, ratio, value["cache_creation_input_token_cost_above_1hr"])
        count += 1

    return count


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def compute_hash(json_bytes: bytes) -> str:
    """Return hex SHA-256 of the given bytes."""
    return hashlib.sha256(json_bytes).hexdigest()


def write_output(data: dict, json_path: str, hash_path: str, old_hash: str) -> tuple[bool, str]:
    """Write sorted JSON and SHA-256 hash file.

    Returns (changed: bool, new_hash: str).
    """
    json_bytes = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")
    new_hash = compute_hash(json_bytes)

    if new_hash == old_hash:
        log.info("No changes detected (hash matches).")
        return False, new_hash

    with open(json_path, "wb") as f:
        f.write(json_bytes)
    with open(hash_path, "w", encoding="utf-8") as f:
        f.write(new_hash + "\n")

    log.info("Output written: %s (%d models)", json_path, len(data))
    log.info("Hash written:   %s", hash_path)
    return True, new_hash


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync model pricing from upstream.")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--repo-root", default=".", help="Repository root directory")
    args = parser.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    config_path = os.path.join(repo_root, args.config)

    # 1. Load config
    config = load_config(config_path)

    output_path = os.path.join(repo_root, config["output_file"])
    hash_path = os.path.join(repo_root, config["hash_file"])

    # 2. Load existing data
    existing = load_existing(output_path)
    old_hash = load_existing_hash(hash_path)
    log.info("Existing output has %d models.", len(existing))

    # 3. Fetch upstream
    upstream = fetch_upstream(config["upstream_url"])

    # 4. Filter (bare keys first, then provider-prefixed fallbacks) & resolve upstream alias_of
    filtered = filter_upstream(upstream, config)
    filtered.update(collect_provider_models(upstream, filtered, config))
    filtered, upstream_aliases = resolve_upstream_aliases(filtered, upstream, config)

    # 5. Merge
    update_existing = config.get("update_existing", False)
    # Later steps mutate merged entries in place; keep `filtered` pristine so
    # custom-model precedence is decided against real upstream data.
    merged, stats = merge_models(
        existing,
        copy.deepcopy(filtered),
        config["sync_mode"],
        update_existing,
    )
    log.info(
        "Merge stats: %d added, %d updated, %d unchanged.",
        stats["added"],
        stats["updated"],
        stats["unchanged"],
    )

    aliases = config.get("aliases", {})
    custom = config.get("custom_models", {})

    if update_existing:
        # Upstream entries are rebuilt fresh each run, so aliases (both upstream
        # alias_of entries and config aliases) must copy the source *after* its
        # custom fields are applied (otherwise they would lose them). Custom
        # entries keyed by an alias are applied after that alias copies its source.
        cache_1hr_count = fill_cache_1hr_pricing(merged, config)
        active_aliases = {k: v for k, v in aliases.items() if k not in filtered}
        base_custom = {
            k: v
            for k, v in custom.items()
            if k not in active_aliases and k not in upstream_aliases
        }
        alias_custom = {k: v for k, v in custom.items() if k in active_aliases}
        merged = apply_custom_models(merged, base_custom, filtered, True)
        for alias_key, target_key, extra_fields in _order_alias_dependencies(upstream_aliases):
            if target_key not in merged:
                continue
            resolved = copy.deepcopy(merged[target_key])
            resolved.update(copy.deepcopy(extra_fields))
            merged[alias_key] = resolved
            if alias_key in custom and alias_key not in active_aliases:
                merged = apply_custom_models(
                    merged, {alias_key: custom[alias_key]}, filtered, True
                )
        if aliases:
            merged = apply_aliases(merged, aliases, frozenset(filtered))
        merged = apply_custom_models(merged, alias_custom, filtered, True)
        cache_1hr_count += fill_cache_1hr_pricing(merged, config)
    else:
        # Legacy order (kept byte-for-byte compatible).
        # 6. Aliases
        if aliases:
            merged = apply_aliases(merged, aliases)

        # 7. Auto-fill cache 1hr pricing
        cache_1hr_count = fill_cache_1hr_pricing(merged, config)

        # 8. Custom models
        if custom:
            merged = apply_custom_models(merged, custom, filtered, False)

    # Resolve any stale alias_of entries carried over from existing data (e.g.
    # an alias upstream later deleted under sync_mode="additive").
    if any(isinstance(v, dict) and "alias_of" in v for v in merged.values()):
        merged, _ = resolve_upstream_aliases(merged, upstream, config)

    # 9. Write output
    changed, new_hash = write_output(merged, output_path, hash_path, old_hash)

    # 10. Report
    log.info("--- Sync Report ---")
    log.info("Total models in output: %d", len(merged))
    log.info("Added:     %d", stats["added"])
    log.info("Updated:   %d", stats["updated"])
    log.info("Unchanged: %d", stats["unchanged"])
    log.info("Upstream aliases resolved: %d", len(upstream_aliases))
    log.info("Aliases:   %d", len(aliases))
    log.info("Cache 1hr auto-filled: %d", cache_1hr_count)
    log.info("Custom:    %d", len(custom))

    # Machine-readable output for CI
    print(f"CHANGED={str(changed).lower()}")
    print(f"HASH={new_hash}")


if __name__ == "__main__":
    main()
