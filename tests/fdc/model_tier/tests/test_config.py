# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from tests.fdc.model_tier.config import ConfigError, load

SHIPPED = Path(__file__).parents[1] / "config.json"
BASE = json.loads(SHIPPED.read_text())


def _errors(tmp_path, cfg) -> list[str]:
    # The repo's expect_error fixture lives in a conftest; these tests run with --noconftest.
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg) if not isinstance(cfg, str) else cfg)
    try:
        load(path)
    except ConfigError as e:
        return e.errors
    pytest.fail("loaded without a ConfigError")


def _with(path: str, value):
    """BASE with one dotted key set; value DELETE removes it. A dot between digits stays in the key (glm-5.3-l6)."""
    cfg = copy.deepcopy(BASE)
    *parents, last = re.split(r"(?<!\d)\.|\.(?!\d)", path)
    node = cfg
    for p in parents:
        node = node[p]
    if value is DELETE:
        del node[last]
    else:
        node[last] = value
    return cfg


DELETE = object()


def test_shipped_config_loads():
    cfg = load(SHIPPED)
    assert cfg.sha256 == hashlib.sha256(SHIPPED.read_bytes()).hexdigest()
    assert cfg.mode("smoke")["duration_s"] == 300 and cfg.mode("soak")["progress_s"] == 600
    assert cfg.test("glm-5.3-l6")["prefix_tokens"] == 527360
    assert "prefix_tokens" not in cfg.test("kimi-k3.1-l1")
    assert cfg.data["kv_cache_rows"] == 532480


def test_every_error_in_one_pass(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["version"] = 2
    cfg["stage"] = "2x2"
    cfg["load"]["pattern"] = "spread"
    cfg["modes"]["smoke"]["timeout_s"] = 100
    cfg["thresholds"]["pcc_min"] = 1.5
    cfg["tests"]["glm-5.3-l7"]["indexer"] = "crafted"
    cfg["extra"] = 1
    errors = _errors(tmp_path, cfg)
    assert errors == ["config: unknown field 'extra'"]
    del cfg["extra"]
    errors = _errors(tmp_path, cfg)
    assert len(errors) == 6, errors
    for text in ("version", "stage", "load.pattern", "modes.smoke", "thresholds.pcc_min", "tests.glm-5.3-l7.indexer"):
        assert any(e.startswith(text) for e in errors), (text, errors)


@pytest.mark.parametrize(
    "path, value, message",
    [
        ("half", "middle", "half: 'middle' is not one of top, bottom"),
        ("load.hot_chip", [8, 0], "load.hot_chip: [8, 0] is outside the 8x4 mesh"),
        ("load.hot_chip", [0], "load.hot_chip: must be [row, col]"),
        ("load.hot_bias", 0, "load.hot_bias: must be a number in (0, inf]"),
        ("load.seed", -1, "load.seed: must be an integer >= 0"),
        ("load.extra", 1, "load: unknown field 'extra'"),
        ("hang_secs", 0, "hang_secs: must be an integer >= 1"),
        ("hang_secs", True, "hang_secs: must be an integer >= 1"),
        ("reset.cmd", " ", "reset.cmd: must be a non-empty string"),
        ("reset.tries", DELETE, "reset: missing field 'tries'"),
        ("modes.soak", {"duration_s": 3600, "timeout_s": 4800}, "modes.soak: missing field 'progress_s'"),
        ("modes.soak.timeout_s", 3600, "modes.soak: timeout_s 3600 must be > duration_s 3600"),
        ("modes.smoke.determinism_reps", 0, "modes.smoke.determinism_reps: must be an integer >= 1"),
        ("modes.collect.timeout_s", 1.5, "modes.collect.timeout_s: must be an integer >= 1"),
        ("thresholds.hot_share_min", 0, "thresholds.hot_share_min: must be a number in (0, 1]"),
        ("thresholds.avg_max_over_mean", 0.9, "thresholds.avg_max_over_mean: must be a number in [1, inf]"),
        ("kv_cache_rows", 532481, "kv_cache_rows: 532481 must be a multiple of 40960"),
        ("tests.kimi-k3.1-l9", {}, "tests: unknown field 'kimi-k3.1-l9'"),
        ("tests.glm-5.3-l6", DELETE, "tests: missing field 'glm-5.3-l6'"),
        ("tests.glm-5.3-l6.id", "<node id, TBD>", "tests.glm-5.3-l6.id: must be an exact pytest node id"),
        ("tests.glm-5.3-l6.id", "test_x.py", "tests.glm-5.3-l6.id: must be an exact pytest node id"),
        ("tests.glm-5.3-l6.id", "x::t[a b]", "tests.glm-5.3-l6.id: must be an exact pytest node id"),
        ("tests.glm-5.3-l6.id", "x.txt::t", "tests.glm-5.3-l6.id: 'x.txt::t' does not name a .py file"),
        ("tests.kimi-k3.1-l3.indexer", "injected", "tests.kimi-k3.1-l3.indexer: must be 'crafted'"),
        ("tests.kimi-k3.1-l1.prefix_tokens", 527360, "tests.kimi-k3.1-l1: unknown field 'prefix_tokens'"),
        ("tests.glm-5.3-l6.prefix_tokens", DELETE, "tests.glm-5.3-l6: missing field 'prefix_tokens'"),
        ("tests.glm-5.3-l7.prefix_tokens", 32768, "tests.glm-5.3-l7.prefix_tokens: must be an integer >= 65536"),
        ("tests.glm-5.3-l6.prefix_tokens", 527361, "must be a multiple of every stage chunk [2560, 5120]"),
        (
            "tests.glm-5.3-l6.prefix_tokens",
            163840,
            "tests.glm-5.3-l6.prefix_tokens: 163840 is below the dispatch start 168960",
        ),
        ("tests.kimi-k3.1-l3.prefix_tokens", 250880, "is below the dispatch start 256000"),
        ("tests.glm-5.3-l6.prefix_tokens", 532480, "532480 + chunk 5120 exceeds kv_cache_rows 532480"),
    ],
)
def test_bad_value(tmp_path, path, value, message):
    errors = _errors(tmp_path, _with(path, value))
    assert any(message in e for e in errors), errors


def test_shared_layer_has_no_dispatch_floor(tmp_path):
    # GLM-5.3-L7 dispatches from any chunk start; only the containment floor applies.
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_with("tests.glm-5.3-l7.prefix_tokens", 13 * 5120)))
    assert load(path).test("glm-5.3-l7")["prefix_tokens"] == 66560


def test_not_json(tmp_path):
    errors = _errors(tmp_path, "{not json")
    assert len(errors) == 1 and "c.json" in errors[0]
