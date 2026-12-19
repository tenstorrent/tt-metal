# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

import huggingface_hub
import pytest

from models.experimental.alpamayo2_edge.common.config import (
    MODEL_REVISION,
    load_config,
    resolve_model_dir,
    validate_supported,
)
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import full_depth_only


@full_depth_only
def test_config_matches_checkpoint(cfg):
    assert (cfg.text.hidden, cfg.text.layers, cfg.text.mlp) == (2048, 28, 9216)
    assert (cfg.expert.hidden, cfg.expert.layers, cfg.expert.mlp) == (512, 28, 3840)
    assert cfg.vision.layers == 27 and cfg.projector.hidden == 11520
    assert cfg.tokens.future_start == 135084


def test_readme_downloads_the_pinned_revision():
    assert MODEL_REVISION in (Path(__file__).parents[1] / "README.md").read_text()


@pytest.mark.parametrize("override, expected", [(None, MODEL_REVISION), ("main", "main")])
def test_resolve_model_dir_revision(override, expected, monkeypatch):
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision: calls.append(revision) or "/x")
    if override is None:
        monkeypatch.delenv("ALPAMAYO_REVISION", raising=False)
    else:
        monkeypatch.setenv("ALPAMAYO_REVISION", override)
    resolve_model_dir()
    assert calls == [expected]


def test_unknown_weight_prefix_raises(model_dir, expect_error):
    with expect_error(KeyError, "no checkpoint tensors under prefix"):
        load_weights(model_dir, "vlm.model.no_such_module.")


def test_num_layers_override(monkeypatch, model_dir):
    monkeypatch.setenv("ALPAMAYO_NUM_LAYERS", "2")
    c = load_config(model_dir)
    assert c.vision.layers == c.text.layers == c.expert.layers == 2


@pytest.mark.parametrize("layers, message", [("0", "must be >= 1"), ("28", "deeper than the checkpoint's 27-layer")])
def test_num_layers_override_out_of_range_raises(monkeypatch, model_dir, layers, message, expect_error):
    monkeypatch.setenv("ALPAMAYO_NUM_LAYERS", layers)
    with expect_error(ValueError, message):
        load_config(model_dir)


@pytest.mark.parametrize(
    "part, change, message",
    [
        ("action", {"use_classifier_free_guidance": True}, "unguided Euler"),
        ("action", {"int_method": "rk4"}, "unguided Euler"),
        ("action", {"expert_non_causal_attention": False}, "non-causal"),
        ("expert", {"layers": 27}, r"KV-cache geometry \(layers\)"),
        ("expert", {"kv_heads": 4}, r"KV-cache geometry \(kv_heads\)"),
        ("expert", {"head_dim": 64}, r"KV-cache geometry \(head_dim\)"),
        ("expert", {"rope_theta": 10000.0}, r"rotary frequencies \(rope_theta\)"),
        ("vision", {"hidden_act": "gelu"}, "tanh-approximated GELU"),
        ("action", {"n_waypoints": 48}, "multiple of 32"),
    ],
)
def test_unsupported_config_rejected(cfg, part, change, message, expect_error):
    validate_supported(cfg)
    with expect_error(ValueError, message):
        validate_supported(replace(cfg, **{part: replace(getattr(cfg, part), **change)}))
