# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host tests for ``tt/config.py`` and ``reference/checkpoint.py``: the parsed GLM-5.3 config matches the checkpoint's
``config.json``, the indexer full/shared schedule matches the weights actually present, and the tensor prefixes resolve.
No device."""

from __future__ import annotations

import json
import math

import pytest

from models.experimental.glm53.reference import checkpoint
from models.experimental.glm53.tt.config import FULL, SHARED, Glm53Config, default_indexer_types

try:
    SNAPSHOT = checkpoint.default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

needs_ckpt = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3 checkpoint not available")


def test_defaults_are_glm53():
    c = Glm53Config()
    assert (c.hidden_size, c.num_hidden_layers, c.n_routed_experts) == (6144, 78, 256)
    assert (c.qk_nope_head_dim, c.qk_rope_head_dim, c.qk_head_dim) == (192, 64, 256)
    assert math.isinf(c.swiglu_limit)
    assert c.mlp_layer_types[:3] == ["dense"] * 3 and set(c.mlp_layer_types[3:]) == {"sparse"}
    assert c.full_indexer_layers == [0, 1, 2] + list(range(6, 78, 4))
    assert len(c.full_indexer_layers) == 21


def test_indexer_reuse_helpers():
    c = Glm53Config()
    assert c.indexer_source(2) == 2
    assert c.indexer_source(3) == 2 and c.indexer_source(5) == 2  # shared layers reuse the latest full layer
    assert c.indexer_source(6) == 6 and c.indexer_source(9) == 6
    assert c.full_indexer_rank(6) == 3 and c.full_indexer_rank(74) == 20
    assert c.owns_indexer(c.mtp_layer_idx) and c.is_moe(c.mtp_layer_idx)


def test_rejects_flash_config(expect_error):
    with expect_error(ValueError, "glm_moe_dsa"):
        Glm53Config.from_dict({"text_config": {"model_type": "glm5_next_text"}})


@needs_ckpt
def test_config_matches_checkpoint_json():
    raw = json.loads((SNAPSHOT / "config.json").read_text())
    c = Glm53Config.from_json(SNAPSHOT)
    for k in (
        "hidden_size",
        "num_hidden_layers",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "intermediate_size",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "routed_scaling_factor",
        "vocab_size",
    ):
        assert getattr(c, k) == raw[k], k
    assert c.rope_theta == raw["rope_parameters"]["rope_theta"]
    assert c.indexer_types == raw["indexer_types"]
    # The schedule derived from index_topk_freq / index_skip_topk_offset agrees with the shipped map.
    assert (
        default_indexer_types(c.num_hidden_layers, c.index_topk_freq, c.index_skip_topk_offset) == raw["indexer_types"]
    )


@needs_ckpt
def test_indexer_weights_follow_schedule():
    """``full`` layers (and the MTP layer) carry ``self_attn.indexer.*``; ``shared`` layers do not."""
    headers = checkpoint.shard_headers(SNAPSHOT)
    c = Glm53Config.from_json(SNAPSHOT)
    owners = {
        int(k[len(checkpoint.LAYER_PREFIX) :].split(".", 1)[0])
        for k in headers
        if k.startswith(checkpoint.LAYER_PREFIX) and ".self_attn.indexer." in k
    }
    expected = {i for i, t in enumerate(c.indexer_types) if t == FULL} | {c.mtp_layer_idx}
    assert owners == expected
    assert SHARED in c.indexer_types


@needs_ckpt
def test_checkpoint_prefixes_resolve():
    headers = checkpoint.shard_headers(SNAPSHOT)
    for key in (checkpoint.EMBED_KEY, checkpoint.FINAL_NORM_KEY, checkpoint.LM_HEAD_KEY):
        assert key in headers, key
    c = Glm53Config.from_json(SNAPSHOT)
    assert f"{checkpoint.LAYER_PREFIX}{c.mtp_layer_idx}.eh_proj.weight" in headers
    assert f"{checkpoint.LAYER_PREFIX}3.mlp.gate.e_score_correction_bias" in headers
