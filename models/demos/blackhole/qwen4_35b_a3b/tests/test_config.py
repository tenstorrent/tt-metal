# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Config derivations for the real config.json, range validation, and 'no model-size literals' guards (no device)."""

import copy
import json
import re
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.config import FULL, LINEAR, Qwen4Config, tiles

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def document(checkpoint_dir):
    return json.loads((checkpoint_dir / "config.json").read_text())


def test_real_config_dimensions(real_config):
    c = real_config
    assert (c.hidden_size, c.residual_branches, c.residual_rank, c.residual_width) == (2048, 4, 256, 8192)
    assert c.num_hidden_layers == 40 and len(c.gdn_layers) == 30 and len(c.qsa_layers) == 10
    assert c.qsa_layers == tuple(range(3, 40, 4)) and all(c.layer_types[i] == LINEAR for i in c.gdn_layers)
    assert (c.gdn_qk_heads, c.gdn_value_heads, c.gdn_gqa) == (16, 32, 2)
    assert (c.gdn_qk_width, c.gdn_value_width, c.gdn_qkv_width, c.gdn_state_shape) == (2048, 4096, 8192, (32, 128, 128))
    assert (c.qsa_query_heads, c.qsa_kv_heads, c.qsa_gqa, c.qsa_head_dim, c.qsa_rope_dim) == (16, 2, 8, 256, 64)
    assert (c.qsa_query_width, c.qsa_kv_width, c.index_qk_width) == (4096, 512, 640)
    assert (c.index_budget, c.index_compress_ratio, c.index_topk_groups, c.max_attended_tokens) == (2048, 4, 512, 2051)
    assert (c.num_experts, c.top_k, c.expert_intermediate_size, c.shared_expert_intermediate_size) == (256, 8, 512, 512)
    assert c.norm_topk_prob is True and c.gdn_output_gate == "sigmoid" and c.rms_norm_eps == 1e-6
    # PLE: ple_layer_ids [2] is 1-indexed -> decoder layer 1; hash index is the list position (0)
    assert c.ple_layers == (1,) and c.ple_layer_for_checkpoint == 1 and c.layer_types[1] == LINEAR
    assert (c.ple_heads, c.ple_head_dim, c.ple_embedding_width, c.ple_conv_state_len) == (16, 128, 2048, 9)
    assert (c.ngram_vocab_size_base, c.ngram_divisible_by, c.ngram_shards, c.ple_seed) == (10_000_000, 512, 128, 1234)
    assert (c.mtp_layers, c.mtp_layer_types, c.mtp_uses_shared_embeddings) == (1, (FULL,), True)
    assert (c.eos_token_id, c.vocab_size, c.rope_theta, c.mrope_section, c.vision_depth) == (
        248044,
        248320,
        1e7,
        (11, 11, 10),
        27,
    )
    assert len(c.config_sha256) == 64


def test_per_chip_tp4(real_config):
    p = real_config.per_chip(4)
    assert (p.hidden_per_chip, p.vocab_per_chip, p.shared_inter_per_chip) == (512, 62080, 128)
    g = p.gdn
    assert (g.qk_heads, g.value_heads, g.qk_width, g.value_width, g.qkv_width) == (4, 8, 512, 1024, 2048)
    assert g.state_shape == (8, 128, 128)
    q = p.qsa
    assert (q.kv_tp, q.dp, q.q_heads_per_chip, q.kv_heads_per_chip, q.index_heads_per_chip) == (2, 2, 8, 1, 4)
    assert (q.q_width_per_chip, q.kv_width_per_chip) == (2048, 256)
    # chip = dp_index * kv_tp + kv_index: the TP pair is a connected card pair (0,1) / (2,3)
    assert [(c.dp_index, c.kv_index, c.q_heads, c.kv_heads, c.users) for c in (q.chip(i, 32) for i in range(4))] == [
        (0, 0, (0, 8), (0, 1), (0, 16)),
        (0, 1, (8, 16), (1, 2), (0, 16)),
        (1, 0, (0, 8), (0, 1), (16, 32)),
        (1, 1, (8, 16), (1, 2), (16, 32)),
    ]
    ep, hybrid = p.moe_ep, p.moe_hybrid
    assert (ep.ep, ep.tp, ep.experts_per_group, ep.inter_per_chip, ep.inter_tiles_per_chip) == (4, 1, 64, 512, 16)
    assert (hybrid.ep, hybrid.tp, hybrid.experts_per_group, hybrid.inter_per_chip, hybrid.inter_tiles_per_chip) == (
        2,
        2,
        128,
        256,
        8,
    )
    assert ep.hidden_tiles == hybrid.hidden_tiles == 64
    assert [ep.chip_slice(i) for i in range(4)] == [
        ((0, 64), (0, 512)),
        ((64, 128), (0, 512)),
        ((128, 192), (0, 512)),
        ((192, 256), (0, 512)),
    ]
    assert [hybrid.chip_slice(i) for i in range(4)] == [
        ((0, 128), (0, 256)),
        ((0, 128), (256, 512)),
        ((128, 256), (0, 256)),
        ((128, 256), (256, 512)),
    ]


def test_per_chip_tp2(real_config, expect_error):
    p = real_config.per_chip(2)
    assert (p.gdn.qk_heads, p.gdn.value_heads, p.gdn.qkv_width) == (8, 16, 4096)
    assert (p.qsa.kv_tp, p.qsa.dp, p.qsa.q_heads_per_chip, p.qsa.kv_heads_per_chip) == (2, 1, 8, 1)
    assert (p.moe_ep.experts_per_group, p.moe_ep.inter_per_chip) == (128, 512)
    assert (p.moe_hybrid.ep, p.moe_hybrid.tp, p.moe_hybrid.experts_per_group, p.moe_hybrid.inter_per_chip) == (
        1,
        2,
        256,
        256,
    )
    with expect_error(ValueError, match="TP in"):
        real_config.per_chip(8)


def test_sibling_checkpoint_loads_without_pins(document):
    """The same code path must accept a larger sibling of the family (Qwen3.8-Flash-Next dims): no equality pins."""

    sibling = copy.deepcopy(document)
    text = sibling["text_config"]
    text.update(
        hidden_size=2560, hc_lowrank=320, num_hidden_layers=48, linear_num_value_heads=48, num_attention_heads=24,
        num_experts=512, num_experts_per_tok=10, moe_intermediate_size=640, shared_expert_intermediate_size=640,
        ple_embed_dim=2560, ngram_vocab_size_base=20_000_000, make_ngram_vocab_size_divisible_by=128,
        max_position_embeddings=262144,
    )  # fmt: skip
    text["layer_types"] = (["linear_attention"] * 3 + ["full_attention"]) * 12
    c = Qwen4Config.from_dict(sibling)
    assert c.residual_width == 10240 and c.gdn_gqa == 3 and c.qsa_gqa == 12 and len(c.qsa_layers) == 12
    p = c.per_chip(4)
    assert (
        p.gdn.value_heads,
        p.qsa.q_heads_per_chip,
        p.moe_ep.experts_per_group,
        p.moe_hybrid.inter_tiles_per_chip,
    ) == (12, 12, 128, 10)


def test_layer_types_default_to_the_interval(document):
    text = copy.deepcopy(document["text_config"])
    del text["layer_types"]
    assert Qwen4Config.from_dict(text).layer_types == Qwen4Config.from_dict(document).layer_types  # interval 4
    text["layer_types"] = (
        ["linear_attention"] * 3 + ["indexed_attention"] + list(document["text_config"]["layer_types"][4:])
    )
    assert Qwen4Config.from_dict(text).layer_types[3] == FULL  # HF's renamed type is the same layer kind


@pytest.mark.parametrize(
    "change, match",
    [
        ({"linear_num_value_heads": 33}, "multiple of the q/k heads"),
        ({"num_attention_heads": 15}, "multiple of the KV heads"),
        ({"num_experts_per_tok": 257}, "top_k"),
        ({"indexer_budget": 2050}, "multiple of indexer_compress_ratio"),
        ({"indexer_kv_heads": 2}, "exactly one indexer key head"),
        ({"hidden_size": 2000}, "tile aligned"),
        ({"layer_types": ["linear_attention"] * 39}, "layer_types has 39"),
        ({"layer_types": ["linear_attention"] * 39 + ["mamba"]}, "unsupported layer types"),
        ({"ple_layer_ids": [4]}, "PLE layer 3 must be a linear-attention"),
        ({"ple_embed_dim": 2050}, "must divide over 16 n-gram heads"),
        ({"output_gate_type": "gelu"}, "output gate"),
        ({"hc_count": 1}, "hc_count"),
        ({"head_dim": 250}, "rotary"),
        ({"hidden_size": None}, "hidden_size is required"),
        ({"hc_lowrank": None}, "hc_lowrank is required"),
        ({"indexer_head_dim": None}, "indexer_head_dim is required"),
        ({"ngram_vocab_size_base": None}, "ngram_vocab_size_base is required"),
    ],
)
def test_range_validation(document, change, match, expect_error):
    text = copy.deepcopy(document["text_config"])
    text.update(change)
    with expect_error(ValueError, match=match):
        Qwen4Config.from_dict(text)


def test_mrope_sections_must_cover_half_the_rotary_dim(document, expect_error):
    text = copy.deepcopy(document["text_config"])
    text["rope_parameters"]["mrope_section"] = [11, 11, 11]
    with expect_error(ValueError, match="mrope_section"):
        Qwen4Config.from_dict(text)


def test_tiles_must_be_aligned(expect_error):
    assert tiles(2048) == 64 and tiles(32) == 1
    with expect_error(ValueError, match="tile"):
        tiles(100)


def test_no_model_size_literals_or_pins_in_the_package():
    """config.py is the only place a dimension may come from: no Qwen3.8 numbers, no _expect pins, no SHA pins."""

    forbidden = re.compile(
        r"\b(2560|640|320|1536|4160|20_000_000|889658f2|99e81524)\b|_expect\(|CONFIG_SHA256|INDEX_SHA256"
    )
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        if {"tests", "fused"} & set(path.relative_to(PACKAGE).parts):
            continue  # tests/ (incl. perf scripts) and fused/ (kernel wrappers whose tile constants are fixed by the kernel build)
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if forbidden.search(line.split("#")[0]):  # code only: a comment may quote a shape
                offenders.append(f"{path.relative_to(PACKAGE)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
