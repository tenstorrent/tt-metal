# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 configuration: from an HF config, from the model YAMLs through train.py's model_builders, and FLOPs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ttml.models.qwen3_5 import (
    FSDP_REPLICATE,
    Qwen3_5,
    Qwen3_5Config,
    calculate_flops_per_token,
    create_qwen3_5_config_from_hf,
    fully_shard_model,
)

TT_TRAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TT_TRAIN / "sources" / "examples" / "train"))
from model_builders import (  # noqa: E402
    FLOPS_REGISTRY,
    FSDP_REPLICATE_DEFAULTS,
    FSDP_SHARD_FNS,
    Qwen3_5Spec,
    create_model,
    parse_model_config,
)

HF_9B = {
    "tie_word_embeddings": False,
    "text_config": {
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    },
}


def test_config_from_hf_text_config():
    cfg = create_qwen3_5_config_from_hf(HF_9B, max_sequence_length=2048)
    assert cfg.rotary_dim == 64
    assert cfg.layer_types == ("linear_attention",) * 3 + ("full_attention",) + cfg.layer_types[4:]
    assert sum(t == "full_attention" for t in cfg.layer_types) == 8
    assert cfg.max_position_embeddings == 2048 and cfg.rope_theta == 1e7


def test_default_config_derives_the_layer_layout():
    cfg = Qwen3_5Config()
    assert len(cfg.layer_types) == cfg.num_hidden_layers == 32
    assert [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"] == list(range(3, 32, 4))


def test_config_rejects_a_mismatched_layer_layout(expect_error):
    with expect_error(ValueError, "layer_types for 4 layers"):
        Qwen3_5Config(num_hidden_layers=4, layer_types=("linear_attention",) * 3)


def test_model_rejects_more_deltanet_value_heads_than_the_backward_supports(expect_error):
    # Qwen3.5-27B: 48 value heads; checked before any weight is allocated
    with expect_error(ValueError, "at most 32 DeltaNet value heads"):
        Qwen3_5(Qwen3_5Config(linear_num_value_heads=48))


def test_config_reads_top_level_rope_settings():
    # older serialisation: no rope_parameters, partial_rotary_factor and rope_theta on the text config itself
    text = {k: v for k, v in HF_9B["text_config"].items() if k != "rope_parameters"}
    text.update(partial_rotary_factor=0.25, rope_theta=5_000_000.0)
    cfg = create_qwen3_5_config_from_hf({"text_config": text}, max_sequence_length=2048)
    assert cfg.rotary_dim == 64 and cfg.rope_theta == 5e6


def test_config_without_partial_rotary_factor_uses_the_qwen3_5_default():
    text = {k: v for k, v in HF_9B["text_config"].items() if k != "rope_parameters"}
    cfg = create_qwen3_5_config_from_hf({"text_config": text}, max_sequence_length=2048)
    assert cfg.rotary_dim == 64  # 0.25 * head_dim, as HF's Qwen3_5TextConfig defaults


@pytest.mark.parametrize("name,blocks,tied", [("qwen3_5_08b", 24, True), ("qwen3_5_9b", 32, False)])
def test_model_yaml_parses_into_the_qwen3_5_adapter(name, blocks, tied):
    yaml_config = yaml.safe_load((TT_TRAIN / "configs" / "model_configs" / f"{name}.yaml").read_text())
    cfg = parse_model_config(yaml_config)
    assert cfg.model_type == "qwen3_5" and isinstance(cfg.spec, Qwen3_5Spec)
    assert cfg.num_blocks == blocks and cfg.max_sequence_length % 64 == 0
    assert (cfg.weight_tying.name == "Enabled") == tied
    assert FLOPS_REGISTRY["qwen3_5"] is calculate_flops_per_token
    assert FSDP_REPLICATE_DEFAULTS["qwen3_5"] is FSDP_REPLICATE  # train.py keeps these replicated under FSDP
    assert FSDP_SHARD_FNS["qwen3_5"] is fully_shard_model  # and wraps the model as from_pretrained does


def test_flops_count_the_9b_parameters():
    cfg = create_qwen3_5_config_from_hf(HF_9B, max_sequence_length=2048)
    flops = calculate_flops_per_token(cfg, 2048)
    embedding = cfg.vocab_size * cfg.hidden_size
    # 6 N with N = the 8.95B text parameters minus the embedding (a lookup), plus about 1 GFLOP of sequence mixing
    assert 6 * (8.95e9 - embedding) < flops < 6 * (8.95e9 - embedding) + 1.5e9
    assert calculate_flops_per_token(cfg, 4096) > flops  # the attention term grows with the sequence


@pytest.mark.requires_device
def test_model_builders_creates_a_trainable_qwen3_5():
    import ttml

    import ttnn

    tiny = {
        "transformer_config": {
            "model_type": "qwen3_5",
            "num_heads": 4,
            "num_groups": 2,
            "embedding_dim": 512,
            "head_dim": 128,
            "intermediate_dim": 1024,
            "num_blocks": 4,
            "vocab_size": 1000,
            "max_sequence_length": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
        }
    }
    model = create_model(parse_model_config(tiny))
    assert [b.layer_type for b in model.blocks] == ["linear_attention"] * 3 + ["full_attention"]
    tokens = np.random.default_rng(0).integers(0, 1000, size=(1, 1, 1, 128)).astype(np.uint32)
    logits = model(ttml.autograd.Tensor.from_numpy(tokens, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), None)
    assert list(logits.shape()) == [1, 1, 128, 1024]  # vocab tile-padded to 1024
    ttml.ops.unary.mean(logits).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
