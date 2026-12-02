# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for MiniMax-M3's checkpoint reading: the text backbone (utils/checkpoint.py), the shared weight
reader on an M3 checkpoint layout, and the config checks.

Synthetic checkpoints are quantized with the reference encoders in models/common/tests; the decoders themselves are
tested in models/common/tests/host/test_quantized_checkpoint.py. With HF_MODEL pointing at a quantized checkpoint, one
MXFP8 linear and one NVFP4 expert are also dequantized from it and range-checked.
"""

import json
import math
import os

import pytest
import torch
from safetensors.torch import save_file

from models.common.quantized_checkpoint import SafetensorsWeights, dequant_mxfp8, dequant_nvfp4
from models.common.tests.quantized_checkpoint_encoders import FP4_MAX, FP8_MAX, quantize_mxfp8, quantize_nvfp4
from models.demos.minimax_m3.utils.checkpoint import (
    check_supported_sparse_attention,
    read_text_backbone,
    text_config_of,
)
from models.demos.minimax_m3.utils.model_variant import load_config

# ---- key rewriting --------------------------------------------------------------------------------------
P = "language_model.model.layers.0."


def _synthetic_checkpoint(tmp_path):
    """Two shards; one MXFP8 scale and one NVFP4 scale sit in the other shard than their weight."""
    torch.manual_seed(4)
    q_w = torch.randn(128, 64, dtype=torch.bfloat16) * 0.02
    e_w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.02
    q_fp8, q_scale = quantize_mxfp8(q_w)
    e_packed, e_scale, e_gs = quantize_nvfp4(e_w)
    ex = P + "block_sparse_moe.experts.0.w1."
    shard_a = {
        P + "self_attn.q_proj.weight": q_fp8,
        P + "input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
        P + "block_sparse_moe.gate.weight": torch.randn(8, 64, dtype=torch.float32),
        ex + "weight_packed": e_packed,
        ex + "weight_global_scale": e_gs,
        "vision_tower.blocks.0.weight": torch.randn(4, 4),
    }
    shard_b = {
        P + "self_attn.q_proj.weight_scale_inv": q_scale,
        ex + "weight_scale": e_scale,
        ex + "input_global_scale": torch.tensor(17.0),
        "language_model.lm_head.weight": torch.randn(16, 64, dtype=torch.bfloat16),
    }
    weight_map = {}
    for name, shard in (("a.safetensors", shard_a), ("b.safetensors", shard_b)):
        save_file(shard, str(tmp_path / name))
        weight_map.update({k: name for k in shard})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return weight_map, q_fp8, q_scale, (e_packed, e_scale, e_gs)


def test_read_text_backbone_rewrites_keys_and_drops_aux(tmp_path):
    weight_map, q_fp8, q_scale, nvfp4 = _synthetic_checkpoint(tmp_path)
    sd = read_text_backbone(tmp_path, weight_map, ["a.safetensors", "b.safetensors"])
    assert set(sd) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.block_sparse_moe.gate.weight",
        "model.layers.0.block_sparse_moe.experts.0.w1.weight",
        "lm_head.weight",
    }
    gate = "model.layers.0.block_sparse_moe.gate.weight"
    assert sd[gate].dtype == torch.float32  # the MoE router stays fp32 (test_router_precision.py)
    assert all(t.dtype == torch.bfloat16 for k, t in sd.items() if k != gate)
    assert torch.equal(sd["model.layers.0.self_attn.q_proj.weight"], dequant_mxfp8(q_fp8, q_scale))
    assert torch.equal(sd["model.layers.0.block_sparse_moe.experts.0.w1.weight"], dequant_nvfp4(*nvfp4))
    # a shard subset reads only its own keys but still finds scales in the other shard
    assert set(read_text_backbone(tmp_path, weight_map, ["a.safetensors"])) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.block_sparse_moe.gate.weight",
        "model.layers.0.block_sparse_moe.experts.0.w1.weight",
    }


def test_safetensors_weights_read_quantized_checkpoint(tmp_path):
    _, q_fp8, q_scale, nvfp4 = _synthetic_checkpoint(tmp_path)
    w = SafetensorsWeights(tmp_path, prefix="language_model.", dtype=torch.float32)
    expert = "model.layers.0.block_sparse_moe.experts.0.w1.weight"
    assert w.has(expert) and w.has("model.layers.0.self_attn.q_proj.weight")
    assert not w.has("model.layers.0.block_sparse_moe.experts.1.w1.weight")
    assert torch.equal(w.get(expert), dequant_nvfp4(*nvfp4).float())
    assert torch.equal(w.get("model.layers.0.self_attn.q_proj.weight"), dequant_mxfp8(q_fp8, q_scale).float())


# ---- config ---------------------------------------------------------------------------------------------
def test_text_config_of_wraps_dict():
    class Wrapper:
        text_config = load_config("MiniMax-M3.1")

    tc = text_config_of(Wrapper())
    assert (
        tc.hidden_size == 6144
        and tc.rope_theta == 1e7
        and tc.sparse_attention_config["sparse_attention_freq"] == [1] * 60
    )


@pytest.mark.parametrize(
    "cfg, ok",
    [
        (
            {"sparse_attention_freq": [1, 1], "sparse_disable_index_value": [1, 1], "sparse_enable_kv_share": False},
            True,
        ),
        ({}, True),
        ({"sparse_attention_freq": [0, 1], "sparse_disable_index_value": [0, 1]}, True),  # dense layer: flag unused
        ({"sparse_attention_freq": [1, 1], "sparse_disable_index_value": [1, 0]}, False),
        ({"sparse_enable_kv_share": True}, False),
        ({"sparse_enable_vo_rope": True}, False),
    ],
)
def test_check_supported_sparse_attention(cfg, ok, expect_error):
    if ok:
        check_supported_sparse_attention(cfg)
    else:
        with expect_error(NotImplementedError, "unsupported sparse attention options"):
            check_supported_sparse_attention(cfg)


# ---- real checkpoint (optional) -------------------------------------------------------------------------
def _quantized_checkpoint():
    path = os.getenv("HF_MODEL")
    if not path or not os.path.isfile(os.path.join(path, "config.json")):
        return None
    with open(os.path.join(path, "config.json")) as f:
        return path if "quantization_config" in json.load(f) else None


@pytest.mark.skipif(_quantized_checkpoint() is None, reason="HF_MODEL is not a quantized checkpoint")
def test_real_checkpoint_dequant_ranges():
    w = SafetensorsWeights(_quantized_checkpoint(), prefix="language_model.", dtype=torch.float32)
    q = w.get("model.layers.3.self_attn.q_proj.weight")
    assert q.shape == (8192, 6144) and torch.isfinite(q).all()
    assert 0.005 < q.std().item() < 0.2

    expert = "model.layers.3.block_sparse_moe.experts.0.w1."
    e = w.get(expert + "weight")
    assert e.shape == (3072, 6144) and torch.isfinite(e).all()
    assert 0.005 < e.std().item() < 0.2
    # global_scale = 448 * 6 / amax(w), so the dequantized amax sits at (or just under) that bound
    bound = FP8_MAX * FP4_MAX / w.raw(w.prefix + expert + "weight_global_scale").item()
    assert math.isclose(e.abs().max().item(), bound, rel_tol=0.05)
