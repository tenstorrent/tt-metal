# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's per-layer NoPE attention (``no_rope_layers``). No device.

Three statements of one layer are pinned against each other, so a device PCC miss is not the first
place a wrong one shows:

  * HF's ``MistralLarge4TextAttention`` with ``use_rope`` false, written out below in its expanded
    form (per-head keys and values from ``kv_b_proj``), without SSMax and with every token visible
    (dense causal attention), as the device tests run it;
  * ``MLAReference(config, layer_idx)``, the absorbed form the device tests compare against;
  * the layout ttMLA builds the layer in (``ttMLA.layer_config`` and ``ttMLA.pad_nope_layer_weights``):
    Kimi K3's NoPE layout with zero rope columns, at the model's softmax scale.
"""

import copy

import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.reference.mla_reference import MLAReference
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA

NOPE_LAYER, ROPE_LAYER = 3, 2
HIDDEN, HEADS, SEQ = 96, 4, 40
QK, V, LATENT = 128, 128, 512  # the checkpoint's qk_head_dim, v_head_dim, kv_lora_rank
MAX_REL_ERROR = 1e-4  # fp32, same math in a different order


def _config():
    config = mistral_large_4_hf_config()
    config.hidden_size = HIDDEN
    config.num_attention_heads = HEADS
    config.ssmax_scaling = False
    config.lerope = False
    config.attention_dropout = 0.0
    return config


def _nope_layer_weights():
    """HF shapes of a NoPE layer: q is nope only, the latent has no rope part."""
    generator = torch.Generator().manual_seed(7)

    def linear(out_features, in_features, std=0.1):
        return torch.randn(out_features, in_features, generator=generator) * std

    return {
        "q_proj.weight": linear(HEADS * QK, HIDDEN),
        "kv_a_proj_with_mqa.weight": linear(LATENT, HIDDEN),
        "kv_a_layernorm.weight": torch.rand(LATENT, generator=generator) + 0.5,
        "kv_b_proj.weight": linear(HEADS * (QK + V), LATENT),
        "o_proj.weight": linear(HIDDEN, HEADS * V),
    }


def _hidden():
    return torch.randn(1, SEQ, HIDDEN, generator=torch.Generator().manual_seed(11))


def _hf_nope_attention(weights, hidden, rms_norm_eps):
    """MistralLarge4TextAttention.forward for a NoPE layer, expanded keys and values, causal."""
    seq = hidden.shape[1]
    q = (hidden @ weights["q_proj.weight"].T).view(1, seq, HEADS, QK).transpose(1, 2)
    latent = hidden @ weights["kv_a_proj_with_mqa.weight"].T
    latent = (
        latent * torch.rsqrt(latent.pow(2).mean(-1, keepdim=True) + rms_norm_eps) * weights["kv_a_layernorm.weight"]
    )
    kv = (latent @ weights["kv_b_proj.weight"].T).view(1, seq, HEADS, QK + V).transpose(1, 2)
    keys, values = kv[..., :QK], kv[..., QK:]
    scores = q @ keys.transpose(-1, -2) * QK**-0.5
    scores = scores.masked_fill(torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ values
    return out.transpose(1, 2).reshape(1, seq, HEADS * V) @ weights["o_proj.weight"].T


def _reference(config, weights, layer_idx):
    reference = MLAReference(config, layer_idx=layer_idx).eval()
    reference.attention.load_state_dict(weights)
    return reference


def _rel_error(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def test_reference_nope_layer_is_hf_nope_attention():
    config, weights, hidden = _config(), _nope_layer_weights(), _hidden()
    reference = _reference(config, weights, NOPE_LAYER)
    assert reference.attention.softmax_scale == QK**-0.5
    with torch.no_grad():
        out, _, _ = reference(hidden, position_ids=torch.arange(SEQ)[None])
    assert _rel_error(out, _hf_nope_attention(weights, hidden, config.rms_norm_eps)) < MAX_REL_ERROR


def test_reference_follows_the_schedule_by_layer():
    """The same config builds a RoPE layer at a RoPE index: rope columns in the latent, a rotation applied."""
    config = _config()
    nope, rope = (MLAReference(config, layer_idx=i) for i in (NOPE_LAYER, ROPE_LAYER))
    assert (nope.use_nope, rope.use_nope) == (True, False)
    assert nope.attention.kv_a_proj_with_mqa.weight.shape == (LATENT, HIDDEN)
    assert rope.attention.kv_a_proj_with_mqa.weight.shape == (LATENT + 64, HIDDEN)
    assert nope.attention.kv_b_proj.weight.shape == (HEADS * (QK + V), LATENT)
    assert rope.attention.kv_b_proj.weight.shape == (HEADS * (64 + V), LATENT)
    assert nope.attention.softmax_scale == rope.attention.softmax_scale == QK**-0.5


def _device_layout_output(config, weights, hidden, softmax_width):
    """The layer as ttMLA builds it (layer config, padded weights), computed by the reference at a softmax
    scale of softmax_width ** -0.5. ttMLA takes that width from the model's config, not from the layer's."""
    layer_config = ttMLA.layer_config(config, NOPE_LAYER)
    reference = _reference(layer_config, ttMLA.pad_nope_layer_weights(config, weights), layer_idx=0)
    reference.attention.softmax_scale = softmax_width**-0.5
    with torch.no_grad():
        out, _, _ = reference(hidden, position_ids=torch.arange(SEQ)[None])
    return out


def test_device_layout_of_a_nope_layer_is_hf_nope_attention():
    config, weights, hidden = _config(), _nope_layer_weights(), _hidden()
    expected = _hf_nope_attention(weights, hidden, config.rms_norm_eps)
    assert _rel_error(_device_layout_output(config, weights, hidden, QK), expected) < MAX_REL_ERROR
    # Negative control: at the padded rows' own width (qk_nope + 2 * qk_rope) the output is measurably off,
    # so the scale's width is not a free choice.
    assert _rel_error(_device_layout_output(config, weights, hidden, QK + 64), expected) > 100 * MAX_REL_ERROR


def test_padding_puts_zero_rope_columns_after_each_heads_q_and_after_the_latent():
    """Hand-sized: 2 heads, qk_nope 1 + qk_rope 1, kv_lora_rank 2, hidden 1."""
    config = copy.copy(_config())
    config.num_attention_heads, config.qk_nope_head_dim, config.qk_rope_head_dim, config.kv_lora_rank = 2, 1, 1, 2
    weights = {
        "q_proj.weight": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),  # head 0: 1, 2; head 1: 3, 4
        "kv_a_proj_with_mqa.weight": torch.tensor([[5.0], [6.0]]),
        "o_proj.weight": torch.tensor([[9.0]]),
    }
    padded = ttMLA.pad_nope_layer_weights(config, weights)
    assert padded["q_proj.weight"].flatten().tolist() == [1.0, 2.0, 0.0, 3.0, 4.0, 0.0]
    assert padded["kv_a_proj_with_mqa.weight"].flatten().tolist() == [5.0, 6.0, 0.0]
    assert padded["o_proj.weight"] is weights["o_proj.weight"]
    assert weights["q_proj.weight"].shape == (4, 1)  # the caller's dict is not changed
    assert ttMLA.pad_nope_layer_weights(config, {}) == {}  # a cache-only load has nothing to pad


def test_padding_refuses_a_rope_layers_shapes(expect_error):
    config = _config()
    weights = _nope_layer_weights()
    weights["kv_a_proj_with_mqa.weight"] = torch.zeros(LATENT + 64, HIDDEN)
    with expect_error(AssertionError, "no rope part"):
        ttMLA.pad_nope_layer_weights(config, weights)
