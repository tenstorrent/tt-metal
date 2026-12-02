# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Partial interleaved MRoPE: device cos/sin vs HF `Qwen3_5TextRotaryEmbedding`, and the rotation.

* text positions (all three axes equal) vs the cos/sin HF produced inside the real forward;
* general 3-axis positions (distinct T/H/W, as the vision stage will feed) vs HF rotary_emb called
  directly with [3, B, S] positions;
* apply_rotary on random q vs HF `apply_rotary_pos_emb` (partial 64 of 256 channels).
"""

import pytest
import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import PCC_BAR, SEQ_LENS, pcc, report
from models.demos.pplx_embed_v2_context.tt.config import round_up
from models.demos.pplx_embed_v2_context.tt.rope import RotaryEmbedding, apply_rotary, reference_cos_sin
from models.demos.pplx_embed_v2_context.tt.text_model import build_text_inputs, unpack_hidden


def _device_cos_sin(rope, device, positions):
    """positions [3, B, L] -> device cos/sin unpacked to [B, L, rd]."""
    _, b, ln = positions.shape
    inputs = build_text_inputs(device, b, ln, position_ids=positions)
    cos, sin = rope(inputs.position_ids)
    return (
        unpack_hidden(ttnn.to_torch(cos).float(), b, inputs.s_pad, ln),
        unpack_hidden(ttnn.to_torch(sin).float(), b, inputs.s_pad, ln),
    )


@pytest.fixture(scope="module")
def rope(pplx_device, text_cfg):
    return RotaryEmbedding.from_config(text_cfg, pplx_device, max_positions=16384)


@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_rope_text_positions(seq_len, rope, pplx_device, reference_for):
    ref = reference_for([seq_len])
    positions = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, -1)
    cos, sin = _device_cos_sin(rope, pplx_device, positions)
    v_cos, v_sin = pcc(cos, ref.cos), pcc(sin, ref.sin)
    err = max((cos - ref.cos).abs().max().item(), (sin - ref.sin).abs().max().item())
    report("rope/text_cos", v_cos, [seq_len], f"max_abs(cos,sin)={err:.3e}")
    report("rope/text_sin", v_sin, [seq_len])
    assert v_cos >= PCC_BAR and v_sin >= PCC_BAR
    assert err < 1e-2  # bfloat16 table rounding


def test_rope_3d_positions(rope, pplx_device, text_cfg, hf_model_fn):
    """Distinct T/H/W positions (vision-like grid followed by text) vs HF rotary_emb."""
    g = torch.Generator().manual_seed(0)
    b, ln = 2, 300
    t = torch.randint(0, 4000, (b, ln), generator=g)
    h = torch.randint(0, 4000, (b, ln), generator=g)
    w = torch.randint(0, 4000, (b, ln), generator=g)
    positions = torch.stack([t, h, w])  # [3, B, L]
    hf_rope = hf_model_fn().language_model.rotary_emb
    hf_cos, hf_sin = hf_rope(torch.zeros(1, dtype=torch.float32), positions)
    my_cos, my_sin = reference_cos_sin(text_cfg, positions)
    assert torch.allclose(my_cos, hf_cos, atol=1e-6) and torch.allclose(my_sin, hf_sin, atol=1e-6)
    cos, sin = _device_cos_sin(rope, pplx_device, positions)
    v_cos, v_sin = pcc(cos, hf_cos), pcc(sin, hf_sin)
    err = max((cos - hf_cos).abs().max().item(), (sin - hf_sin).abs().max().item())
    report("rope/3d_cos", v_cos, [ln, ln], f"max_abs(cos,sin)={err:.3e}")
    report("rope/3d_sin", v_sin, [ln, ln])
    assert v_cos >= PCC_BAR and v_sin >= PCC_BAR
    assert err < 1e-2


@pytest.mark.parametrize("seq_len", [77, 2048])
def test_apply_rotary(seq_len, rope, pplx_device, text_cfg):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    g = torch.Generator().manual_seed(1)
    nh, d = text_cfg.num_attention_heads, text_cfg.head_dim
    q = torch.randn(1, nh, seq_len, d, generator=g)
    positions = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, -1)
    ref_cos, ref_sin = reference_cos_sin(text_cfg, positions)
    ref_q, _ = apply_rotary_pos_emb(q, q, ref_cos, ref_sin)

    s_pad = round_up(seq_len, 32)
    inputs = build_text_inputs(pplx_device, 1, seq_len, position_ids=positions)
    cos, sin = rope(inputs.position_ids)
    qp = torch.zeros(1, nh, s_pad, d)
    qp[:, :, :seq_len] = q
    tq = ttnn.from_torch(qp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=pplx_device)
    out = ttnn.to_torch(apply_rotary(tq, cos, sin, text_cfg.rotary_dim)).float()[:, :, :seq_len]
    value = pcc(out, ref_q)
    report("rope/apply_rotary", value, [seq_len])
    assert value >= 0.999
