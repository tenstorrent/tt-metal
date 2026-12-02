# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated full attention (bidirectional, key padding) vs HF fp32, layer 1, real weights.

Input is HF's own input_layernorm output for the layer, output is compared with HF's self_attn
output on valid tokens only. The batch-2 case has different real lengths per row.
"""

import pytest

from models.demos.pplx_embed_v2_context.tests.common import (
    BATCH2_LENS,
    PCC_BAR,
    SEQ_LENS,
    from_device_packed,
    inputs_for,
    report,
    to_device_packed,
    valid_pcc,
)
from models.demos.pplx_embed_v2_context.tt.attention import GatedAttention
from models.demos.pplx_embed_v2_context.tt.rope import RotaryEmbedding
from models.demos.pplx_embed_v2_context.tt.weights import substate

CASES = [[n] for n in SEQ_LENS] + [BATCH2_LENS]


@pytest.fixture(scope="module")
def rope(pplx_device, text_cfg):
    return RotaryEmbedding.from_config(text_cfg, pplx_device, max_positions=16384)


@pytest.mark.parametrize("layer_idx", [1])
@pytest.mark.parametrize("lengths", CASES, ids=lambda x: "x".join(map(str, x)))
def test_full_attention(lengths, layer_idx, pplx_device, text_cfg, text_state, precision, rope, reference_for):
    assert text_cfg.layer_types[layer_idx] == "full_attention"
    ref = reference_for(lengths)
    attn = GatedAttention.from_state_dict(
        substate(text_state, f"layers.{layer_idx}.self_attn"), text_cfg, pplx_device, precision
    )
    inputs = inputs_for(pplx_device, ref)
    cos, sin = rope(inputs.position_ids)
    x = to_device_packed(ref.mixer_in[layer_idx], inputs.s_pad, pplx_device)
    out = attn(x, cos, sin, inputs.cu_window_seqlens, inputs=inputs)
    tt = from_device_packed(out, inputs.batch_size, inputs.s_pad, inputs.seq_len)
    value = valid_pcc(tt, ref.mixer_out[layer_idx], lengths)
    report(f"full_attention/layer{layer_idx}", value, lengths)
    assert value >= PCC_BAR
