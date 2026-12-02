# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet prefill (causal conv + chunked delta rule) vs HF fp32, layer 0, real weights.

Input is HF's input_layernorm output for the layer; output is compared with HF's linear_attn output on
valid tokens only. The batch-2 case exercises the padding mask (HF apply_mask_to_padding_states).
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
from models.demos.pplx_embed_v2_context.tt.gated_deltanet import GatedDeltaNet
from models.demos.pplx_embed_v2_context.tt.weights import substate

CASES = [[n] for n in SEQ_LENS] + [BATCH2_LENS]


@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.parametrize("lengths", CASES, ids=lambda x: "x".join(map(str, x)))
def test_gated_deltanet(lengths, layer_idx, pplx_device, text_cfg, text_state, precision, reference_for):
    assert text_cfg.layer_types[layer_idx] == "linear_attention"
    ref = reference_for(lengths)
    gdn = GatedDeltaNet.from_state_dict(
        substate(text_state, f"layers.{layer_idx}.linear_attn"), text_cfg, pplx_device, precision
    )
    inputs = inputs_for(pplx_device, ref)
    x = to_device_packed(ref.mixer_in[layer_idx], inputs.s_pad, pplx_device)
    out = gdn(x, inputs.batch_size, token_mask=inputs.gdn_token_mask)
    tt = from_device_packed(out, inputs.batch_size, inputs.s_pad, inputs.seq_len)
    value = valid_pcc(tt, ref.mixer_out[layer_idx], lengths)
    report(f"gated_deltanet/layer{layer_idx}", value, lengths)
    assert value >= PCC_BAR
