# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Decoder layer, both kinds, vs HF fp32 (real weights, HF layer input -> HF layer output).

Layers 0 (Gated DeltaNet) and 1 (gated full attention) at every test length and the batch-2 padded
case; every one of the 12 layers at 511 tokens. Besides whole-output PCC (which the residual
passthrough inflates) the layer's contribution (output - input) is checked too.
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
from models.demos.pplx_embed_v2_context.tt.decoder_layer import DecoderLayer
from models.demos.pplx_embed_v2_context.tt.rope import RotaryEmbedding
from models.demos.pplx_embed_v2_context.tt.weights import substate

CASES = [([n], li) for n in SEQ_LENS for li in (0, 1)] + [(BATCH2_LENS, 0), (BATCH2_LENS, 1)]
CASES += [([511], li) for li in range(2, 12)]


@pytest.fixture(scope="module")
def rope(pplx_device, text_cfg):
    return RotaryEmbedding.from_config(text_cfg, pplx_device, max_positions=16384)


@pytest.mark.parametrize(
    "lengths,layer_idx", CASES, ids=lambda x: "x".join(map(str, x)) if isinstance(x, list) else f"L{x}"
)
def test_decoder_layer(lengths, layer_idx, pplx_device, text_cfg, text_state, precision, rope, reference_for):
    ref = reference_for(lengths)
    layer = DecoderLayer.from_state_dict(
        substate(text_state, f"layers.{layer_idx}"), text_cfg, layer_idx, pplx_device, precision
    )
    inputs = inputs_for(pplx_device, ref)
    cos, sin = rope(inputs.position_ids)
    inputs.cos, inputs.sin = cos, sin
    h = to_device_packed(ref.layer_in[layer_idx], inputs.s_pad, pplx_device, precision.residual_dtype)
    out = layer(h, inputs)
    tt = from_device_packed(out, inputs.batch_size, inputs.s_pad, inputs.seq_len)
    value = valid_pcc(tt, ref.layer_out[layer_idx], lengths)
    delta = valid_pcc(tt - ref.layer_in[layer_idx], ref.layer_out[layer_idx] - ref.layer_in[layer_idx], lengths)
    report(
        f"decoder_layer/{text_cfg.layer_types[layer_idx]}/layer{layer_idx}", value, lengths, f"delta_pcc={delta:.6f}"
    )
    assert value >= PCC_BAR
    assert delta >= PCC_BAR
