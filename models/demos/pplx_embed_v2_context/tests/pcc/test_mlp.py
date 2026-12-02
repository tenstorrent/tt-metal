# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SiLU-gated MLP vs HF fp32 (layers 0 and 1, real weights)."""

import pytest

from models.demos.pplx_embed_v2_context.tests.common import (
    PCC_BAR,
    SEQ_LENS,
    from_device_packed,
    report,
    to_device_packed,
    valid_pcc,
)
from models.demos.pplx_embed_v2_context.tt.config import round_up
from models.demos.pplx_embed_v2_context.tt.mlp import MLP
from models.demos.pplx_embed_v2_context.tt.weights import substate


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_mlp(seq_len, layer_idx, pplx_device, text_cfg, text_state, precision, reference_for):
    ref = reference_for([seq_len])
    mlp = MLP.from_state_dict(substate(text_state, f"layers.{layer_idx}.mlp"), text_cfg, pplx_device, precision)
    s_pad = round_up(seq_len, 32)
    out = mlp(to_device_packed(ref.mlp_in[layer_idx], s_pad, pplx_device))
    tt = from_device_packed(out, 1, s_pad, seq_len)
    value = valid_pcc(tt, ref.mlp_out[layer_idx], [seq_len])
    report(f"mlp/layer{layer_idx}", value, [seq_len])
    assert value >= PCC_BAR
