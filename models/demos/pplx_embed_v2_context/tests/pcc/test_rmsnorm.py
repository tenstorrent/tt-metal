# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Zero-centered RMSNorm vs HF fp32: layer-0 input_layernorm and the final norm, real weights."""

import pytest

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import (
    PCC_BAR,
    SEQ_LENS,
    from_device_packed,
    report,
    to_device_packed,
    valid_pcc,
)
from models.demos.pplx_embed_v2_context.tt.config import round_up
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm


@pytest.mark.parametrize("which", ["layer0_input_layernorm", "final_norm"])
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_rmsnorm(seq_len, which, pplx_device, text_cfg, text_state, precision, reference_for):
    ref = reference_for([seq_len])
    if which == "final_norm":
        weight, x, y = text_state["norm.weight"], ref.final_norm_in, ref.last_hidden
    else:
        weight, x, y = text_state["layers.0.input_layernorm.weight"], ref.layer_in[0], ref.mixer_in[0]
    norm = RMSNorm.from_weight(
        weight, eps=text_cfg.rms_norm_eps, zero_centered=True, device=pplx_device, precision=precision
    )
    s_pad = round_up(seq_len, 32)
    out = norm(to_device_packed(x, s_pad, pplx_device, ttnn.float32))
    tt = from_device_packed(out, 1, s_pad, seq_len)
    value = valid_pcc(tt, y, [seq_len])
    report(f"rmsnorm/{which}", value, [seq_len], f"max_abs={((tt - y).abs().max()):.3e}")
    assert value >= PCC_BAR
