# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet of Qwen3.8-Flash-Next on Blackhole Galaxy: the qwen36 TPGatedDeltaNet with an fp32 g-gate.

Reference: HF Qwen4ExpTextGatedDeltaNet, g = -exp(A_log) * softplus(a + dt_bias), the log decay of the recurrent
state. qwen36 computes softplus(a + dt_bias) as a bf16 SOFTPLUS post-activation, which returns 0 for inputs below
about -8 and is ~75% low between -8 and -4. Flash-Next's a + dt_bias is negative for most tokens, so those tokens
get g = 0 (no decay): the state forgets too slowly and the error grows with the position, in prefill and decode
(layer 0 GDN output against HF over a 1920-token prefill: PCC 0.9994 in the first 128 tokens, 0.9887 in the last).
The standalone ttnn.softplus in fp32 matches torch (relative error < 1e-4 on [-17, 10]); the fused SOFTPLUS
activation flushes to 0 even on fp32 inputs, so the gate is an fp32 add followed by ttnn.softplus. dt_bias is kept
in fp32 from load time, so the add needs no typecast (decode: ~130 us per layer over the fused bf16 op, against
~300 us with both operands typecast per call).

Prefill continues the sequence across calls (chunked prefill): the recurrent and conv state are carried from one
forward_prefill to the next until reset_state.

Kept separate from qwen36 so that Qwen3.8-only changes never touch the validated Qwen3.6 model: the class inherits
TPGatedDeltaNet and, for the duration of its own prefill / decode calls only, replaces the module-level
_softplus_add the qwen36 code calls.
"""
from contextlib import contextmanager

import ttnn
from models.demos.blackhole.qwen36.tt.gdn import tp as qwen36_gdn
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet


def softplus_add_fp32(a, bias):
    """softplus(a + bias) -> fp32 (a bf16, bias fp32)."""
    return ttnn.softplus(ttnn.add(a, bias, dtype=ttnn.float32), beta=1.0, threshold=20.0)


@contextmanager
def _fp32_g_gate():
    saved = qwen36_gdn._softplus_add
    qwen36_gdn._softplus_add = softplus_add_fp32
    try:
        yield
    finally:
        qwen36_gdn._softplus_add = saved


class Qwen38GatedDeltaNet(TPGatedDeltaNet):
    def __init__(self, mesh, args, tw, tt_ccl):
        super().__init__(mesh, args, tw, tt_ccl)
        dt_bias = self.tw["dt_bias"]
        self.tw["dt_bias"] = ttnn.typecast(dt_bias, ttnn.float32)
        ttnn.deallocate(dt_bias)
        # Chunked prefill: each forward_prefill continues from the recurrent and conv state the previous one left
        # (qwen36's cross-chunk carry); reset_state starts a new sequence from zeros.
        self._stable_state = True

    def forward_prefill(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill(*args, **kwargs)

    def forward_prefill_batched(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill_batched(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_decode(*args, **kwargs)
