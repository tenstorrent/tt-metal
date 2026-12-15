# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_HC_ABSORB`` for a stage's layer loop (D-162: ported into the MTP V2 round).

The HC write of sub-block n is folded into the HC read of sub-block n + 1 (``layer.hc_read_absorbed``: one program instead of two, bit-identical to write + read).  The write stays a program
wherever the residual is consumed by something else: ``flush`` (PLE injection, the stage end, the head).  ``absorb=False`` makes ``read`` / ``write`` the plain ``hc_read`` / ``hc_write``
calls in today's order.  The plain decode keeps its own copy of this logic (``Qwen4Model._stage_body``).
"""
from __future__ import annotations

from . import hc_taps


class HcChain:
    def __init__(self, absorb: bool):
        self.absorb = absorb
        self.taps = (
            hc_taps.active()
        )  # K-G (D-715): None unless ``hc_taps.install`` ran (QWEN4_DFL_TAPS=1); then the 5 tap layers' reads also ``ttnn.copy`` their block into the persistent TAPS slots
        self.pend = None  # (layer, which, reduced, coef): a write deferred into the next read; the R of the next read is the residual BEFORE it
        self.priv = None  # the R the last absorbed read returned: private to this chain, so only THAT object may be overwritten in place by the next absorbed read (R in L1)

    def read(self, layer, which, R):
        """-> block, coef, R (the residual the read saw: R' when a write was absorbed)."""
        if self.pend is None:
            block, coef = layer.hc_read(which, R)
            out = (block, coef, R)
        else:
            _, _, reduced, coef_prev = self.pend
            out = layer.hc_read_absorbed(which, R, reduced, coef_prev, **({"inplace": True} if R is self.priv else {}))
            self.pend, self.priv = None, out[2]
        if self.taps is not None:
            self.taps.record(layer, which, out[0], out[2])  # before the mixer sees the block
        return out

    def write(self, layer, which, reduced, R, coef):
        """-> R (unchanged while the write is deferred)."""
        if self.absorb:
            self.pend = (layer, which, reduced, coef)
            return R
        return layer.hc_write(which, reduced, R, coef)

    def flush(self, R):
        """A pending write must be a program before anything else touches the residual."""
        pend, self.pend, self.priv = self.pend, None, None
        return R if pend is None else pend[0].hc_write(pend[1], pend[2], R, pend[3])
