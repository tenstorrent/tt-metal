# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: the PLE device block for M tokens of ONE user (prefill), stock ttnn ops, plus the hand-off into the decode PLE ring.

Same maths as ``ttnn/ple_device.py::PleDevice`` (lean form: 1/sqrt(2048) folded into the key gamma, gate = g * rsqrt(max(|g|, 1e-6)), silu
fused into the add), but on ``[1,4,M,2048]`` tensors instead of one 32-user tile row:

    x4    = rows repeated over the 4 streams        rows = host n-gram table rows [1,1,M,2048] (``ple_rows.lookup_rows``)
    key   = ZRMS(x4 @ Wk[s])  (batched, one [2048,2048] per stream)      value = rows @ Wv
    query = ZRMS(h);  g = sum(key * query);  coef = sigmoid(g * rsqrt(max(|g|, 1e-6)))        [1,4,M,1]
    gv    = value * coef;   xn = ZRMS(gv)
    conv over TIME (dilation 3, 4 taps, causal): acc[t] = tap3 * xn[t] + tap2 * xn[t-3] + tap1 * xn[t-6] + tap0 * xn[t-9]
    delta = gv + silu(acc);   h' = h + delta

The conv needs the 9 previous normalized rows: ``state`` ``[1,4,9,2048]`` bf16 ROW_MAJOR in (zeros = a new user), the last 9 rows out.  Under SP4
the token shard of chip c needs the previous shard's last 9 ``xn`` rows (or h and rows of those 9 tokens): a 147 KB all-gather, once per chunk
(the PLE sits in ONE layer, ``cfg.ple_layers[0]``): ``halo`` hook in the driver.

Hand-off: the decode PLE ring is 9 slots ``[1,4,32,2048]`` where x_tau lives in slot ``tau mod 9`` and lane u = row u of the tile
(``PleDevice(ring=True)``).  ``handoff_lane`` writes the user's last 9 normalized rows into lane u of the 9 slots, phase-aligned to the prompt length.
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_device import (
    BRANCHES,
    CONV_TAPS,
    DILATION,
    EPS,
    HIDDEN,
    KEY_WIDTH,
    MIN_GATE,
    STATE_SLOTS,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG


def _free(*ts):
    for t in ts:
        if t is not None:
            ttnn.deallocate(t)


class PlePrefill:
    """Resident per-stream weights of the PLE layer on one chip; ``weights`` = ``tt/ple.py::PleWeights`` (checkpoint layout)."""

    def __init__(self, mesh, weights, *, wdtype=ttnn.bfloat16):
        w = weights
        if (w.hidden_size, w.branches, w.conv_kernel, w.conv_dilation) != (HIDDEN, BRANCHES, CONV_TAPS, DILATION):
            raise ValueError("PLE weights do not match the config geometry")
        self.mesh = mesh
        rep = dict(device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        wk = w.key.float().t().reshape(HIDDEN, BRANCHES, HIDDEN).permute(1, 0, 2).contiguous()  # [stream, in, out]
        self.wk = ttnn.from_torch(wk.reshape(1, BRANCHES, HIDDEN, HIDDEN), dtype=wdtype, **rep)
        self.wv = ttnn.from_torch(w.value.float().t().contiguous().reshape(1, 1, HIDDEN, HIDDEN), dtype=wdtype, **rep)

        def gamma(vec):  # fp32 [1,4,1,2048]
            return ttnn.from_torch(vec.float().reshape(1, BRANCHES, 1, HIDDEN), dtype=ttnn.float32, **rep)

        self.g_key = gamma((1.0 + w.norm_key.float()) / math.sqrt(HIDDEN))  # (1 + w) / sqrt(2048)
        self.g_query, self.g_conv = gamma(1.0 + w.norm_query.float()), gamma(1.0 + w.norm_conv.float())
        taps = w.conv.float().reshape(KEY_WIDTH, CONV_TAPS)
        self.taps = [
            ttnn.from_torch(taps[:, j].reshape(1, BRANCHES, 1, HIDDEN).contiguous(), dtype=ttnn.bfloat16, **rep)
            for j in range(CONV_TAPS)
        ]
        fid = ttnn.MathFidelity.HiFi4 if wdtype == ttnn.bfloat16 else ttnn.MathFidelity.HiFi2
        mk = lambda f: ttnn.init_device_compute_kernel_config(  # noqa: E731
            mesh.arch(), math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.ckc_w, self.ckc = mk(fid), mk(ttnn.MathFidelity.HiFi4)

    def zero_state(self):
        """A new user's conv history: 9 zero rows per stream, ROW_MAJOR ``[1,4,9,2048]``."""
        return ttnn.from_torch(
            torch.zeros(1, BRANCHES, STATE_SLOTS, HIDDEN),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
        )

    def _zrms(self, x, gamma):
        n = ttnn.rms_norm(x, epsilon=EPS, memory_config=DRAM, compute_kernel_config=self.ckc)
        out = ttnn.multiply(n, gamma, dtype=ttnn.bfloat16, memory_config=DRAM)
        _free(n)
        return out

    def pre(self, rows, h):
        """Everything before the conv: ``rows`` [1,1,M,2048] TILE, ``h`` [1,4,M,2048] TILE -> (gv, Xn): gv [1,4,M,2048] (the value gated by the
        key-query coefficient) and the normalized rows ``xn`` (TILE and ROW_MAJOR forms), the conv input."""
        x4 = ttnn.repeat(rows, ttnn.Shape((1, BRANCHES, 1, 1)), memory_config=DRAM)
        key = ttnn.matmul(x4, self.wk, dtype=ttnn.bfloat16, memory_config=DRAM, compute_kernel_config=self.ckc_w)
        _free(x4)
        value = ttnn.matmul(rows, self.wv, dtype=ttnn.bfloat16, memory_config=DRAM, compute_kernel_config=self.ckc_w)
        key_n = self._zrms(key, self.g_key)
        _free(key)
        query_n = self._zrms(h, self.g_query)
        prod = ttnn.multiply(key_n, query_n, memory_config=DRAM)
        _free(key_n, query_n)
        g = ttnn.sum(prod, dim=-1, keepdim=True, memory_config=DRAM, compute_kernel_config=self.ckc)  # [1,4,M,1]
        _free(prod)
        inv = ttnn.rsqrt(
            ttnn.clamp(ttnn.abs(g, memory_config=DRAM), min=MIN_GATE, memory_config=DRAM), memory_config=DRAM
        )
        signed = ttnn.multiply(g, inv, memory_config=DRAM)
        coef = ttnn.sigmoid(signed, memory_config=DRAM)
        _free(g, inv, signed)
        gv = ttnn.multiply(value, coef, dtype=ttnn.bfloat16, memory_config=DRAM)  # [1,1,M,2048] x [1,4,M,1]
        _free(value, coef)
        xn = self._zrms(gv, self.g_conv)
        xn_rm = ttnn.to_layout(xn, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        return gv, Xn(xn, xn_rm)

    def post(self, gv, xn, h, state):
        """The dilated causal depthwise conv over TIME with ``state`` (the 9 normalized rows before this block's first row, [1,4,9,2048] RM) +
        residual update.  Returns (h_new, ext [1,4,9+M,2048] RM = [state | xn])."""
        m = int(h.shape[2])
        ext = ttnn.concat([state, xn.rm], dim=2, memory_config=DRAM)  # [1,4,9+M,2048]
        acc = ttnn.multiply(xn.tile, self.taps[CONV_TAPS - 1], memory_config=DRAM)
        for j in range(CONV_TAPS - 1):  # tap j reads x[t - (3 - j) * 3] = ext rows [3j, 3j + M)
            sl = ttnn.slice(ext, (0, 0, DILATION * j, 0), (1, BRANCHES, DILATION * j + m, HIDDEN), memory_config=DRAM)
            slt = ttnn.to_layout(sl, ttnn.TILE_LAYOUT, memory_config=DRAM)
            nxt = ttnn.addcmul(acc, slt, self.taps[j], memory_config=DRAM)
            _free(sl, slt, acc)
            acc = nxt
        delta = ttnn.add(
            gv,
            acc,
            input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)],
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
        )
        _free(acc)
        h_new = ttnn.add(h, delta, memory_config=DRAM)
        _free(delta)
        return h_new, ext

    def tail(self, xn):
        """The last 9 normalized rows of this block (padded positions included), [1,4,9,2048] RM: the next block's conv state."""
        m = int(xn.rm.shape[2])
        return ttnn.slice(xn.rm, (0, 0, m - STATE_SLOTS, 0), (1, BRANCHES, m, HIDDEN), memory_config=DRAM)

    def forward(self, rows, h, state, n_valid: int | None = None):
        """``rows`` [1,1,M,2048] bf16 TILE (host rows), ``h`` [1,4,M,2048] bf16 TILE (residual entering the PLE layer), ``state`` the 9 previous
        normalized rows [1,4,9,2048] RM.  ``n_valid`` = real tokens when the chunk is
        padded (the pad rows come AFTER the valid ones, so they never reach a valid row's conv; only the exported tail must skip them).  Returns (h_new, tail [1,4,9,2048] RM = the last 9 normalized rows = the next chunk's ``state``).
        """
        m = int(h.shape[2])
        gv, xn = self.pre(rows, h)
        h_new, ext = self.post(gv, xn, h, state)
        _free(gv, xn.tile, xn.rm)
        nv = m if n_valid is None else n_valid
        tail = ttnn.slice(
            ext, (0, 0, nv, 0), (1, BRANCHES, nv + STATE_SLOTS, HIDDEN), memory_config=DRAM
        )  # ext row nv + i = valid row nv - 9 + i
        _free(ext)
        return h_new, tail


class Xn:
    """The normalized PLE rows in the two layouts the conv needs (TILE for the multiplies, ROW_MAJOR for the row-offset concat / slices)."""

    def __init__(self, tile, rm):
        self.tile, self.rm = tile, rm


def handoff_lane(slots, tail, lane: int, total_tokens: int, mesh):
    """Write a user's last 9 normalized conv rows ``tail`` [1,4,9,2048] RM into lane ``lane`` of the decode ring ``slots`` (9 tensors
    ``[1,4,32,2048]`` bf16 TILE = ``PleDevice(ring=True).slots``).  ``tail[s]`` is x_{N-9+s} (N = ``total_tokens`` consumed so far, this chunk
    included); the ring keeps x_tau in slot ``tau mod 9``, so tail row s goes to slot ``(N - 9 + s) mod 9`` and the decode step at t = N reads x_{N-9}
    from slot ``N mod 9`` (its ``phase``).  Other lanes are untouched."""
    sel = torch.zeros(1, 1, 32, 1)
    sel[0, 0, lane, 0] = 1.0
    keep = ttnn.from_torch(1.0 - sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
    onehot = ttnn.from_torch(sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
    for s in range(STATE_SLOTS):
        row = ttnn.slice(tail, (0, 0, s, 0), (1, BRANCHES, s + 1, HIDDEN), memory_config=DRAM)
        row_t = ttnn.to_layout(row, ttnn.TILE_LAYOUT, memory_config=DRAM)
        put = ttnn.multiply(
            onehot, row_t, memory_config=DRAM
        )  # [1,1,32,1] x [1,4,1,2048] -> row `lane` = the x row, others 0
        slot = slots[(total_tokens - STATE_SLOTS + s) % STATE_SLOTS]
        kept = ttnn.multiply(slot, keep, memory_config=DRAM)
        new = ttnn.add(kept, put, memory_config=DRAM)
        ttnn.copy(new, slot)
        _free(row, row_t, put, kept, new)
    _free(keep, onehot)


def handoff_lane_ring(ring, tail, lane: int, total_tokens: int, mesh):
    """``handoff_lane`` for a decode ring that is ONE tensor ``[9,4,32,2048]`` (``mtp_v2.PleLaneRing.ring``, slot t mod 9 = token t): the 9 slots are sliced out, ``handoff_lane``
    fills lane ``lane`` of them (other lanes keep their rows), and the stack is copied back in place."""
    slots = [
        ttnn.slice(ring, (s, 0, 0, 0), (s + 1, BRANCHES, int(ring.shape[2]), HIDDEN), memory_config=DRAM)
        for s in range(STATE_SLOTS)
    ]
    handoff_lane(slots, tail, lane, total_tokens, mesh)
    new = ttnn.concat(slots, dim=0, memory_config=DRAM)
    ttnn.copy(new, ring)
    _free(new, *slots)
