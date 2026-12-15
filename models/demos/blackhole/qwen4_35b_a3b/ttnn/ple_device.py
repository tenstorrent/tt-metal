# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD part C: the PLE (per-layer embedding) device block, option A of b2-ple/RESULT.md s4: every chip computes the whole
block on its replicated residual (no CCL), stock ttnn ops (pass P0).

Oracle: ``tt/ple.py::Ple.forward`` (HF ``Qwen4MoeTextPLELayer``).  Host side: ``ttnn/ple_host.py`` (n-gram hash + table rows ->
persistent ``[32, 2048]`` bf16 staging, uploaded once per step into the persistent ``ple_rows`` device tensor, outside the trace).

Per step (B = 32 users = one tile row; streams s = 0..3 stack on dim 1 exactly like the residual ``[1,4,32,2048]``, whose tiles
are the tiles of ``[1,1,32,8192]``, so the 4-stream <-> flat views are free):
    kv    = E @ [Wk ; Wv]^T                         one DRAM-sharded matmul [2048 -> 8192 + 2048]
    key   = ZRMS(kv[:, :8192]) * (1 + w_key)        per stream group of 2048 (fp32 gamma, bf16 activations)
    query = ZRMS(h) * (1 + w_query)
    g     = sum(key * query) / sqrt(2048);  g = sign(g) sqrt(max(|g|, 1e-6));  coef = sigmoid(g)        [1,4,32,1]
    gv    = value * coef                            [1,4,32,2048]
    x     = ZRMS(gv) * (1 + w_conv)                 normalized conv input
    c     = silu(sum_j tap_j * x_{t - (3 - j) * 3})   taps at the state slots 0, 3, 6 and the current x
    delta = gv + c;  h' = h + delta;  state <- last 9 normalized rows (shift by one slot)
The conv state is ``[9, 4, 32, 2048]`` bf16 TILE (slot s = x_{t-9+s}); a user joins with ``reset_lanes`` (zero that lane's 9 rows).
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import BRANCHES, CFG, HIDDEN, RESIDUAL_SHAPE, ROWS

KEY_WIDTH = BRANCHES * HIDDEN  # 8192
KV_WIDTH = KEY_WIDTH + HIDDEN  # key | value = 10240 (320 tiles, 40 per DRAM bank)
CONV_TAPS = CFG.ple_conv_kernel  # 4
DILATION = CFG.ple_conv_dilation  # 3
STATE_SLOTS = (CONV_TAPS - 1) * DILATION  # 9
STATE_SHAPE = (STATE_SLOTS, BRANCHES, ROWS, HIDDEN)
EPS = CFG.rms_norm_eps
GATE_SCALE = 1.0 / math.sqrt(HIDDEN)
MIN_GATE = 1e-6
# state slots read as taps 0..2 (tap j reads x[t - (K-1-j) * dilation] = slot j * dilation); tap 3 is the current x
TAP_SLOTS = tuple(j * DILATION for j in range(CONV_TAPS - 1))


def _free(*ts):
    for t in ts:
        if t is not None:
            ttnn.deallocate(t)


class PleDevice:
    """Resident weights/state + the P0 chain for one chip (device = 1x1 mesh).

    ``weights``: ``tt/ple.py::PleWeights`` (checkpoint layout, bf16 or fp32 tensors).  ``wdtype``: matmul weight format (bf16 |
    bf8 | bf4).  ``act_dtype``: dtype of the elementwise chain (bf16)."""

    def __init__(
        self,
        device,
        weights,
        *,
        wdtype: str = "bf16",
        readers: int = 3,
        mid=ttnn.DRAM_MEMORY_CONFIG,
        ring: bool = False,
        lean: bool = False,
    ):
        # lean (P1 algebra, PCC-level equal to the oracle): 1/sqrt(2048) folded into (1 + w_key) in fp32, sign(g) sqrt(max(|g|, eps)) =
        # g * rsqrt(max(|g|, eps)) (differs only for |g| < 1e-6, where both gates are ~1e-3 -> sigmoid ~ 0.5), silu fused into the add
        self.dev, self.wdtype, self.mid, self.ring, self.lean = device, wdtype, mid, ring, lean
        w = weights
        if (w.hidden_size, w.branches, w.conv_kernel, w.conv_dilation) != (HIDDEN, BRANCHES, CONV_TAPS, DILATION):
            raise ValueError("PLE weights do not match the config geometry")
        dt = DTYPES[wdtype]
        fid = dm.dense_math_fidelity_name(dt)
        self.ckc_w = self._ckc(getattr(ttnn.MathFidelity, fid))
        self.ckc = self._ckc(ttnn.MathFidelity.HiFi4)
        wkv = torch.cat([w.key.float(), w.value.float()], dim=0).t().contiguous()  # [2048, 10240]
        self.w_kv = ttnn.from_torch(
            wkv.reshape(1, 1, HIDDEN, KV_WIDTH),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dm.dram_sharded_weight_memory_config(device, HIDDEN, KV_WIDTH),
        )
        self.act_mc, pc = dm.dram_sharded_matmul_configs(device, HIDDEN, KV_WIDTH, num_cores=32)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=pc.in0_block_w,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=readers,
            use_multicore_pipeline=True,
        )

        def gamma(vec):  # (1 + w) in fp32 (not pre-rounded to bf16), [1,4,1,2048]
            return ttnn.from_torch(
                (1.0 + vec.float()).reshape(1, BRANCHES, 1, HIDDEN),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.g_key, self.g_query, self.g_conv = gamma(w.norm_key), gamma(w.norm_query), gamma(w.norm_conv)
        if lean:
            _free(self.g_key)
            self.g_key = gamma((1.0 + w.norm_key.float()) * GATE_SCALE - 1.0)  # (1 + w) / sqrt(2048)
        taps = w.conv.float().reshape(KEY_WIDTH, CONV_TAPS)  # [channel, tap], channel = stream * 2048 + h
        self.taps = [
            ttnn.from_torch(
                taps[:, j].reshape(1, BRANCHES, 1, HIDDEN).contiguous(),
                dtype=ttnn.bfloat16,  # the checkpoint's conv weights are bf16 already: exact (addcmul needs one dtype)
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for j in range(CONV_TAPS)
        ]
        # shift mode (P0): one [9,4,32,2048] tensor shifted by one slot per step.  ring mode (P1): 9 persistent [1,4,32,2048]
        # slots, x_tau lives in slot tau mod 9, so a step reads 3 slots, writes 1 and needs the STATIC phase t mod 9
        # (the caller keeps 9 trace variants, one per phase, or runs eagerly).
        self.slots = [self._zeros((1, BRANCHES, ROWS, HIDDEN)) for _ in range(STATE_SLOTS)] if ring else None
        self.state = None if ring else self.zero_state()
        self.lane_hook = (
            None  # WP2b: per-lane tap gather / stashed write (``mtp_v2.PleLaneRing``) instead of the static phase
        )

    def _zeros(self, shape):
        return ttnn.from_torch(
            torch.zeros(shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def alloc_rows(self):
        """Persistent device buffer for the host rows in the matmul's activation layout (TILE bf16, L1 width-sharded over 32
        cores): ``copy_host_to_device_tensor(host_rows(staging), buf)`` replaces the tilize + interleaved_to_sharded programs.
        """
        return ttnn.from_torch(
            torch.zeros(1, 1, ROWS, HIDDEN),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev,
            memory_config=self.act_mc,
        )

    def host_rows(self, staging: torch.Tensor):
        return ttnn.from_torch(
            staging.reshape(1, 1, ROWS, HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=self.act_mc
        )

    def _ckc(self, fidelity):
        return ttnn.init_device_compute_kernel_config(
            self.dev.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def zero_state(self):
        return ttnn.from_torch(
            torch.zeros(STATE_SHAPE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def reset_lanes(self, keep: torch.Tensor):
        """``keep`` bool/0-1 ``[32]``: lanes with 0 get their 9 conv-state rows zeroed (a user (re)joins). Outside the trace."""
        mask = ttnn.from_torch(
            keep.float().reshape(1, 1, ROWS, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for st in self.slots if self.ring else (self.state,):
            out = ttnn.multiply(st, mask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(out, st)
            _free(out)
        _free(mask)

    # ---------------------------------------------------------------------------------------------------------------
    def _zrms(self, x4, gamma):
        """x [1,4,32,2048] -> rms_norm(x) * gamma (fp32 gamma broadcast over the 32 rows), bf16."""
        n = ttnn.rms_norm(x4, epsilon=EPS, memory_config=self.mid, compute_kernel_config=self.ckc)
        out = ttnn.multiply(n, gamma, dtype=ttnn.bfloat16, memory_config=self.mid)
        _free(n)
        return out

    def step(self, ple_rows, h, *, upto: int | None = None, phase: int | None = None):
        """``ple_rows`` ``[1,1,32,2048]`` bf16 ROW_MAJOR or TILE (the host staging uploaded), ``h`` ``[1,4,32,2048]`` bf16 TILE.
        Returns ``(h_new, delta)`` and advances ``self.state`` (an address-stable in-place copy). ``upto`` stops after that stage
        and returns ``(tensor, None)`` (prefix timing; the state is not advanced).  ``phase`` = t mod 9, required in ring mode.
        """
        mid = self.mid
        if self.ring and phase is None and self.lane_hook is None:
            raise ValueError("ring mode needs the static phase (step counter mod 9)")
        n = 0

        def stop():  # returns True when the prefix ends here
            nonlocal n
            n += 1
            return upto == n

        if ple_rows.is_sharded():  # alloc_rows() buffer: already TILE in the matmul's activation layout
            x = ple_rows
        else:
            e = ple_rows if ple_rows.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(ple_rows, ttnn.TILE_LAYOUT)
            x = ttnn.to_memory_config(e, self.act_mc)
            if e is not ple_rows:
                _free(e)
        if stop():
            return (None if x is ple_rows else x), None  # (never hand the caller the persistent rows buffer)
        kv_s = ttnn.linear(  # [1,1,32,10240]
            x,
            self.w_kv,
            program_config=self.pc,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc_w,
        )
        if x is not ple_rows:
            _free(x)
        if stop():
            return kv_s, None
        kv = ttnn.to_memory_config(kv_s, mid)
        _free(kv_s)
        key = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, ROWS, KEY_WIDTH), memory_config=mid)
        value = ttnn.slice(kv, (0, 0, 0, KEY_WIDTH), (1, 1, ROWS, KV_WIDTH), memory_config=mid)
        _free(kv)
        if stop():
            return value, key
        key4 = ttnn.experimental.view(key, RESIDUAL_SHAPE)
        key_n = self._zrms(key4, self.g_key)
        _free(key)
        if stop():
            return key_n, value
        query_n = self._zrms(h, self.g_query)
        if stop():
            return query_n, (key_n, value)
        prod = ttnn.multiply(key_n, query_n, memory_config=mid)
        _free(key_n, query_n)
        g = ttnn.sum(prod, dim=-1, keepdim=True, memory_config=mid, compute_kernel_config=self.ckc)  # [1,4,32,1]
        _free(prod)
        if not self.lean:
            g = ttnn.multiply(g, GATE_SCALE, memory_config=mid)
        if stop():
            return g, value
        if self.lean:  # g * rsqrt(max(|g|, eps)) -> sigmoid
            inv = ttnn.rsqrt(
                ttnn.clamp(ttnn.abs(g, memory_config=mid), min=MIN_GATE, memory_config=mid), memory_config=mid
            )
            signed = ttnn.multiply(g, inv, memory_config=mid)
            _free(inv)
        else:  # sign(g) * sqrt(max(|g|, 1e-6)) -> sigmoid
            mag = ttnn.sqrt(
                ttnn.clamp(ttnn.abs(g, memory_config=mid), min=MIN_GATE, memory_config=mid), memory_config=mid
            )
            signed = ttnn.multiply(mag, ttnn.sign(g, memory_config=mid), memory_config=mid)
            _free(mag)
        coef = ttnn.sigmoid(signed, memory_config=mid)
        _free(g, signed)
        if stop():
            return coef, value
        gv = ttnn.multiply(
            value, coef, dtype=ttnn.bfloat16, memory_config=mid
        )  # [1,1,32,2048] x [1,4,32,1] -> [1,4,32,2048]
        _free(value, coef)
        if stop():
            return gv, None
        xn = self._zrms(gv, self.g_conv)
        if stop():
            return xn, gv
        # dilated causal depthwise conv over the state slots 0, 3, 6 and the current x, then silu
        if self.ring and getattr(
            self.lane_hook, "wants_xn", False
        ):  # D-732 batched pass: the same-round taps are rows of THIS xn
            self.lane_hook.xn = xn
        acc = ttnn.multiply(xn, self.taps[CONV_TAPS - 1], memory_config=mid)
        if self.ring:  # x_{t-9}, x_{t-6}, x_{t-3} live in the slots p, p+3, p+6 (mod 9); one addcmul per tap, no slices
            for j in range(CONV_TAPS - 1):
                src = self.lane_hook.tap(j) if self.lane_hook else self.slots[(phase + DILATION * j) % STATE_SLOTS]
                nxt = ttnn.addcmul(acc, src, self.taps[j], memory_config=mid)
                _free(acc)
                acc = nxt
        else:
            for j, slot in enumerate(TAP_SLOTS):
                tap_in = ttnn.slice(self.state, (slot, 0, 0, 0), (slot + 1, BRANCHES, ROWS, HIDDEN), memory_config=mid)
                term = ttnn.multiply(tap_in, self.taps[j], memory_config=mid)
                nxt = ttnn.add(acc, term, memory_config=mid)
                _free(tap_in, term, acc)
                acc = nxt
        if stop():
            return acc, (xn, gv)
        if self.lean:  # silu fused into the add: delta = gv + silu(acc)
            delta = ttnn.add(
                gv,
                acc,
                input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)],
                dtype=ttnn.bfloat16,
                memory_config=mid,
            )
            _free(acc, gv)
        else:
            c = ttnn.silu(acc, memory_config=mid)
            _free(acc)
            delta = ttnn.add(gv, c, dtype=ttnn.bfloat16, memory_config=mid)
            _free(c, gv)
        h_new = ttnn.add(h, delta, memory_config=mid)
        if stop():
            return h_new, (delta, xn)
        if self.ring:  # x_t overwrites x_{t-9} in slot p (read above): one in-place copy
            if self.lane_hook:
                self.lane_hook.stash(xn)
            else:
                ttnn.copy(xn, self.slots[phase % STATE_SLOTS])
            _free(xn)
            return h_new, delta
        # state <- slots 1..8 + the current normalized row (shift by one slot), in place (address stable under trace replay)
        tail = ttnn.slice(self.state, (1, 0, 0, 0), (STATE_SLOTS, BRANCHES, ROWS, HIDDEN), memory_config=mid)
        shifted = ttnn.concat([tail, xn], dim=0, memory_config=mid)
        ttnn.copy(shifted, self.state)
        _free(tail, shifted, xn)
        return h_new, delta

    def deallocate(self):
        _free(self.w_kv, self.g_key, self.g_query, self.g_conv, *self.taps, *(self.slots or [self.state]))


STAGES = {
    1: "to_layout + act shard",
    2: "kv matmul",
    3: "to_mem + 2 slices",
    4: "key rms_norm * gamma (view, 2 ops)",
    5: "query rms_norm * gamma (2 ops)",
    6: "key*query, sum, scale",
    7: "gate: abs, clamp, sqrt, sign, mul, sigmoid",
    8: "gv = value * coef",
    9: "conv-input rms_norm * gamma (2 ops)",
    10: "conv: 4 taps (3 slices, 4 mul, 3 add)",
    11: "silu, delta = gv + c, h + delta",
    12: "state shift (slice, concat, copy)",
}
