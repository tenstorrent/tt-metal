# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C1 of the SP4 prefill build (b2-gdn, B6-PREFILL-BUILD1): the GDN prefill core of ONE head shard on ONE chip, stock ops only.

Per chunk of T tokens (any T; padded to a multiple of 32 inside) of one user, the chip holding all T tokens of its head slice:

  x [T, 2048] bf16 -> in-projection (the decode ``gdn_in`` file, bf8, interleaved prefill copy, auto matmul config) -> [T, 3136] = [q|k|v | z | a | b]
  ``qkv_causal_conv1d_silu``  4-tap causal conv + SiLU + split, halo = the previous chunk's last three RAW qkv rows (= the decode ring)
  gates: beta = sigmoid(b), g = neg_exp_A * softplus(a + dt_bias) (fp32; zero on the pad rows so a pad token is an identity step)
  ``chunk_gated_delta_rule`` flat token-major form (raw q/k, L2 norm and scale in the kernel, GQA by key head), initial_state = the carried fp32
      state [1, 8, K, V], head-major output [8, T, V]
  ``sigmoid_gated_rms_norm`` (z read in place from the projection) -> [T, 1024] -> out-projection (``gdn_out``, bf8) -> the shard's PARTIAL [T, 2048]

Carried between chunks (``Carry``): the fp32 state and the 3-row raw halo.  ``hand_off`` writes them in the DECODE layout of ``GdnShard``
(head-major P3 state lane, ring slots ``t % 4`` of the last three tokens) so that decode continues at position ``pos`` with phase ``pos % 4``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm

DRAM = ttnn.DRAM_MEMORY_CONFIG
TILE = 32
CHUNK = 32  # the scan's chunk size (the only one the flat form accepts)
PROJ_N = 3136  # [q|k|v 2048 | z 1024 | a tile | b tile], the decode gdn_in width
Z_COL, A_COL, B_COL = D.QKV_WIDTH, D.QKV_WIDTH + D.VALUE_WIDTH, D.QKV_WIDTH + D.VALUE_WIDTH + TILE
HALO = D.CONV_KERNEL - 1


@dataclass
class Carry:
    """What a chunk hands to the next: ``state`` [1, 8, 128, 128] fp32 TILE (initial_state of the scan) and ``history`` [1, 3, 2048] bf16
    ROW_MAJOR (the last three raw qkv rows, oldest first)."""

    state: object
    history: object


def _scan_constants(mesh):
    c = CHUNK
    ii, jj = torch.arange(c).unsqueeze(1), torch.arange(c).unsqueeze(0)
    lo_i, lo_j = ii < c // 2, jj < c // 2
    masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], dim=1)
    return [
        ttnn.from_torch(
            t.reshape(1, 1, *t.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM
        )
        for t in (torch.eye(c), torch.tril(torch.ones(c, c)), torch.ones(c, c), masks)
    ]


class GdnPrefill:
    """One GDN head shard of one layer (``unit`` = converter files of the layer, ``chip`` = the shard) as a prefill core on one chip."""

    def __init__(self, mesh, unit, chip: int, g_offset: float | None = None):
        self.mesh = mesh
        # compensation of the scan op's TF32 truncation of the carried state (RESULT.md "prefill state gain"): g += g_offset per token before the
        # op; default QWEN4_GDN_PREFILL_G_OFFSET (0 = off, the op unchanged).  UNMEASURED on a device.
        self.g_offset = float(os.environ.get("QWEN4_GDN_PREFILL_G_OFFSET", "0")) if g_offset is None else g_offset
        up = lambda t, dtype, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(  # noqa: E731
            t.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=DRAM
        )
        w_in, w_out = unit.host("gdn_in", chip), unit.host("gdn_out", chip)
        # the decode files re-used as interleaved DRAM weights: the same bf8 bytes as the decode matmuls
        self.w_in = ttnn.to_device(ttnn.reshape(w_in, (D.HIDDEN, PROJ_N)), mesh, memory_config=DRAM)
        self.w_out = ttnn.to_device(ttnn.reshape(w_out, (D.VALUE_WIDTH, D.HIDDEN)), mesh, memory_config=DRAM)
        taps = unit.torch("gdn_conv_taps", chip).bfloat16().reshape(4, D.QKV_WIDTH)
        self.taps = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16) for i in range(4)]
        self.dt_bias = up(unit.torch("gdn_dt_bias", chip).float().reshape(1, 1, -1), ttnn.float32)
        self.neg_exp_a = up(unit.torch("gdn_neg_exp_A", chip).float().reshape(1, 1, -1), ttnn.float32)
        self.norm = up(unit.torch("gdn_norm", chip).bfloat16().reshape(-1), ttnn.bfloat16)
        self.consts = _scan_constants(mesh)
        self.actual_start = ttnn.from_torch(
            torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
            memory_config=DRAM,
        )  # fmt: skip
        fid = dm.dense_math_fidelity_name(DTYPES["bf8"])
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )  # fmt: skip
        self.conv_pc = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=256)
        self.eps = D.RMS_EPS

    # ---------------------------------------------------------------------------------------------------------------------------------
    def new_carry(self) -> Carry:
        """Zero state and zero halo = a fresh sequence (the decode state / ring at position 0)."""
        mesh = self.mesh
        state = ttnn.from_torch(
            torch.zeros(1, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=DRAM,
        )  # fmt: skip
        return Carry(state, self.upload_history(torch.zeros(HALO, D.QKV_WIDTH, dtype=torch.bfloat16)))

    def reset_carry(self, carry: Carry) -> None:
        """D-628: zero ``carry`` IN PLACE (the addresses stay); the zero template is made at the first call (pooled carries: before the first decode capture)."""
        z = getattr(self, "_zero_carry", None)
        if z is None:
            z = self._zero_carry = self.new_carry()
        ttnn.copy(z.state, carry.state)
        ttnn.copy(z.history, carry.history)

    def upload_history(self, rows: torch.Tensor):
        return ttnn.from_torch(
            rows.reshape(1, HALO, D.QKV_WIDTH).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=DRAM,
        )  # fmt: skip

    def gates(self, proj, t_valid: int):
        """(g, beta) [1, Tp, 8] fp32 TILE from the projection's a / b tiles; zero on the rows >= ``t_valid`` (identity steps)."""
        tp = proj.shape[1]
        a = ttnn.typecast(ttnn.slice(proj, [0, 0, A_COL], [1, tp, A_COL + D.HEADS]), ttnn.float32)
        b = ttnn.typecast(ttnn.slice(proj, [0, 0, B_COL], [1, tp, B_COL + D.HEADS]), ttnn.float32)
        beta = ttnn.sigmoid(b)
        g = ttnn.mul(
            self.neg_exp_a, ttnn.add(a, self.dt_bias),
            input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)],
        )  # fmt: skip
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        if self.g_offset:
            g = ttnn.add(g, self.g_offset)
        if t_valid != tp:
            valid = torch.zeros(1, tp, 1)
            valid[:, :t_valid] = 1.0
            mask = ttnn.from_torch(
                valid, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=DRAM
            )
            g, beta = ttnn.mul(g, mask), ttnn.mul(beta, mask)
            ttnn.deallocate(mask)
        return g, beta

    def chunk(self, x, carry: Carry, t_valid: int | None = None, profile: dict | None = None):
        """One chunk.  ``x`` [1, Tp, 2048] bf16 TILE (rows >= ``t_valid`` are padding, zero), Tp a multiple of 32.  Returns the shard's partial
        output [1, Tp, 2048] bf16 (rows >= t_valid meaningless) and updates ``carry`` IN PLACE (state and history buffers keep their addresses).
        ``profile`` (a dict) collects the wall ms of each phase, synchronising after every one (eager timing only)."""
        clock = [time.perf_counter()]

        def lap(name):
            if profile is not None:
                ttnn.synchronize_device(self.mesh)
                now = time.perf_counter()
                profile[name] = profile.get(name, 0.0) + (now - clock[0]) * 1e3
                clock[0] = now

        tp = x.shape[1]
        t_valid = tp if t_valid is None else t_valid
        if tp % CHUNK or not 1 <= t_valid <= tp:
            raise ValueError(
                f"chunk rows must be a multiple of {CHUNK} with 1 <= t_valid <= {tp}, got {tp} / {t_valid}"
            )
        proj = ttnn.linear(
            x, self.w_in, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, memory_config=DRAM
        )  # [1, Tp, 3136]
        lap("in_proj")
        q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
            proj, carry.history, *self.taps, D.QK_WIDTH, D.QK_WIDTH, D.VALUE_WIDTH,
            program_config=self.conv_pc, actual_start=self.actual_start, predecessor_carry=carry.history,
        )  # fmt: skip
        lap("conv")
        # the next halo: the last three RAW qkv rows of the valid tokens (the decode ring holds raw rows)
        tail_begin = t_valid - HALO
        if tail_begin >= 0:
            # an unaligned row slice of the whole [T, 3136] tile tensor costs O(T): cut the (at most two) tile rows around the tail first
            lo = tail_begin // TILE * TILE
            blk = ttnn.slice(proj, [0, lo, 0], [1, min(tp, lo + 2 * TILE), D.QKV_WIDTH])
            raw = ttnn.slice(blk, [0, tail_begin - lo, 0], [1, t_valid - lo, D.QKV_WIDTH])
            ttnn.deallocate(blk)
            raw = ttnn.to_layout(raw, ttnn.ROW_MAJOR_LAYOUT)
        else:  # fewer than three valid tokens: part of the old halo survives
            old = ttnn.slice(carry.history, [0, t_valid, 0], [1, HALO, D.QKV_WIDTH])
            new = ttnn.to_layout(ttnn.slice(proj, [0, 0, 0], [1, t_valid, D.QKV_WIDTH]), ttnn.ROW_MAJOR_LAYOUT)
            raw = ttnn.concat([old, new], dim=1)
        ttnn.copy(raw, carry.history)
        ttnn.deallocate(raw)
        lap("halo")
        g, beta = self.gates(proj, t_valid)
        lap("gates")
        o, final = ttnn.transformer.chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=carry.state, output_final_state=True, output_head_major=True,
            chunk_size=CHUNK, eye=self.consts[0], tril=self.consts[1], ones=self.consts[2], masks=self.consts[3],
            num_key_heads=D.QK_HEADS,
        )  # fmt: skip
        for t in (q, k, v, g, beta):
            ttnn.deallocate(t)
        ttnn.copy(final, carry.state)
        ttnn.deallocate(final)
        lap("scan")
        gated = ttnn.experimental.kda.sigmoid_gated_rms_norm(
            o, proj, self.norm, D.HEADS, epsilon=self.eps, output_dtype=ttnn.bfloat16, gate_column_offset=Z_COL
        )
        ttnn.deallocate(o)
        ttnn.deallocate(proj)
        lap("norm")
        out = ttnn.linear(gated, self.w_out, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, memory_config=DRAM)
        ttnn.deallocate(gated)
        lap("out_proj")
        return out

    # ---------------------------------------------------------------------------------------------------------------------------------
    def write_lane(self, new, state_dev, rows: int, lane: int):
        """Device-side: lane ``lane`` of the decode state ``state_dev`` ([8, rows, 128, 128] fp32, DRAM height-sharded) := ``new`` [1, 8, 128, 128];
        the other lanes keep their values (read back interleaved, concat, copy into the sharded buffer; a sharded buffer takes no slice_write).
        """
        h, d = D.HEADS, D.HEAD_DIM
        parts = []
        if rows > 1:
            full = ttnn.to_memory_config(state_dev, DRAM)
            if lane:
                parts.append(ttnn.slice(full, [0, 0, 0, 0], [h, lane, d, d]))
        parts.append(ttnn.reshape(new, [h, 1, d, d]))
        if rows > 1 and lane + 1 < rows:
            parts.append(ttnn.slice(full, [0, lane + 1, 0, 0], [h, rows, d, d]))
        cat = ttnn.concat(parts, dim=1) if len(parts) > 1 else parts[0]
        ttnn.copy(ttnn.to_memory_config(cat, state_dev.memory_config()), state_dev)

    def hand_off(self, carry: Carry, shard, lane: int, pos: int):
        """Write the carry in the decode layout of ``shard`` (a ``GdnShard``) for ``lane``: the fp32 state into the head-major state's lane, the
        three halo rows into the ring slots ``t % 4`` of the tokens ``pos - 3 .. pos - 1`` (decode continues at position ``pos``, phase ``pos % 4``).
        """
        rows = shard.rows
        self.write_lane(carry.state, shard.state, rows, lane)
        hist = ttnn.to_torch(carry.history).reshape(HALO, D.QKV_WIDTH).bfloat16()
        for j in range(HALO):
            token = (
                pos - HALO + j
            )  # a negative token (pos < 3) is the zero row of a fresh sequence: python's % gives its slot too
            slot = shard.ring[token % 4]
            cur = ttnn.to_torch(slot).reshape(-1, D.QKV_WIDTH)[:rows].bfloat16().clone()
            cur[lane] = hist[j]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(cur.reshape(1, 1, rows, D.QKV_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot,
            )
