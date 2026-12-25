# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN fused gates as a ttnn.generic_op (kernels in ./kernels, paths absolute from __file__). One pass over x:

    beta = sigmoid(x @ W_b);  g = -exp(A_log) * softplus(x @ W_a + dt_bias);  xm = x * token_mask (optional)

x: [1, 1, N, hidden] bf16 or bfp8_b TILE (N = B*S, S % 32 == 0); token_mask: [1, 1, N, 1] bf16 TILE or None. beta / g:
[B, S, HV] fp32 TILE (the chunk_gated_delta_rule layout); xm: like x. W_b / W_a are bf16 [hidden, 32] (heads in
columns 0..HV-1, zero padded), products exact in fp32 dest (HiFi4). Replaces the mask multiply, the ba linear, two
slices, sigmoid, add and the softplus multiply. One work item = one 32-token row tile, spread evenly over the grid.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.gdn.cores import first_cores

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}  # bfp8_b x: CB format only
# A/B: PPLX_GATES_FID=hifi4|hifi2|lofi (the ba matmul's fidelity; the old ttnn path ran it at the policy's)
GATES_FID = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}[
    os.environ.get("PPLX_GATES_FID", "hifi2")  # default hifi2, see gated_deltanet.gdn_flags
]
# 1 = use only as many cores as the busiest core's row count needs. Default off: a run with it failed, not validated.
GATES_PACK = os.environ.get("PPLX_GATES_PACK", "0") == "1"
# added to g at the first token of a sequence folded behind another one (gdn_fold): exp(-20) ~ 2e-9 resets the
# recurrence state there; -20 rather than -60 keeps the rounding of the chunk's cumulative g small (vs unfolded,
# 32x512 token cos min 0.999983 at -20 vs 0.999945 at -60)
G_RESET = float(os.environ.get("PPLX_GDN_GRESET", "-20"))
# one matmul pass for both gates (AB layout) + fp32 SFPU add of dt (gates_compute.cpp GATES_ONE). Default OFF
# until measured; PPLX_GATES_ONE=1 enables.
GATES_ONE = os.environ.get("PPLX_GATES_ONE", "0") == "1"
# DRAM hot spot: all cores read the same 64 KB weight column in the same page order and
# the same dt / -exp(A) / reset tiles at kernel start, so their reads convoy on one bank at a time. With STAGGER core i
# reads the weight pages starting at page i % Kt (same CB placement) and its own replica (page i % CONST_REP) of the
# constant tiles. Bit-identical. PPLX_GATES_STAGGER=0 reverts.
GATES_STAGGER = os.environ.get("PPLX_GATES_STAGGER", "1") == "1"
CONST_REP = 16
# 1 = the weight column is read once (by logical core 0,0) and multicast to the op's other cores (AB only).
# Default off, do not enable: measured slower, and the multicast rectangle's corner order for the reader's NoC is not verified.
GATES_MCAST = os.environ.get("PPLX_GATES_MCAST", "0") == "1"
# minimum row tiles per core (0 = off): every core reads the whole 64 KB weight column, so at small N fewer cores win
GATES_MINROWS = int(
    os.environ.get("PPLX_GATES_MINROWS", "3")
)  # default 3: op 4096 rows 51.1 -> 37.0 us, 8192 60.2 -> 51.0, 16384 75.9 -> 70.5
_bits = lambda f: struct.unpack("<I", struct.pack("<f", float(f)))[0]


class GdnGates:
    def __init__(self, device, w_ba: torch.Tensor, dt_bias: torch.Tensor, neg_exp_a: torch.Tensor, num_heads: int):
        """w_ba: torch [2*HV, hidden] (b rows then a rows, nn.Linear layout); dt_bias / neg_exp_a: [HV]."""
        hv = num_heads
        hidden = w_ba.shape[1]
        assert hv <= TILE and hidden % TILE == 0 and w_ba.shape[0] == 2 * hv
        self.device, self.H, self.hidden, self.Kt = device, hv, hidden, hidden // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG

        def wcols(rows):
            w = torch.zeros(hidden, TILE)
            w[:, :hv] = rows.float().t()
            return ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

        def rowtile(vec):
            t = torch.zeros(TILE, TILE)
            t[:, :hv] = vec.float().reshape(1, hv)
            t = t.repeat(CONST_REP, 1)  # CONST_REP identical tiles (one page per replica, see GATES_STAGGER)
            return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

        self.w_b, self.w_a = wcols(w_ba[:hv]), wcols(w_ba[hv:])
        # AB: ONE weight tile column [W_a | W_b] (a in columns 0..HV-1, b in 16..16+HV-1): every core reads
        # 64 KB of weights instead of 128 KB (the x read is ~half of the traffic once x is bfp8); the products are the
        # same (beta's sigmoid still from fp32 dest); the writer moves the b faces (1, 3) into beta's columns 0..15
        # (faces 0, 2). PPLX_GATES_AB=0 reverts.
        self.ab = os.environ.get("PPLX_GATES_AB", "1") == "1" and hv <= TILE // 2
        if self.ab:
            w = torch.zeros(hidden, TILE)
            w[:, :hv] = w_ba[hv:].float().t()
            w[:, TILE // 2 : TILE // 2 + hv] = w_ba[:hv].float().t()
            self.w_ab = ttnn.from_torch(
                w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
            )
        self.dt, self.na = rowtile(dt_bias), rowtile(neg_exp_a)
        rs = torch.zeros(TILE, TILE)
        rs[0, :hv] = G_RESET
        rs = rs.repeat(CONST_REP, 1)
        self.rs = ttnn.from_torch(rs, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        # decay=True calls: CONST_REP replica pairs [tril (diagonal included), ones] fp32 for the decay block
        tro = torch.cat([torch.tril(torch.ones(TILE, TILE)), torch.ones(TILE, TILE)]).repeat(CONST_REP, 1)
        self.tro = ttnn.from_torch(tro, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        # bfp8 x: HiFi2 is bit-exact with HiFi4 for bfp8 x times bf16 W (measured: conv2's HiFi2 gate
        # matmuls == this kernel's HiFi4); PPLX_GATES_FID_BF8=hifi4 reverts
        self.fid_bf8 = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2}[
            os.environ.get("PPLX_GATES_FID_BF8", "hifi2")
        ]
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(
        self,
        x: ttnn.Tensor,
        b: int,
        s: int,
        token_mask: ttnn.Tensor | None = None,
        inplace: bool = False,
        fold: int = 1,
        decay: bool = False,
    ):
        """Returns (beta, g, xm) with xm None when token_mask is None. inplace: the masked rows are written back into
        x itself (only row tiles with padding; x must not be read by anyone else afterwards) and xm is x."""
        Kt, H = self.Kt, self.H
        n = b * s
        assert s % TILE == 0 and x.padded_shape[-1] == self.hidden and x.padded_shape[-2] == n
        dram = ttnn.DRAM_MEMORY_CONFIG
        has_mask = token_mask is not None
        mem = placement.mem(self.device, (n, 4 * TILE), ttnn.float32, "gates")
        beta = ttnn.empty((b, s, H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, mem)
        g = ttnn.empty((b, s, H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, mem)
        # decay=True (PPLX_GDN_DECAY_PRE): also dec [b, s, 4 * 32] fp32 = per row tile [decay, exp(decay),
        # exp(g_sum - decay), dl] for every head column (gates_compute.cpp GATES_DECAY); returned as a 4th value
        decay = decay and not GATES_ONE
        dec = ttnn.empty((b, s, 4 * TILE), ttnn.float32, ttnn.TILE_LAYOUT, self.device, mem) if decay else None
        inplace = inplace and has_mask
        if inplace:
            xm = x
        else:
            xm = ttnn.empty((1, 1, n, self.hidden), x.dtype, ttnn.TILE_LAYOUT, self.device, dram) if has_mask else None
        msrc = token_mask if has_mask else x  # dummy accessor when unmasked (never read)
        xmdst = xm if has_mask else beta  # dummy accessor when unmasked (never written)
        wb, wa = (self.w_ab, self.w_ab) if self.ab else (self.w_b, self.w_a)
        ab = int(self.ab)
        total = n // TILE
        ncores = self.gx * self.gy
        if GATES_PACK:
            # every core reads the whole 64 KB weight column, so at small N (8x512 = 128 row tiles on 120
            # cores) the weight reads are most of the op's DRAM bytes; use only as many cores as the busiest core's
            # row count needs (8x512: 64 cores x 2 rows instead of 120 cores with 8 of them doing 2). Same math per row.
            ncores = -(-total // -(-total // ncores))
        mcast = GATES_MCAST and self.ab
        if mcast:
            ncores = self.gx * self.gy  # cheap weights: all cores
        elif GATES_MINROWS:
            # at least GATES_MINROWS row tiles per core (fewer cores read the 64 KB weight column)
            minrows = placement.GATES_MIN_ROWS if placement.active() else GATES_MINROWS
            ncores = -(-total // max(-(-total // ncores), minrows))
        per, rem = divmod(total, ncores)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rd_l = {}
        ranges, start = [], 0
        for i in range(min(ncores, total)):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            cx, cy = i % self.gx, i // self.gx
            rd_l[(cx, cy)] = [x.buffer_address(), msrc.buffer_address(), wb.buffer_address(), wa.buffer_address(), self.dt.buffer_address(), self.na.buffer_address(), start, cnt,
                             self.rs.buffer_address(), (i % Kt) if GATES_STAGGER else 0,
                             (i % CONST_REP) if GATES_STAGGER else 0] + ([self.tro.buffer_address()] if decay else [])  # fmt: skip
            wr_rt[cx][cy] = [beta.buffer_address(), g.buffer_address(), xmdst.buffer_address(), start, cnt,
                             msrc.buffer_address()] + ([dec.buffer_address()] if decay else [])  # fmt: skip
            cp_rt[cx][cy] = [cnt, start]
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)))
            start += cnt
        cores = first_cores(self.gx, len(ranges))
        if mcast:
            nc = len(ranges)
            gx = self.gx
            rects = []  # logical (x0, y0, x1, y1) covering cores 1..nc-1 (row-major), never the sender (0, 0)
            if nc > 1:
                rects.append((1, 0, min(nc, gx) - 1, 0))
            full = nc // gx
            if full >= 2:
                rects.append((0, 1, gx - 1, full - 1))
            if full >= 1 and nc % gx:
                rects.append((0, full, nc % gx - 1, full))
            vc = lambda x_, y_: self.device.worker_core_from_logical_core(ttnn.CoreCoord(x_, y_))
            margs = [len(rects)]
            for x0, y0, x1, y1 in rects:
                a0, a1 = vc(x0, y0), vc(x1, y1)
                margs += [a0.x, a0.y, a1.x, a1.y, (x1 - x0 + 1) * (y1 - y0 + 1)]
            for i in range(nc):
                cx, cy = i % gx, i // gx
                rd_l[(cx, cy)] = rd_l[(cx, cy)] + [int(i == 0)] + margs
        for (cx, cy), v in rd_l.items():
            rd_rt[cx][cy] = v
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        hm = int(has_mask)
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm]
            + acc(x)
            + acc(msrc)
            + acc(wb)
            + acc(wa)
            + acc(self.dt)
            + acc(self.na)
            + acc(self.rs)
            + [ab]
            + (acc(self.tro) if decay else []),
            runtime_args=rd_rt,
            defines=([("GATES_DECAY", "1")] if decay else []) + ([("GATES_MCAST", "1")] if mcast else []),
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm, int(inplace)]
            + acc(beta)
            + acc(g)
            + acc(xmdst)
            + acc(msrc)
            + [ab]
            + (acc(dec) if decay else []),
            runtime_args=wr_rt,
            defines=[("GATES_DECAY", "1")] if decay else [],
            config=ttnn.WriterConfigDescriptor(),
        )
        fid = self.fid_bf8 if x.dtype == ttnn.bfloat8_b else GATES_FID
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True)
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm, _bits(1.0), _bits(1.0), _bits(20.0), s // TILE, fold, ab],
            runtime_args=cp_rt,
            config=cc,
            defines=([("GATES_ONE", "1")] if (GATES_ONE and self.ab) else [])
            + ([("GATES_DECAY", "1")] if decay else []),
        )

        def cb(idx, dt, n_tiles):
            page = TB[dt]
            return ttnn.CBDescriptor(
                total_size=page * n_tiles,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )

        f32, b16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            cb(0, x.dtype, 2 * Kt),
            cb(1, msrc.dtype, 2),
            cb(2, b16, Kt),
            cb(3, b16, 1 if self.ab else Kt),
            cb(4, f32, 1),
            cb(5, f32, 1),
            cb(6, f32, 1),
            cb(7, f32, 1),
            cb(16, f32, 2),
            cb(17, f32, 2),
            cb(18, x.dtype, Kt),
            cb(19, msrc.dtype, 1),
        ] + ([cb(8, f32, 2), cb(20, f32, 1), cb(21, f32, 4)] if decay else [])
        io = (
            [x, msrc]
            + ([self.w_ab] if self.ab else [self.w_b, self.w_a])
            + [self.dt, self.na, self.rs, beta, g]
            + ([] if xmdst is x else [xmdst])
            + ([self.tro, dec] if decay else [])
        )
        ttnn.generic_op(
            io,
            ttnn.ProgramDescriptor(
                kernels=[reader, writer, compute],
                cbs=cbs,
                semaphores=[
                    ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0)
                ]
                if mcast
                else [],
            ),
        )
        return (beta, g, xm, dec) if decay else (beta, g, xm)
