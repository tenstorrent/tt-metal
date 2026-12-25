# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN conv2: causal depthwise conv (K=4) + SiLU + the q/k L2 norm (q scale folded) as one ttnn.generic_op, writing
q and k HEAD-MAJOR for the fused recurrence prim (which then skips its in-kernel q/k norm: the producers are the
recurrence's bottleneck) and v token-major.

    y[b, t, ch] = silu(sum_d w[ch, 3 - d] * x[b, t - d, ch])     (x[b, t < 0] = 0: every sequence starts fresh)
    q = y_q * scale * rsqrt(sum_head(y_q^2) + eps),  k = y_k * rsqrt(sum_head(y_k^2) + eps),  v = y_v

x: [*, N, W] bf16 or bfp8_b TILE, N = B*S, S % 32 == 0, conv channels at columns [0, Q + K + V). Outputs with row folding f
(f consecutive rows form one recurrence sequence, B % f == 0): q, k [B/f * H, f*S/32, 32, Dh] bf16 TILE, v
[B/f, f*S, V] bf16 TILE. The history resets at every original sequence start in-kernel, so packed rows are exact
whatever the padding holds. Kernels in ./kernels (conv2_*), paths absolute from __file__.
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
DT = 4  # column tiles per head block (head dim 128)
TBY = {ttnn.float32: 4096, ttnn.bfloat16: 2048}


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


CONV2_STAGGER = os.environ.get("PPLX_CONV2_STAGGER", "0") == "1"  # see GdnConv2.cconst. Default off: neutral
CREP = 16
# RISC-side wait / stage cycle accumulators in the conv2 kernels (profiler builds only)
CONV2_PROF = os.environ.get("PPLX_CONV2_PROF", "0") == "1"
PROF_DEF = [("CONV2_PROF", "1")] if CONV2_PROF else []
# GDIAG (default ON, read per call) = the Gram-norm rsqrt on G's diagonal faces only, bit-identical;
# PPLX_CONV2_GDIAG=0 reverts.
# PPLX_CONV2_SILU2=1: pack-thread SiLU two rows per step -- broken and gains only 3 us: do not enable.
# SILUT (default ON): the pack-thread SiLU as hand-issued instruction words (the compiler's own per-row sequence),
# two rows interleaved so each 2-cycle MAD result has the other row's op in its latency slot; bit-identical.
# Default SILUT=2 (v2: clamp 254 keeps
# 1 + exp(-x) finite, so the Newton step's v_if guard is always true and runs unconditionally; bit-identical incl. the
# |x| ~ 100 rows: 8x512 0.2272 -> 0.2150, 16x512 0.4152 -> 0.3907). PPLX_CONV2_SILUT=1 / 0 reverts.

# image calls (placement.active): half of the reader's row shifts run on the writer's RISC. Bit-identical.
# FEW_TAPC: the taps of a head block come as one page of their 512 values (all pages read at the start); the reader writes them
# onto the diagonals of zeroed tiles, instead of reading 16 tiles per head block. Bit-identical.
FEW_TAPC = os.environ.get("PPLX_CONV2_FEW_TAPC", "1") == "1"
TAPC_MAX = 8  # pages the reader's scratch holds
FEW_SPLIT = os.environ.get("PPLX_CONV2_FEW_SPLIT", "1") == "1"


class GdnConv2:
    def __init__(self, device, conv_w: torch.Tensor, num_heads: int, head_dim: int, scale: float, eps: float = 1e-6):
        """conv_w: torch [channels, 1, 4] (depthwise Conv1d weight), channels = 3 * num_heads * head_dim (q|k|v)."""
        ch, _, kk = conv_w.shape
        assert kk == 4 and head_dim == DT * TILE and ch == 3 * num_heads * head_dim
        self.device, self.nh, self.hd, self.ch = device, num_heads, head_dim, ch
        self.Ct = ch // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG
        w = conv_w[:, 0, :].float()  # [ch, 4]; tap d (x[t - d]) multiplies w[:, 3 - d]
        diag = torch.zeros(self.Ct, 4, TILE, TILE)
        idx = torch.arange(TILE)
        for c in range(self.Ct):
            for d in range(4):
                diag[c, d, idx, idx] = w[c * TILE : (c + 1) * TILE, 3 - d]
        self.w_diag = ttnn.from_torch(
            diag.reshape(self.Ct * 4 * TILE, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        # one row-major page per head block: [tap d, column tile, 32]
        self.w_comp = ttnn.from_torch(
            w.flip(1)
            .reshape(self.Ct // DT, DT * TILE, 4)
            .permute(0, 2, 1)
            .reshape(self.Ct // DT, 4 * DT * TILE)
            .contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=dram,
        )
        cs = 1.0 / (scale * scale)
        cvals = torch.cat([torch.full((TILE, TILE), cs), torch.ones(TILE, TILE), torch.eye(TILE)])  # + I (GRAM)
        # CREP identical copies of the 3 constant tiles (DRAM hot spot, as gates GATES_STAGGER): with
        # PPLX_CONV2_STAGGER=1 each core reads the copy picked by its NoC coordinates (define CONV2_CREP).
        # Bit-identical. Off: every core reads copy 0.
        cvals = cvals.repeat(CREP, 1)
        self.cconst = ttnn.from_torch(
            cvals, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        self.eps_q, self.eps_k = _f32_bits(eps * cs), _f32_bits(eps)
        self.cs_q = _f32_bits(cs)
        # GRAM: q/k norm from the Gram diagonal (fewer pack-thread packs); PPLX_CONV2_GRAM=0 reverts
        # HiFi2 + fp32 dest: rel err 0.005 vs fp32 torch = the kda conv's own 0.0055
        fid = os.environ.get("PPLX_CONV2_FID", "2")  # A/B knobs (debug): fidelity, dest width, MODE bits
        self.fidelity = {"4": ttnn.MathFidelity.HiFi4, "2": ttnn.MathFidelity.HiFi2, "0": ttnn.MathFidelity.LoFi}[fid]
        # fp32 dest (exact taps, measured faster than bf16 dest + SFPU squares once pipelined); PPLX_CONV2_FP32=0 = bf16
        self.fp32_dest = os.environ.get("PPLX_CONV2_FP32", "1") == "1"
        # y^2 / inv in bf16 (default): 32x512 1.037 -> 1.007 ms (no fp32 pack reconfigs), q/k rel err 0.0041/0.0048 ->
        # 0.0038/0.0042 vs fp32 torch; PPLX_CONV2_SQ=fp32 reverts
        self.sq_fmt = (
            ttnn.float32 if self.fp32_dest and os.environ.get("PPLX_CONV2_SQ", "bf16") == "fp32" else ttnn.bfloat16
        )
        self.mode = int(os.environ.get("PPLX_CONV2_MODE", "0"))
        # q norm on. PPLX_CONV2_QNORM=0 (q un-normalized: o_t is linear in q_t, so only the gated RMSNorm's eps sees the
        # scale) measured layer cos mean 0.968: the eps matters at our o magnitudes -> keep the norm
        self.qnorm = os.environ.get("PPLX_CONV2_QNORM", "1") == "1"
        # SFPU work (SiLU, eps add, rsqrt) on the pack thread, overlapping the math thread's FPU work (needs fp32
        # dest); PPLX_CONV2_SILU32=1: fp32-grade SiLU there (default bf16-grade, as the kda conv: y is bf16 anyway)
        self.psfpu = os.environ.get("PPLX_CONV2_PSFPU", "1") == "1"  # with bf16 dest too (PPLX_CONV2_FP32=0)
        self.silu32 = os.environ.get("PPLX_CONV2_SILU32", "0") == "1"
        self.gram = self.psfpu and os.environ.get("PPLX_CONV2_GRAM", "1") == "1"
        # reader compiler opt level (A/B knob PPLX_CONV2_ROPT = O3 / Os / ...; default: the build default, O2)
        ropt = os.environ.get("PPLX_CONV2_ROPT", "")
        self.ropt = {}
        if ropt:
            lvl = getattr(ttnn, "KernelBuildOptLevel", None)
            if lvl is None:
                from ttnn._experimental.fabric_mux import KernelBuildOptLevel as lvl
            self.ropt = {"opt_level": getattr(lvl, ropt)}
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(
        self,
        x: ttnn.Tensor,
        b: int,
        s: int,
        fold: int = 1,
        gates=None,
        xg: ttnn.Tensor | None = None,
        out_dtype=ttnn.bfloat16,
    ):
        """gates (GdnGates with ab) + xg (the mixer input [1, 1, N, hidden], bf16 / bfp8, UNMASKED) -> also beta, g:
        the gates' math runs inside this op (GATES): its x read on the reader thread, its matmuls on the
        math thread, its SFPU on the pack thread, one gate row tile interleaved after every ~u_count/gn conv units.
        No token masking: conv2 resets its history at every sequence start in-kernel and g's fold reset (G_RESET at
        each folded-in sequence's first token) cuts the recurrence state, so padded rows cannot reach valid tokens."""
        assert s % TILE == 0 and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and b % fold == 0
        bfp8 = x.dtype == ttnn.bfloat8_b  # bfp8 input: own reader (exact row shifts of shared-exponent tiles)
        GT = gates is not None
        if GT:
            assert bfp8 and gates.ab and xg is not None and xg.padded_shape[-1] == gates.hidden
        few = placement.active() and bfp8 and not GT
        n = b * s
        assert x.padded_shape[-2] == n and x.padded_shape[-1] >= self.ch
        R, mt, Wt = n // TILE, s // TILE, x.padded_shape[-1] // TILE
        br, sr = b // fold, s * fold
        Rr = sr // TILE
        nh, hd = self.nh, self.hd
        dram = ttnn.DRAM_MEMORY_CONFIG
        mem = placement.mem(self.device, (n, nh * hd), out_dtype, "conv")
        q = ttnn.empty((br * nh, Rr, TILE, hd), out_dtype, ttnn.TILE_LAYOUT, self.device, mem)
        k = ttnn.empty((br * nh, Rr, TILE, hd), out_dtype, ttnn.TILE_LAYOUT, self.device, mem)
        v = ttnn.empty((br, sr, nh * hd), out_dtype, ttnn.TILE_LAYOUT, self.device, mem)
        assert out_dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and not (GT and out_dtype != ttnn.bfloat16)
        # every core takes an equal slice of the q, the k and the v units (k units carry the norm: hb-major slicing
        # would leave a third of the cores with all of it)
        G = nh * R  # units per group (q | k | v)
        ncores = self.gx * self.gy
        # a core's slice of each group (q, k, v) meets at most (units + R - 2) // R + 1 head blocks
        tapc = few and FEW_TAPC and not self.mode & 1024 and 3 * ((-(-G // ncores) + R - 2) // R + 1) <= TAPC_MAX
        w_diag = self.w_comp if tapc else self.w_diag
        if GT:
            beta = ttnn.empty((b, s, gates.H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram)
            gt = ttnn.empty((b, s, gates.H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram)
            nact = min(ncores, G)  # cores with conv units; the R gate row tiles are spread over them
            gper, grem = divmod(R, nact)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ranges = []
        per, rem = divmod(G, ncores)
        for i in range(ncores):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            st = i * per + min(i, rem)
            rg = [st, cnt, G + st, cnt, 2 * G + st, cnt]
            if GT:  # gate row tiles [gs, gs + gn)
                gn = gper + (1 if i < grem else 0)
                rg += [i * gper + min(i, grem), gn]
            cx, cy = i % self.gx, i // self.gx
            rd_x = (
                [
                    xg.buffer_address(),
                    gates.w_ab.buffer_address(),
                    gates.dt.buffer_address(),
                    gates.na.buffer_address(),
                    gates.rs.buffer_address(),
                ]
                if GT
                else []
            )
            wr_x = [beta.buffer_address(), gt.buffer_address()] if GT else []
            rd_rt[cx][cy] = [x.buffer_address(), w_diag.buffer_address(), self.cconst.buffer_address()] + rg + rd_x
            wr_rt[cx][cy] = [q.buffer_address(), k.buffer_address(), v.buffer_address()] + rg + wr_x
            cp_rt[cx][cy] = rg
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)))
        cores = first_cores(self.gx, len(ranges))
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        # PPLX_CONV2_SPLIT=1 (default off) or FEW_SPLIT in image calls: the writer RISC fills column tiles 2..3 of every unit for the
        # bfp8 reader
        split = (
            bfp8 and (os.environ.get("PPLX_CONV2_SPLIT", "0") == "1" or (few and FEW_SPLIT)) and self.mode in (0, 16)
        )
        split_def = (
            [("CONV2_SPLIT", os.environ.get("PPLX_CONV2_SPLIT_WAIT", "64"))] if split else []
        )  # = writer poll back-off cycles
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(3)] if split else []
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_reader_bfp8.cpp" if bfp8 else "conv2_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, Wt, 0, mt, self.mode]
            + acc(x)
            + acc(w_diag)
            + acc(self.cconst)
            + (
                [int(GT), gates.Kt] + acc(xg) + acc(gates.w_ab) + acc(gates.dt) + acc(gates.na) + acc(gates.rs)
                if GT
                else [0, 0] + acc(x) * 5
            ),  # (dummy accessors when off: the kernel declares them always)
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
            defines=[("CONV2_CREP", str(CREP if CONV2_STAGGER else 1))]
            + PROF_DEF
            + split_def
            + ([("CONV2_TAPC", "1")] if tapc else []),
            **self.ropt,
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, Rr, nh, nh, self.mode]
            + acc(q)
            + acc(k)
            + acc(v)
            + ([int(GT)] + acc(beta) + acc(gt) if GT else [0] + acc(q) * 2)
            + [mt],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
            defines=PROF_DEF + split_def,
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                R,
                self.eps_q,
                self.eps_k,
                nh,
                self.mode,
                0 if (self.fp32_dest or self.psfpu) else 1,
                int(self.qnorm),
                int(self.psfpu),
                int(self.silu32),
                int(self.gram),
                self.cs_q,
                int(GT),
                gates.Kt if GT else 0,
                mt,
                fold,
            ],
            runtime_args=cp_rt,
            defines=PROF_DEF
            + ([("CONV2_GDIAG", "1")] if os.environ.get("PPLX_CONV2_GDIAG", "1") == "1" else [])
            + ([("CONV2_SILU2", "1")] if os.environ.get("PPLX_CONV2_SILU2", "0") == "1" else [])
            + (
                [("CONV2_SILUT", os.environ.get("PPLX_CONV2_SILUT", "2"))]
                if os.environ.get("PPLX_CONV2_SILUT", "2") != "0"
                else []
            )
            # polynomial SiLU (kernels/conv2_silup.hpp), NOT bit-identical (accuracy-checked), default ON; =0 reverts
            + ([("CONV2_SILUP", "1")] if os.environ.get("PPLX_CONV2_SILUP", "1") == "1" else []),
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=self.fidelity, math_approx_mode=False, fp32_dest_acc_en=self.fp32_dest
            ),
        )

        def cb(idx, n_tiles, fmt=ttnn.bfloat16, page=2048):
            return ttnn.CBDescriptor(
                total_size=page * n_tiles,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        # 0 act (2 units of 16) | 1 diag taps (2 head blocks of 16) | 2 c consts | 3 reader scratch (xin ring, strips,
        # staging, zeros: 43136 B + align) | 4 y (3 units: pipelined) | 5 sq (2 units) | 6 inv | 16 out
        cbs = [
            cb(0, 32, ttnn.bfloat8_b, 1088) if bfp8 else cb(0, 32),
            cb(1, 32),
            cb(2, 3),
            cb(3, 22 + (TAPC_MAX // 2 if tapc else 0)),
            cb(4, 12),
            cb(5, 8, self.sq_fmt, TBY[self.sq_fmt]),
            cb(6, 2, self.sq_fmt, TBY[self.sq_fmt]),
            cb(16, 8, out_dtype, 1088 if out_dtype == ttnn.bfloat8_b else 2048),  # bfp8 q/k/v (PPLX_GDN_QKV_OUT_BFP8)
        ]
        if GT:  # 7 W_ab (Kt) | 8 x row tiles (2 x Kt) | 9 dt | 10 -exp(A) | 11 reset | 12 a | 17 beta | 18 g
            f32, xpg = ttnn.float32, (1088 if xg.dtype == ttnn.bfloat8_b else 2048)
            cbs += [
                cb(7, gates.Kt),
                cb(8, 2 * gates.Kt, xg.dtype, xpg),
                cb(9, 1, f32, 4096),
                cb(10, 1, f32, 4096),
                cb(11, 1, f32, 4096),
                cb(12, 1, f32, 4096),
                cb(17, 2, f32, 4096),
                cb(18, 2, f32, 4096),
            ]
        io = [x, w_diag, self.cconst, q, k, v]
        if GT:
            io += [xg, gates.w_ab, gates.dt, gates.na, gates.rs, beta, gt]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs))
        if GT:
            return q, k, v, beta, gt
        return q, k, v
