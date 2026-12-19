# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill of google/gemma-4-12B-it on one Blackhole chip (``Gemma4Core.prefill`` semantics, doc/INTERFACE.md).

Rows at absolute positions: row r computes ``tokens[r, starts[r]:ends[r]]`` at positions ``starts[r]..ends[r]-1``;
the paged cache already holds every position below ``starts[r]``. Work is cut into passes of at most ``chunk``
tokens; one pass packs chunks of several rows into one activation (M rows) so the weights are read once per pass,
and runs attention per row-chunk ("segment") against the paged cache through the row's page tables.

Alignment. A segment starts at ``c0``, a multiple of ``ALIGN`` (128): the SDPA chunk sizes must divide the chunk
start, and the cache is written in whole tiles. When ``start`` is not aligned, positions ``c0..start-1`` are computed
again (their queries are discarded) and their cached K/V are restored after the fill, bit for bit (block-float
exponents are shared within one token's row, so a bfp8 -> bf16 -> bfp8 round trip of an untouched row is exact).
Restoring matters beyond bit-exactness: with a sliding window, the vLLM manager may already have freed blocks the
recomputed queries would need, so their K/V would be wrong.

Cache views. The full group's 128-token blocks of one KV head are viewed as four 32-token blocks (same bytes), so the
fill page table can start at any tile row. The sliding group must use 32-token blocks (vLLM's ``--block-size 32``).

Weights are the shared decode tensors of tt/weights.py ([K, N] bfp8, norms folded): q/k/v carry input_layernorm,
gate/up carry pre_feedforward_layernorm, the LM head carries the final norm, the embedding carries sqrt(hidden). So
prefill applies RMSNorm without weight before those matmuls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

from .pmm import ACT_GELU, PrefillMatmul
from .weights import Gemma4Config, rope_cos_sin

DRAM = ttnn.DRAM_MEMORY_CONFIG
TILE = 32
ALIGN = 128  # segment start alignment: SDPA q/k chunk, full-group block


MM_IN0_BLOCK_W = 8  # tiles of K per block: fixed for every M, so a row's sum order (fp32) does not depend on M


# 2D grid (gx, gy) per weight shape (K, N): best summed time at M = 1024, 2048, 4096 (prefill_mm_fixed.py GRIDS);
# others use the full grid
MM_GRID = {(4096, 3840): (10, 10), (15360, 3840): (10, 10), (8192, 3840): (10, 10)}


def _mm_blocks(pm, pn, bw):
    """Output block (obh, obw) and subblock (sh, sw) for per-core (pm, pn) tiles: the largest block whose CBs fit L1
    (in0 2 x obh x bw bf16, in1 2 x bw x obw bfp8, out + fp32 partials obh x obw), subblocks of 4 tiles preferred."""
    best = None
    for obh in [d for d in range(1, pm + 1) if pm % d == 0]:
        for obw in [d for d in range(1, min(pn, 16) + 1) if pn % d == 0]:
            if 2 * obh * bw * 2048 + 2 * bw * obw * 1088 + obh * obw * 6144 > 1_150_000:
                continue
            sw = max(d for d in range(1, 5) if obw % d == 0)
            sh = max(d for d in range(1, 5) if obh % d == 0 and d * sw <= 4)
            score = (obh * obw * (sh * sw) ** 0.5, obw)
            if best is None or score > best[0]:
                best = (score, obh, obw, sh, sw)
    return best[1:]


def mm_program(M, K, N, gx_max, gy_max, grid=None, act=None):
    """Matmul program for activations [M, K] x interleaved weights [K, N], chosen by M alone with the K blocking
    fixed (MM_IN0_BLOCK_W), so a row's result is the same in any pass (resumed prefill equals one pass, bit for bit:
    scripts/probe/prefill_mm_fixed.py).

    Small M: 1D, activations multicast, each core streams its own N slice of the weight once (weight-read bound:
    scripts/probe/prefill_mm_small.py). Larger M: 2D multicast over (gx, gy)."""
    Mt, Kt, Nt = -(-M // TILE), K // TILE, -(-N // TILE)
    bw = MM_IN0_BLOCK_W
    if Kt % bw or Nt > 512:  # LM head (one 32-row tile, never part of a resumed pass): auto config
        return None
    if Mt <= 4 or (Mt <= 12 and Nt in (120, 128, 256)):
        pn = {120: 2, 128: 2, 64: 1, 16: 1, 480: 5, 256: 3}.get(Nt) or -(-Nt // (gx_max * gy_max))
        sub_w = max(d for d in range(1, 5) if pn % d == 0)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(gx_max, gy_max),
            in0_block_w=bw,
            out_subblock_h=1,
            out_subblock_w=sub_w,
            out_block_h=Mt,
            out_block_w=pn,
            per_core_M=Mt,
            per_core_N=pn,
            fuse_batch=True,
            fused_activation=act,
            mcast_in0=True,
        )
    grid = grid or MM_GRID.get((K, N)) or (gx_max, gy_max)
    gx, gy = grid
    pm, pn = -(-Mt // gy), -(-Nt // gx)
    obh, obw, sh, sw = _mm_blocks(pm, pn, bw)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=obh,
        out_block_w=obw,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=act,
        fuse_batch=False,
    )


@dataclass
class Segment:
    row: int
    c0: int  # absolute position of the first computed row (multiple of ALIGN)
    P: int  # padded length (multiple of ALIGN)
    start: int  # first position whose K/V this segment owns (c0 <= start)
    end: int  # one past the last real position
    off: int = 0  # row offset inside the pass activation
    last: bool = False  # the row's final segment: its last token's logits are returned

    @property
    def n_real(self):
        return self.end - self.c0


def _bucket(n, chunk):
    """Padded segment length for n real rows: few distinct sizes (program cache), little padding."""
    n = max(n, 1)
    for b in (128, 256, 512, 1024):
        if n <= b:
            return b
    step = 1024 if chunk >= 4096 else 512
    return min(chunk, -(-n // step) * step)


def _pow2_at_least(n, lo=32):
    p = lo
    while p < n:
        p *= 2
    return p


class Gemma4Prefill:
    """Prefill over shared device weights (tt/weights.py) and the paged KV cache (tt/kv_layout.py)."""

    def __init__(
        self,
        dev,
        weights,
        cfg: Gemma4Config | None = None,
        chunk: int | None = None,
        residual_fp32: bool | None = None,
        mm_fidelity=None,
        sdpa_fidelity=None,
        sdpa_fp32_acc=None,
        gelu_approx=None,
        qkv_fp32=None,
    ):
        self.dev = dev
        self.w = weights
        self.cfg = cfg or weights.cfg
        self.chunk = chunk or int(os.environ.get("GEMMA4_PREFILL_CHUNK", "4096"))
        assert self.chunk % 1024 == 0 or self.chunk in (128, 256, 512)
        if residual_fp32 is None:
            residual_fp32 = os.environ.get("GEMMA4_PREFILL_RES", "fp32") == "fp32"
        self.res_dtype = ttnn.float32 if residual_fp32 else ttnn.bfloat16
        fid = {
            "lofi": ttnn.MathFidelity.LoFi,
            "hifi2": ttnn.MathFidelity.HiFi2,
            "hifi3": ttnn.MathFidelity.HiFi3,
            "hifi4": ttnn.MathFidelity.HiFi4,
        }
        mm_fidelity = mm_fidelity or fid[os.environ.get("GEMMA4_PREFILL_MM_FID", "hifi2")]
        # SDPA HiFi3 (P25): with the fused q/k/v epilogue (exact q/k gain) HiFi2 SDPA raised KL on all four texts
        # (agentic 0.0265 -> 0.0365); HiFi3 brings it to 0.0195 (base HiFi2 0.0265), +0.36 s at 32K
        sdpa_fidelity = sdpa_fidelity or fid[os.environ.get("GEMMA4_PREFILL_SDPA_FID", "hifi3")]
        self.mm_fidelity = mm_fidelity
        if sdpa_fp32_acc is None:
            sdpa_fp32_acc = os.environ.get("GEMMA4_PREFILL_SDPA_ACC", "1")
        # fp32 dest accumulation per layer kind ("1" both, "0" none, "full", "sliding"). Off selects the streaming
        # kernel (sliding-window K-loop narrowing) but costs accuracy (agentic KL 0.039 -> 0.095).
        acc = {True: sdpa_fp32_acc, False: sdpa_fp32_acc}
        if isinstance(sdpa_fp32_acc, str):
            acc = {True: sdpa_fp32_acc in ("1", "full"), False: sdpa_fp32_acc in ("1", "sliding")}
        if gelu_approx is None:
            gelu_approx = os.environ.get("GEMMA4_PREFILL_GELU_APPROX", "0") == "1"
        self.gelu_approx = gelu_approx
        self.gelu_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0 if gelu_approx else 0.0)
        self.gelu_fused = (
            os.environ.get("GEMMA4_PREFILL_GELU_FUSED", "1") == "1" and os.environ.get("GEMMA4_PREFILL_MM_AUTO") != "1"
        )
        if qkv_fp32 is None:
            qkv_fp32 = os.environ.get("GEMMA4_PREFILL_QKV_FP32", "0") == "1"
        # q/k/v projections, heads, norms and RoPE in fp32: K/V then round once, fp32 -> bfp8 (unbiased; bf16-valued
        # inputs hit rounding ties that the device breaks away from zero: +0.3% K/V gain)
        self.qkv_dtype = ttnn.float32 if qkv_fp32 else ttnn.bfloat16
        arch = dev.arch()
        self.mm_cfg = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mm_fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # off by default until it passes test_prefill and a repeat run. Weight-read-bound matmuls (M <= GEMMA4_PREFILL_PMM_MAX_M rows) on the bank-local forwarding kernels of
        # tt/pmm.py; bit-identical to the ttnn matmul below (same K blocking and accumulation), so the switch point
        # does not affect resume
        self.pmm_max_m = int(os.environ.get("GEMMA4_PREFILL_PMM_MAX_M", "0"))
        self.pmm = PrefillMatmul(dev, fidelity=self.mm_fidelity) if self.pmm_max_m > 0 else None
        self.norm_cfg = ttnn.init_device_compute_kernel_config(
            arch,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.sel_cfg = ttnn.init_device_compute_kernel_config(
            arch,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.sdpa_cfg = {
            full: ttnn.init_device_compute_kernel_config(
                arch,
                math_fidelity=sdpa_fidelity,
                math_approx_mode=False,
                fp32_dest_acc_en=bool(acc[full]),
                packer_l1_acc=False,
            )
            for full in (False, True)
        }
        self.grid = dev.compute_with_storage_grid_size()
        # sliding SDPA K-loop narrowing (ttnn TTNN_SDPA_LEGACY_SLIDING_NARROW; P24): the fp32-accumulating kernel
        # starts each Q chunk's K loop at the first K chunk its window reaches, so one call per segment walks about
        # one window per Q chunk; the skipped chunks are fully masked (outputs bit-identical). With it, the segment is
        # one SDPA call (no 1024-row q parts) at q chunk 128 (q256 overflows L1 for 4096-row segments). ttnn reads the
        # switch when it builds a program (not in the program hash: one setting per process). A ttnn build without
        # the switch runs the stock kernel on the same calls (same outputs, slower).
        self.sliding_narrow = os.environ.get("GEMMA4_PREFILL_SL_NARROW", "1") == "1"
        os.environ["TTNN_SDPA_LEGACY_SLIDING_NARROW"] = "1" if self.sliding_narrow else "0"
        # SDPA chunk sizes per layer kind (q x k), fixed (resumed == fresh prefill). Sweep (prefill_sdpa_sweep.py):
        # sliding 256x256 beats 128x128 (1024-row parts); full (head dim 512) fits L1 only at q128.
        sl_chunks = "128x256" if self.sliding_narrow else "256x256"
        fa_chunks = "64x128" if os.environ.get("GEMMA4_PREFILL_SDPA_FP32_STATE", "0") == "1" else "128x128"
        self.sdpa_chunks = {
            False: tuple(int(v) for v in os.environ.get("GEMMA4_PREFILL_SL_CHUNKS", sl_chunks).split("x")),
            True: tuple(int(v) for v in os.environ.get("GEMMA4_PREFILL_FA_CHUNKS", fa_chunks).split("x")),
        }
        self.sdpa_exp_approx = os.environ.get("GEMMA4_PREFILL_EXP_APPROX", "0") == "1"
        # fp32 online-softmax state (GEMMA4_PREFILL_SDPA_FP32_STATE=1, off): the legacy kernel keeps the running output,
        # row max and rescale factors in bf16 between K chunks, so at long positions K chunks whose contribution is
        # below half an ulp of the running output are rounded away (CPU emulation on layer 5's q/k/v, keys repeated
        # to 24576: output gain 0.990, rel err 3.4e-2, against 0.9996 / 3.4e-3 with fp32 state). The stack's
        # TTNN_NANBEIGE_PRECISION switch builds the flexible-start chunked kernel with that state in fp32
        # (SDPA_FP32_ONLINE_STATE, exact fp32 row max); it is read when a program is built and is not in the program
        # hash, so it is set around every full-layer prefill SDPA call only (_sdpa), never process-wide (it also
        # changes norms, RoPE and cache-update ops). Full layers only: on the sliding-window calls it returns NaN
        # (sdpa_sliding_probe, every case with a masked K chunk), and they walk at most ~5 K chunks. Full layers at
        # q128 overflow L1 with it (1.71 MB), so their q chunk drops to 64. Device (sdpa_chain_probe, random q/k/v,
        # HiFi3): 512@32768 output gain 1.045 / rel err 5.0e-2 stock, 0.9996 / 1.8e-3 with it, 11.4 -> 26.6 ms.
        self.sdpa_fp32_state = os.environ.get("GEMMA4_PREFILL_SDPA_FP32_STATE", "0") == "1"
        # full-attention SDPA: K/V read once per chain of cores instead of once per (q chunk, head) unit (ttnn SDPA's
        # causal K/V chains for chunked calls, TTNN_SDPA_CHUNKED_KV_CHAINS; bit-identical outputs, resume and KL
        # unchanged; 512@32K 330 -> 224 ms, 262144 tokens 251 -> 199 s). ttnn reads the switch when it builds a program.
        os.environ["TTNN_SDPA_CHUNKED_KV_CHAINS"] = os.environ.get("GEMMA4_PREFILL_SDPA_CHAINS", "1")
        # sliding layers: SDPA page table starts one window before the segment (the fp32-accumulating kernel walks
        # every K chunk up to the diagonal; the streaming one narrows to the window itself)
        self.sliding_shift = os.environ.get("GEMMA4_PREFILL_SL_SHIFT", "1") == "1"
        # exact running softmax row sum in the legacy SDPA kernel (ttnn TTNN_SDPA_LEGACY_FP32_ROW_SUM; P33): the stock
        # kernel rescales and adds its fp32 row sum on the FPU every K chunk, which truncates it to tf32, so the sum
        # shrinks with the number of K chunks and the output comes out too large (full-layer gain 1.045 at 32K keys,
        # measured on device and reproduced by a CPU model of the kernel, scripts/probe/sdpa_state_emu2.py). With the
        # switch the row sum stays fp32 (SFPU update): gain 0.999, long32k KL 0.0116 -> 0.0065, +0.6% wall at 32K with
        # the fast exp below (P33). Read when a program is built (one setting per process). Default on (needs the ttnn
        # build of c90ddb24d17; an older build ignores the variable).
        self.sdpa_row_sum = os.environ.get("GEMMA4_PREFILL_SDPA_ROW_SUM", "1") == "1"
        os.environ["TTNN_SDPA_LEGACY_FP32_ROW_SUM"] = "1" if self.sdpa_row_sum else "0"
        # score exp of the legacy SDPA kernel (ttnn TTNN_SDPA_LEGACY_FAST_EXP; P35): 1 = init once per K step and no
        # multiply by the unit scale (bit-exact), 2 = also the exp_21f body (about 3 fp32 ulp) with an fp32 result.
        self.sdpa_fast_exp = os.environ.get("GEMMA4_PREFILL_SDPA_FAST_EXP", "1")
        assert self.sdpa_fast_exp in ("0", "1", "2"), self.sdpa_fast_exp
        os.environ["TTNN_SDPA_LEGACY_FAST_EXP"] = self.sdpa_fast_exp
        self.sliding_qsplit = int(os.environ.get("GEMMA4_PREFILL_SL_QSPLIT", "0" if self.sliding_narrow else "1024"))
        # segment start alignment: SDPA needs chunk_start % q_chunk == chunk_start % k_chunk == 0
        self.align = max([ALIGN] + [c for qk in self.sdpa_chunks.values() for c in qk])
        assert all(self.align % c == 0 for qk in self.sdpa_chunks.values() for c in qk)
        assert self.sliding_qsplit % self.align == 0
        self._sdpa_progs = {}
        # Small per-layer vectors (norm weights) as ROW_MAJOR [1, 1, n/32, 32] bf16.
        self.vec = []
        for L in self.w.layers:
            self.vec.append(
                None if L is None else {k: self._vec(L[k]) for k in ("q_norm", "k_norm", "post_attn", "post_ff")}
            )
        self.n_layers = len(self.w.layers)
        # residual add and layer scalar in one op (fp32 residual only; off until it passes test_prefill/test_generator)
        self.fuse_scale = os.environ.get("GEMMA4_PREFILL_FUSE_SCALE", "0") == "1" and self.res_dtype == ttnn.float32
        # row-local multi-core norms (tt/pf_norm.py): the hidden-width norms with their residual adds and casts as
        # 2 ops per layer; bit-exact across M and resume splits (P19). On by default; GEMMA4_PREFILL_PF_NORM=0 restores
        # the ttnn norm sequence
        self.pf_norm = None
        self._next_xn = None
        if os.environ.get("GEMMA4_PREFILL_PF_NORM", "1") == "1" and self.res_dtype == ttnn.float32:
            from .pf_norm import PrefillNorm

            self.pf_norm = PrefillNorm(dev, self.cfg.eps, self.cfg.hidden)
            self.gtile = [
                None if L is None else {k: self.pf_norm.gamma_tile(L[k]) for k in ("post_attn", "post_ff")}
                for L in self.w.layers
            ]
        # q/k/v epilogue as one row-local op (tt/pf_qkv.py, kernels/pf_qkv_*): heads, per-head RMSNorm, RoPE in fp32,
        # one rounding to bf16; replaces nlp_create_qkv_heads, 3 rms_norms, 2 rotary_embedding_hf and the casts (P25).
        # On by default (GEMMA4_PREFILL_PF_QKV=0 restores the ttnn chain); needs bf16 q/k/v and a bf16 KV cache (falls
        # back otherwise). Pairs with HiFi3 SDPA (see sdpa_fidelity).
        # GEMMA4_PREFILL_PF_QKV_MIN_ROWS (diagnostic only, default 0): passes below it take the ttnn chain. Any value > 0
        # breaks bit-exact resume (a row's q/k/v would depend on the pass length), so it must stay 0 when served. The
        # pass's rope tables are fp32 exactly when the fused op is used (self.pf_qkv_rows), which is what layer() keys on.
        self.pf_qkv = None
        self.pf_qkv_min_rows = int(os.environ.get("GEMMA4_PREFILL_PF_QKV_MIN_ROWS", "0"))
        if os.environ.get("GEMMA4_PREFILL_PF_QKV", "1") == "1" and self.qkv_dtype == ttnn.bfloat16:
            from .pf_qkv import PrefillQKV

            self.pf_qkv = PrefillQKV(dev, self.cfg.eps)
            self.qkv_g = [
                None if L is None else {k: self.pf_qkv.gamma_tile(L[k]) for k in ("q_norm", "k_norm")}
                for L in self.w.layers
            ]
        self._views = {}
        self._whole_tabs = {}  # per pass: whole-pass fill tables, keyed by the segments' tables
        # restore of the cached rows below a segment's start in its first tiles: the head-tile patch kernel
        # (kernels/pf_kv_head.cpp; block ids, keep and offsets are runtime data, so it never misses the program cache).
        # GEMMA4_PREFILL_HEAD_PATCH=0 restores the slice/where restore (_restore_fill), whose cache slices at each
        # block id compiled a new program per block: 2121 program-cache misses in tau2, each releasing and
        # recapturing the decode traces.
        # Program-cache keys of an eager prefill depend only on padded lengths (one program per bucket), so a served
        # prefill after warmup never compiles (each miss releases and recaptures every decode trace):
        # - SDPA reads its chunk start from a device tensor (the flexible mode the traced passes use; the scalar start
        #   is part of the SDPA program key) -- GEMMA4_PREFILL_FLEX_START=0 restores the scalar start;
        # - K/V fill writes whole padded segments, padding rows into the KV pool's spare block (kv_layout.SPARE_BLOCKS),
        #   instead of slicing the real rows (a slice per fill length and offset) -- GEMMA4_PREFILL_WHOLE_FILL=0.
        self.flex_start = os.environ.get("GEMMA4_PREFILL_FLEX_START", "1") == "1"
        self.whole_fill = os.environ.get("GEMMA4_PREFILL_WHOLE_FILL", "1") == "1"
        self.head_patch = None
        if os.environ.get("GEMMA4_PREFILL_HEAD_PATCH", "1") == "1":
            from .prefill_trace import KVHeadPatch

            self.head_patch = KVHeadPatch(dev)
        self.timer = None  # optional callable(name) for per-op timing (tests)
        # traced one-row passes (tt/prefill_trace.py); off by default until it passes test_prefill and test_generator
        self.tracer = None
        if os.environ.get("GEMMA4_PREFILL_TRACE", "0") == "1" and getattr(self.w, "lm_head", None) is not None:
            from .prefill_trace import PrefillTracer

            self.tracer = PrefillTracer(self)

    # ------------------------------------------------------------------ helpers
    def _vec(self, t):
        t = t.float().reshape(1, 1, -1, TILE)
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=DRAM
        )

    def _i32(self, t):
        return ttnn.from_torch(
            t.to(torch.int32).contiguous(),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev,
            memory_config=DRAM,
        )

    def _t(self, name):
        if self.timer is not None:
            self.timer(name)

    def _sdpa_prog(self, full, rows):
        """SDPA program: K chunk fixed per layer kind, so a row's result does not depend on the pass (outputs are
        bit-identical across Q chunk sizes: prefill_sdpa_sweep.py). Q chunk by the rows of the call, so that
        heads x Q chunks fill the grid: 512 rows at 4K-32K run 1.6-1.8x faster at Q 64 than at 128 (sliding 256)."""
        qmax, kc = self.sdpa_chunks[full]
        qc = qmax
        while qc > 64 and (rows % qc or (rows // qc) * self.cfg.n_heads < self.grid.x * self.grid.y):
            qc //= 2
        if rows % qc:
            qc = 32
        key = (full, qc)
        if key not in self._sdpa_progs:
            self._sdpa_progs[key] = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=qc,
                k_chunk_size=kc,
                exp_approx_mode=self.sdpa_exp_approx,
            )
        return self._sdpa_progs[key]

    def _sdpa(self, full, *args, **kw):
        if not (full and self.sdpa_fp32_state):
            return ttnn.transformer.chunked_scaled_dot_product_attention(*args, **kw)
        old = os.environ.get("TTNN_NANBEIGE_PRECISION")
        os.environ["TTNN_NANBEIGE_PRECISION"] = "1"
        try:
            return ttnn.transformer.chunked_scaled_dot_product_attention(*args, **kw)
        finally:
            if old is None:
                del os.environ["TTNN_NANBEIGE_PRECISION"]
            else:
                os.environ["TTNN_NANBEIGE_PRECISION"] = old

    def _mm_program(self, M, K, N, act=None):
        if os.environ.get("GEMMA4_PREFILL_MM_AUTO") == "1":
            return None
        return mm_program(M, K, N, self.grid.x, self.grid.y, act=act)

    def _mm(self, a, b, dtype=ttnn.bfloat16, act=None):
        M, K, N = a.shape[-2], a.shape[-1], b.shape[-1]
        if (
            self.pmm is not None
            and M <= self.pmm_max_m
            and M % 32 == 0
            and N <= 16384
            and dtype == ttnn.bfloat16
            and a.dtype == ttnn.bfloat16
            and b.dtype == ttnn.bfloat8_b
            and all(d == 1 for d in list(a.shape)[:-2])
            and not a.is_sharded()
            and a.memory_config().buffer_type == ttnn.BufferType.DRAM
            and self.pmm.supports(K, N)
            and (act is None or not self.gelu_approx)
            and os.environ.get("GEMMA4_PREFILL_MM_AUTO") != "1"
        ):
            return self.pmm(a, b, act=None if act is None else ACT_GELU)
        pc = self._mm_program(a.shape[-2], a.shape[-1], b.shape[-1], act=act)
        assert act is None or pc is not None, "fused activation needs an explicit program"
        if pc is not None:
            return ttnn.matmul(
                a, b, memory_config=DRAM, dtype=dtype, compute_kernel_config=self.mm_cfg, program_config=pc
            )
        return ttnn.matmul(
            a,
            b,
            memory_config=DRAM,
            dtype=dtype,
            compute_kernel_config=self.mm_cfg,
            core_grid=ttnn.CoreGrid(y=self.grid.y, x=self.grid.x),
        )

    @staticmethod
    def _to_cache_dtype(t, dtype):
        """K/V rows in the cache's dtype. bf16 cache: t itself if bf16, else rounded from fp32; bfloat8_b cache: via
        fp32 (_to_bfp8). The caller frees t when a new tensor is returned."""
        if dtype == ttnn.bfloat8_b:
            return Gemma4Prefill._to_bfp8(t)
        assert dtype == ttnn.bfloat16, f"KV cache dtype {dtype}"
        return ttnn.typecast(t, ttnn.bfloat16) if t.dtype != ttnn.bfloat16 else t

    @staticmethod
    def _to_bfp8(t):
        """bf16 -> bfloat8_b without the device's bias: a direct bf16->bfp8 typecast (and any packer bfp8 output)
        rounds magnitudes up (+0.28% least-squares gain measured, scripts/probe/bfp8_conv_probe.py); fp32->bfp8 is
        unbiased, and bf16->fp32 is exact."""
        if t.dtype == ttnn.float32:
            return ttnn.typecast(t, ttnn.bfloat8_b)
        t32 = ttnn.typecast(t, ttnn.float32)
        out = ttnn.typecast(t32, ttnn.bfloat8_b)
        ttnn.deallocate(t32)
        return out

    def _norm(self, x, weight=None):
        return ttnn.rms_norm(
            x, epsilon=self.cfg.eps, weight=weight, memory_config=DRAM, compute_kernel_config=self.norm_cfg
        )

    def _whole_fill_table(self, segs, tables, rows):
        """Device fill table [1, rows/32] covering every padded row of the pass (segments in src order), or None when
        a segment has no whole-segment table (no spare block, or a traced pass)."""
        if not all(tb.get("fill_whole") is not None and not tb.get("dev") for tb in tables):
            return None
        if self.head_patch is None and any(tb["head"] is not None for tb in tables):
            return None  # the slice/where restore needs the per-segment fill
        key = tuple(id(tb) for tb in tables)
        t = self._whole_tabs.get(key)
        if t is None:
            order = sorted(range(len(segs)), key=lambda j: segs[j].off)
            parts, off = [], 0
            for j in order:
                assert segs[j].off == off, "segments are packed back to back"
                parts.append(tables[j]["fill_whole"])
                off += segs[j].P
            assert off == rows, (off, rows)
            t = self._i32(torch.cat(parts)[None])
            self._whole_tabs[key] = t
        return t

    def _views_for(self, kv_i, full):
        """(sdpa K, sdpa V, fill K, fill V, block size): fill views use 32-token blocks."""
        key = (id(kv_i[0]), id(kv_i[1]))
        v = self._views.get(key)
        if v is None:
            k, vv = kv_i
            nb, h, bs, d = k.shape
            if bs == TILE:
                fk, fv = k, vv
            else:
                assert h == 1, "a block of several KV heads cannot be split into 32-token blocks"
                shape = (nb * (bs // TILE), 1, TILE, d)
                fk, fv = ttnn.experimental.view(k, shape), ttnn.experimental.view(vv, shape)
            v = (k, vv, fk, fv, bs)
            self._views[key] = v
        return v

    # --------------------------------------------------------------- scheduling
    def _segments(self, starts, ends):
        """Cut rows into segments and pack them into passes of at most self.chunk padded rows."""
        todo = []
        for r, (s, e) in enumerate(zip(starts, ends)):
            s, e = int(s), int(e)
            if e <= s:
                continue
            todo.append([r, s - s % self.align, s, e])
        passes = []
        while todo:
            cur, used = [], 0
            nxt = []
            for item in todo:
                r, c0, s, e = item
                room = self.chunk - used
                if room < self.align:
                    nxt.append(item)
                    continue
                n = e - c0
                # a final piece is a whole number of ALIGN rows (its start is self.align-aligned)
                P = -(-_bucket(n, self.chunk) // ALIGN) * ALIGN
                if P > room:
                    if not cur:
                        P = room
                    elif n > room:  # take a full-room piece of a long row
                        P = room - room % self.align
                    else:
                        nxt.append(item)
                        continue
                take = min(n, P)
                if take < n:
                    take = P  # a non-final piece is a whole number of self.align rows
                seg = Segment(row=r, c0=c0, P=P, start=s, end=c0 + take, off=used, last=(c0 + take == e))
                cur.append(seg)
                used += P
                if not seg.last:
                    nxt.append([r, c0 + take, c0 + take, e])
            # a row's next piece depends on this pass's cache writes: keep it for a later pass
            passes.append(cur)
            todo = nxt
        return passes

    # ------------------------------------------------------------------- tables
    def _row_table(self, page_tables, layout, layer, row):
        """Torch page table [W] of `row` for `layer`'s KV group."""
        if isinstance(page_tables, dict):
            return page_tables["full" if self.cfg.is_full(layer) else "sliding"][row]
        return page_tables[layout.layer_group[layer]][row]

    def _sdpa_geoms(self, c0, P, bs, window):
        """SDPA calls of a segment at c0 with P padded rows: [(q0, q1, first table block, table width, chunk start)].

        One call per query part [q0, q1) (sliding layers: parts of `sliding_qsplit` rows when set), over native blocks
        covering [base, c0 + q1). Sliding layers start the table at `base` (a multiple of the alignment, at most
        window + align before the part), so the kernel walks only keys the window reaches. The table width is a power
        of two (>= 32), so a program serves a class of positions; it is part of the SDPA program key."""
        qs = P
        if window is not None and self.sliding_qsplit:
            qs = self.sliding_qsplit
        out = []
        for q0 in range(0, P, qs):
            q1 = min(P, q0 + qs)
            base = 0
            if window is not None and self.sliding_shift:
                base = max(0, (c0 + q0 - window) // self.align * self.align)
            b0 = base // bs
            need = -(-(c0 + q1) // bs) - b0
            width = _pow2_at_least(need)
            if self.flex_start:
                width = max(width, 8)  # the flexible-start kernel reads whole 32-byte table rows
            out.append((q0, q1, b0, width, c0 + q0 - base))
        return out

    def _seg_tables(self, seg, pt, bs, window=None, spare=None):
        """Device tables for one segment of one KV group: fill (32-token blocks), restore head, SDPA.

        window: sliding layers start the SDPA table at `base` (a multiple of the alignment, at most window + align
        before c0), so the kernel walks only keys the window can reach; positions are translation invariant."""
        f = bs // TILE
        pt = pt.to(torch.int64)
        n_alloc = -(-seg.end // bs)  # blocks the row owns up to its last real position of this segment
        assert pt.shape[0] >= n_alloc, f"page table too short: {pt.shape[0]} blocks < {n_alloc}"
        # fill: 32-token blocks covering [c0, ceil(end/32)*32)
        t0, t1 = seg.c0 // TILE, -(-seg.end // TILE)
        sub = torch.arange(t0, t1)
        fill = pt[sub // f] * f + sub % f
        head = None
        if seg.start > seg.c0:
            h1 = -(-seg.start // TILE)
            head = fill[: h1 - t0]
        # SDPA: one call per query part (_sdpa_geoms); table entries past the row's allocation point at a valid block
        parts = []
        for q0, q1, b0, width, start in self._sdpa_geoms(seg.c0, seg.P, bs, window):
            sd = torch.empty(width, dtype=torch.int64)
            n_own = min(n_alloc, b0 + width) - b0
            sd[:n_own] = pt[b0 : b0 + n_own]
            sd[n_own:] = pt[n_alloc - 1]
            if self.flex_start:
                start = self._i32(torch.tensor([start]))
            parts.append((q0, q1, self._i32(sd[None]), start))
        whole = None
        if spare is not None:  # fill table of the whole padded segment: padding tiles go to the spare block
            whole = torch.full((seg.P // TILE,), int(spare), dtype=torch.int64)
            whole[: fill.shape[0]] = fill
        return {
            "fill_whole": whole,
            "fill": self._i32(fill[None]),
            "fill_len": int(fill.shape[0]) * TILE,
            "head_ids": head,
            "head": self._i32(head[None]) if head is not None else None,
            "sdpa_parts": parts,
        }

    # ------------------------------------------------------------------- rope
    def _rope_host(self, positions):
        """Torch cos/sin [1, 1, M, hd] per layer kind (False: sliding, True: full) at `positions`."""
        out = {}
        for full in (False, True):
            hd = self.cfg.fa_head_dim if full else self.cfg.sl_head_dim
            cos, sin = rope_cos_sin(self.cfg, full, positions)  # [M, n_rot]
            n_rot = cos.shape[1]
            if n_rot < hd // 2:  # proportional RoPE: remaining frequencies are zero
                pad = hd // 2 - n_rot
                cos = torch.cat([cos, torch.ones(cos.shape[0], pad)], 1)
                sin = torch.cat([sin, torch.zeros(sin.shape[0], pad)], 1)
            out[full] = (torch.cat([cos, cos], 1)[None, None], torch.cat([sin, sin], 1)[None, None])
        return out

    def pf_qkv_rows(self, rows):
        """Whether a pass of `rows` rows runs the fused q/k/v epilogue (fp32 rope tables)."""
        return self.pf_qkv is not None and rows >= self.pf_qkv_min_rows

    def _rope(self, positions):
        # the fused q/k/v epilogue reads fp32 tables (exact HF cos/sin)
        dt = ttnn.float32 if self.pf_qkv_rows(len(positions)) else self.qkv_dtype
        kw = dict(dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)
        return {full: tuple(ttnn.from_torch(t, **kw) for t in cs) for full, cs in self._rope_host(positions).items()}

    # ------------------------------------------------------------------ layer
    def layer(self, i, x, segs, kv_i, tables, rope):
        """One decoder layer on the pass activation x [1, 1, M, hidden] (residual dtype). Writes K/V of every
        segment into the paged cache. tables: per segment, the dict of _seg_tables for this layer's group."""
        cfg = self.cfg
        L = self.w.layers[i]
        V = self.vec[i]
        full = cfg.is_full(i)
        hd = cfg.head_dim(i)
        nkv = cfg.kv_heads(i)
        nq = cfg.n_heads

        pfn = self.pf_norm
        nxt, self._next_xn = self._next_xn, None
        if pfn is not None and nxt is not None and nxt[0] is x:
            xn = nxt[1]  # the previous layer's residual op normed x already
        else:
            if nxt is not None:
                ttnn.deallocate(nxt[1])
            if pfn is not None:
                xn = pfn.plain(x)
            else:
                xn = self._norm(x)
                if xn.dtype != ttnn.bfloat16:
                    xn = ttnn.typecast(xn, ttnn.bfloat16)
        self._t("norm_in")
        q = self._mm(xn, L["wq"], dtype=self.qkv_dtype)
        k = self._mm(xn, L["wk"], dtype=self.qkv_dtype)
        kv_dtype = kv_i[0].dtype  # the cache's dtype (bf16 or bfloat8_b)
        # fused epilogue: fp32 rope tables mark a pass that uses it (pf_qkv_rows; the pf_qkv path keeps bf16 q/k/v)
        if self.pf_qkv is not None and rope[full][0].dtype == ttnn.float32 and kv_dtype == ttnn.bfloat16:
            v = k if full else self._mm(xn, L["wv"], dtype=self.qkv_dtype)
            self._t("qkv_mm")
            ttnn.deallocate(xn)
            cos, sin = rope[full]
            G = self.qkv_g[i]
            qr, k8, v8 = self.pf_qkv(q, k, v, G["q_norm"], G["k_norm"], cos, sin, nq, nkv, hd)
            for t in (q, k) if full else (q, k, v):
                ttnn.deallocate(t)
            self._t("qkv_epilogue")
            return self._attn_ffn(i, x, segs, kv_i, tables, qr, k8, v8)
        if full:
            self._t("qkv_mm")
            ttnn.deallocate(xn)
            qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(
                q, k, num_heads=nq, num_kv_heads=nkv, transpose_k_heads=False, kv_tied=True, memory_config=DRAM
            )
            ttnn.deallocate(k)
        else:
            v = self._mm(xn, L["wv"], dtype=self.qkv_dtype)
            self._t("qkv_mm")
            ttnn.deallocate(xn)
            kvc = ttnn.concat([k, v], dim=-1, memory_config=DRAM)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(
                q, kvc, num_heads=nq, num_kv_heads=nkv, transpose_k_heads=False, memory_config=DRAM
            )
            ttnn.deallocate(kvc)
        ttnn.deallocate(q)
        self._t("heads")
        qn = self._norm(qh, V["q_norm"])
        ttnn.deallocate(qh)
        kn = self._norm(kh, V["k_norm"])
        ttnn.deallocate(kh)
        vn = self._norm(vh)
        ttnn.deallocate(vh)
        self._t("qkv_norm")
        cos, sin = rope[full]
        cast_cs = cos.dtype != qn.dtype  # fp32 tables of the fused epilogue (bfloat8_b cache falls back here)
        if cast_cs:
            cos, sin = ttnn.typecast(cos, qn.dtype), ttnn.typecast(sin, qn.dtype)
        qr = ttnn.experimental.rotary_embedding_hf(qn, cos, sin, memory_config=DRAM)
        ttnn.deallocate(qn)
        if qr.dtype != ttnn.bfloat16:
            q16 = ttnn.typecast(qr, ttnn.bfloat16)
            ttnn.deallocate(qr)
            qr = q16
        kr = ttnn.experimental.rotary_embedding_hf(kn, cos, sin, memory_config=DRAM)
        ttnn.deallocate(kn)
        if cast_cs:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        self._t("rope")
        k8 = self._to_cache_dtype(kr, kv_dtype)
        if k8 is not kr:
            ttnn.deallocate(kr)
        v8 = self._to_cache_dtype(vn, kv_dtype)
        if v8 is not vn:
            ttnn.deallocate(vn)
        self._t("kv_cast")
        return self._attn_ffn(i, x, segs, kv_i, tables, qr, k8, v8)

    def _attn_ffn(self, i, x, segs, kv_i, tables, qr, k8, v8):
        """Rest of layer i from the attention inputs: K/V fill, SDPA, o projection, residual norms, MLP."""
        cfg = self.cfg
        L = self.w.layers[i]
        V = self.vec[i]
        full = cfg.is_full(i)
        hd = cfg.head_dim(i)
        nkv = cfg.kv_heads(i)
        nq = cfg.n_heads
        pfn = self.pf_norm
        kc, vc, fk, fv, bs = self._views_for(kv_i, full)
        multi = len(segs) > 1
        outs = []
        whole_tab = self._whole_fill_table(segs, tables, int(k8.shape[2]))
        for seg, tb in zip(segs, tables):
            for src, cache in ((k8, fk), (v8, fv)):
                if tb.get("dev"):  # traced pass (prefill_trace.py): whole segment, rows below start kept first
                    assert not multi
                    self.tracer.patch(src, cache, tb["fill"], tb["keep"], min(self.align, seg.P) // TILE)
                    ttnn.experimental.paged_fill_cache(cache, src, tb["fill"], batch_idx=0)
                    continue
                if tb["head"] is not None and self.head_patch is not None:
                    # rows below the start in the segment's first tiles take the cache's values, then one fill
                    self.head_patch(src, cache, tb["head"], tb["keep_dev"], tb["head_ids"].shape[0], off=seg.off)
                if whole_tab is not None:
                    continue  # filled below, all segments at once
                if multi or tb["fill_len"] < seg.P:
                    part = ttnn.slice(
                        src, (0, 0, seg.off, 0), (1, nkv, seg.off + tb["fill_len"], hd), memory_config=DRAM
                    )
                else:
                    part = src
                if tb["head"] is not None and self.head_patch is None:
                    self._restore_fill(cache, part, tb, nkv, hd)
                else:
                    ttnn.experimental.paged_fill_cache(cache, part, tb["fill"], batch_idx=0)
                if part is not src:
                    ttnn.deallocate(part)
        if whole_tab is not None:
            ttnn.experimental.paged_fill_cache(fk, k8, whole_tab, batch_idx=0)
            ttnn.experimental.paged_fill_cache(fv, v8, whole_tab, batch_idx=0)
        ttnn.deallocate(k8)
        ttnn.deallocate(v8)
        self._t("kv_fill")
        for seg, tb in zip(segs, tables):
            parts = tb["sdpa_parts"]
            for q0, q1, table, start in parts:
                whole = not multi and len(parts) == 1
                qs = (
                    qr
                    if whole
                    else ttnn.slice(qr, (0, 0, seg.off + q0, 0), (1, nq, seg.off + q1, hd), memory_config=DRAM)
                )
                dev_start = isinstance(start, ttnn.Tensor)  # traced pass: start read on device
                a = self._sdpa(
                    full,
                    qs,
                    kc,
                    vc,
                    table,
                    None if dev_start else start,
                    chunk_start_idx_tensor=start if dev_start else None,
                    scale=1.0,
                    sliding_window_size=None if full else cfg.window,
                    program_config=self._sdpa_prog(full, q1 - q0),
                    compute_kernel_config=self.sdpa_cfg[full],
                    memory_config=DRAM,
                )
                if not whole:
                    ttnn.deallocate(qs)
                outs.append(a)
        multi = len(outs) > 1
        ttnn.deallocate(qr)
        attn = ttnn.concat(outs, dim=2, memory_config=DRAM) if multi else outs[0]
        if multi:
            for a in outs:
                ttnn.deallocate(a)
        self._t("sdpa_full" if full else "sdpa_sliding")
        attn = ttnn.experimental.nlp_concat_heads(attn, memory_config=DRAM)
        self._t("concat_heads")
        o = self._mm(attn, L["wo"])
        ttnn.deallocate(attn)
        self._t("o_mm")
        if pfn is not None:
            x2, hn = pfn.residual(o, x, self.gtile[i]["post_attn"])
            ttnn.deallocate(o)
            ttnn.deallocate(x)
        else:
            o2 = self._norm(o, V["post_attn"])
            ttnn.deallocate(o)
            x2 = ttnn.add(x, o2, dtype=self.res_dtype, memory_config=DRAM)
            ttnn.deallocate(o2)
            ttnn.deallocate(x)
            hn = self._norm(x2)
            if hn.dtype != ttnn.bfloat16:
                hn = ttnn.typecast(hn, ttnn.bfloat16)
        self._t("norm_mid")
        # GELU (exact) fused into the gate matmul's packer stage: the multiply after it is a plain product
        g = self._mm(hn, L["wg"], act=self.gelu_act if self.gelu_fused else None)
        u = self._mm(hn, L["wu"])
        ttnn.deallocate(hn)
        self._t("gate_up_mm")
        a = ttnn.multiply(
            g,
            u,
            input_tensor_a_activations=[] if self.gelu_fused else [self.gelu_act],
            memory_config=DRAM,
        )
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        self._t("gelu_mul")
        d = self._mm(a, L["wd"])
        ttnn.deallocate(a)
        self._t("down_mm")
        if pfn is not None:
            last = i == self.n_layers - 1
            x4, xn_next = pfn.residual(d, x2, self.gtile[i]["post_ff"], float(L["scalar"]), want_n=not last)
            ttnn.deallocate(d)
            ttnn.deallocate(x2)
            if xn_next is not None:
                self._next_xn = (x4, xn_next)
            self._t("norm_out_res")
            return x4
        d2 = self._norm(d, V["post_ff"])
        ttnn.deallocate(d)
        if self.fuse_scale:
            # (x2 + d2) * layer scalar as one op: the scalar is the add's packer-side SFPU multiply, bit-identical to
            # the separate multiply (scripts/probe/prefill_eltwise_probe.py)
            act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, float(L["scalar"]))]
            x4 = ttnn.add(x2, d2, dtype=self.res_dtype, memory_config=DRAM, activations=act)
            ttnn.deallocate(d2)
            ttnn.deallocate(x2)
        else:
            x3 = ttnn.add(x2, d2, dtype=self.res_dtype, memory_config=DRAM)
            ttnn.deallocate(d2)
            ttnn.deallocate(x2)
            x4 = ttnn.multiply(x3, float(L["scalar"]), memory_config=DRAM)
            ttnn.deallocate(x3)
        self._t("norm_out_res")
        return x4

    def _restore_fill(self, cache, part, tb, nkv, hd):
        """Fill `part` (K or V of positions c0..) and restore the cached rows below `start` in its head tiles."""
        ids = tb["head_ids"]
        n = int(ids.shape[0])
        cached = [
            ttnn.slice(cache, (int(b), 0, 0, 0), (int(b) + 1, nkv, TILE, hd), memory_config=DRAM) for b in ids.tolist()
        ]
        # cache view [B, nkv, 32, hd] -> blocks are [1, nkv, 32, hd]; stack along the sequence
        old = cached[0] if n == 1 else ttnn.concat(cached, dim=2, memory_config=DRAM)
        new = ttnn.slice(part, (0, 0, 0, 0), (1, nkv, n * TILE, hd), memory_config=DRAM)
        mask = self._head_mask(tb["keep"], n, nkv, hd)
        old16 = ttnn.typecast(old, ttnn.float32)
        new16 = ttnn.typecast(new, ttnn.float32)
        merged = ttnn.typecast(ttnn.where(mask, old16, new16), cache.dtype)
        ttnn.experimental.paged_fill_cache(cache, part, tb["fill"], batch_idx=0)
        ttnn.experimental.paged_fill_cache(cache, merged, tb["head"], batch_idx=0)
        for t in cached + [old, new, old16, new16, merged, mask]:
            if t.is_allocated():
                ttnn.deallocate(t)

    def _head_mask(self, keep, n, nkv, hd):
        m = torch.zeros(1, nkv, n * TILE, hd)
        m[:, :, :keep] = 1.0
        return ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

    # ------------------------------------------------------------------ passes
    def run_pass(self, tokens, segs, page_tables, kv, layout, layers=None, x_in=None, taps=None):
        """Embedding + layers for one pass. Returns the residual [1, 1, M, hidden]."""
        M = sum(s.P for s in segs)
        pos = torch.cat([torch.arange(s.c0, s.c0 + s.P) for s in segs])
        if x_in is None:
            ids = torch.zeros(1, M, dtype=torch.int32)
            for s in segs:
                n = s.n_real
                ids[0, s.off : s.off + n] = tokens[s.row, s.c0 : s.end].to(torch.int32)
            ids_tt = ttnn.from_torch(
                ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=DRAM
            )
            x = ttnn.embedding(ids_tt, self.w.embed, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(ids_tt)
            x = ttnn.reshape(x, (1, 1, M, self.cfg.hidden))
            if self.res_dtype != ttnn.bfloat16:
                x = ttnn.typecast(x, self.res_dtype)
        else:
            x = x_in
        self._t("embed")
        # Per-pass state (rope tables, segment tables, whole-pass fill tables) is released in `finally`: a pass that
        # raises (a program-cache miss while decode traces live, retried by Gemma4Generator._guarded) must not leave
        # entries behind. _whole_tabs is keyed by id() of this pass's table dicts; a stale entry whose id is reused by
        # a table dict of the retried pass hands that layer the fill table of another KV group (or segment), which
        # writes its K/V into the wrong blocks (served resume after a mid-pass miss: logits pcc 0.81).
        self._release_pass_state()
        rope = self._rope(pos)
        tab_cache = {}
        try:
            return self._run_layers(x, segs, page_tables, kv, layout, layers, taps, rope, tab_cache)
        finally:
            for c, s_ in rope.values():
                ttnn.deallocate(c)
                ttnn.deallocate(s_)
            for tb in tab_cache.values():
                for k in ("fill", "head", "keep_dev"):
                    if tb.get(k) is not None:
                        ttnn.deallocate(tb[k])
                for part in tb["sdpa_parts"]:
                    ttnn.deallocate(part[2])
                    if isinstance(part[3], ttnn.Tensor):
                        ttnn.deallocate(part[3])
            self._release_pass_state()

    def _release_pass_state(self):
        for t in self._whole_tabs.values():
            ttnn.deallocate(t)
        self._whole_tabs = {}

    def _run_layers(self, x, segs, page_tables, kv, layout, layers, taps, rope, tab_cache):
        layer_ids = range(self.n_layers) if layers is None else layers
        for i in layer_ids:
            per_seg = []
            for s in segs:
                pt = self._row_table(page_tables, layout, i, s.row)
                bs = kv[i][0].shape[2]
                full_i = self.cfg.is_full(i)
                key = (s.row, s.c0, bs, full_i, pt.data_ptr() if hasattr(pt, "data_ptr") else id(pt))
                if key not in tab_cache:
                    spare = None
                    nb_cache = kv[i][0].shape[0]
                    if self.whole_fill and layout is not None and nb_cache > layout.num_blocks:
                        spare = nb_cache * (bs // TILE) - 1  # last 32-token block of the spare block(s)
                    tb = self._seg_tables(s, pt, bs, None if full_i else self.cfg.window, spare=spare)
                    tb["keep"] = s.start - s.c0
                    if tb["head"] is not None and self.head_patch is not None:
                        tb["keep_dev"] = self._i32(torch.tensor([[tb["keep"]] + [0] * 7]))
                    tab_cache[key] = tb
                per_seg.append(tab_cache[key])
            x = self.layer(i, x, segs, kv[i], per_seg, rope)
            if taps is not None:
                taps(i, x)
        return x

    def select_rows(self, x, picks, rows_out, sel_tt=None):
        """Rows `picks` [(out_row, act_row)] of x [1,1,M,H] -> [1,1,rows_out,H] (exact one-hot matmul); sel_tt: the
        one-hot [1, 1, rows_out, M] already on device (kept)."""
        M = x.shape[2]
        own = sel_tt is None
        if own:
            sel = torch.zeros(1, 1, rows_out, M)
            for o, a in picks:
                sel[0, 0, o, a] = 1.0
            sel_tt = ttnn.from_torch(
                sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM
            )
        xb = ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x
        h = ttnn.matmul(sel_tt, xb, memory_config=DRAM, dtype=ttnn.float32, compute_kernel_config=self.sel_cfg)
        if own:
            ttnn.deallocate(sel_tt)
        if xb is not x:
            ttnn.deallocate(xb)
        return h

    def head(self, h):
        """Final norm (weight folded into the LM head), LM head, softcap: [1,1,R,H] -> [1,1,R,vocab] bf16."""
        hn = self._norm(h)
        if hn.dtype != ttnn.bfloat16:
            hn = ttnn.typecast(hn, ttnn.bfloat16)
        logits = self._mm(hn, self.w.lm_head)
        ttnn.deallocate(hn)
        sc = self.cfg.softcap
        t = ttnn.tanh(ttnn.multiply(logits, 1.0 / sc, memory_config=DRAM), memory_config=DRAM)
        ttnn.deallocate(logits)
        out = ttnn.multiply(t, sc, memory_config=DRAM)
        ttnn.deallocate(t)
        return out

    def forward(self, tokens, starts, ends, page_tables, kv, layout=None):
        """Gemma4Core.prefill: logits of each row's last computed token, [1, 1, rows padded to 32, vocab] bf16.

        page_tables: one torch int32 table per KV group ([rows, W], groups as in `layout`), or a dict
        {"full": [rows, W], "sliding": [rows, W]} when every layer of a kind shares one table (tests)."""
        if self.tracer is not None:
            out = self.tracer.forward(tokens, starts, ends, page_tables, kv, layout)
            if out is not None:
                return out
        tokens = torch.as_tensor(tokens)
        if tokens.dim() == 1:
            tokens = tokens[None]
        rows = len(starts)
        R = max(TILE, -(-rows // TILE) * TILE)
        acc = None
        for segs in self._segments(starts, ends):
            x = self.run_pass(tokens, segs, page_tables, kv, layout)
            picks = [(s.row, s.off + s.n_real - 1) for s in segs if s.last]
            if picks:
                h = self.select_rows(x, picks, R)
                if acc is None:
                    acc = h
                else:
                    acc2 = ttnn.add(acc, h, memory_config=DRAM)
                    ttnn.deallocate(acc)
                    ttnn.deallocate(h)
                    acc = acc2
            ttnn.deallocate(x)
        if acc is None:
            acc = ttnn.zeros(
                (1, 1, R, self.cfg.hidden),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.dev,
                memory_config=DRAM,
            )
        out = self.head(acc)
        ttnn.deallocate(acc)
        return out

    def warmup(self, kv, layout, capture_now=False):
        """Compile (capture_now: and capture) the traced passes (GEMMA4_PREFILL_TRACE=1), and with
        the eager one-row passes (warmup_eager; GEMMA4_PREFILL_WARM_EAGER=0 skips them). P29: 3 s at startup with a warm
        JIT cache (about 70 s more once per new JIT cache or snapshot path, compiles a served prefill would otherwise
        pay); served one-row
        prefills of those shapes then never miss (miss_real: 0 of 6 resumes retried, 6 of 6 without it)."""
        if self.tracer is not None:
            self.tracer.warmup(kv, layout, capture_now=capture_now)
        if os.environ.get("GEMMA4_PREFILL_WARM_EAGER", "1") == "1" and layout is not None:
            n_pass, n_hp, n_sdpa, sec = self.warmup_eager(kv, layout)
            print(
                f"Gemma4Prefill.warmup_eager: {n_pass} passes, {n_hp} head-patch and {n_sdpa} SDPA programs "
                f"(max_seq_len {getattr(layout, 'max_seq_len', None)}) in {sec:.1f} s",
                flush=True,
            )

    def warmup_eager(self, kv, layout):
        """Compile the eager prefill programs of every one-row pass length (the _bucket sizes up to the chunk), so a
        served one-row prefill of those shapes does not miss the program cache after the decode traces are captured
        (each miss releases and recaptures them and reruns the prefill). One aligned pass per length, with every
        page-table entry at the KV pool's spare block (K/V writes land only there; outputs are discarded), then the
        head-patch program of every unaligned start class (1 .. align/32 head tiles) per length and layer kind,
        called directly on a zero tensor (the only program an unaligned start adds), then the SDPA program of every
        (layer kind, query rows, page-table width) class a segment of those lengths reaches at any aligned start up
        to the layout's max_seq_len (the width is a power of two of the prefix blocks: full layers grow with the
        position, sliding layers with the window), called directly with chunk start 0 and the spare block in every
        table entry. Not covered: multi-row passes whose segments take other lengths, which compile on first use.
        Returns (passes, head-patch programs, SDPA programs, seconds)."""
        import time

        t0 = time.perf_counter()
        spare = {}
        for i in range(self.n_layers):
            spare.setdefault(layout.layer_group[i], int(kv[i][0].shape[0]) - 1)
        tables = []
        for g, grp in enumerate(layout.groups):
            w = -(-self.chunk // grp.block_size) + 1
            tables.append(torch.full((1, w), spare.get(g, 0), dtype=torch.int32))
        lens = sorted({-(-_bucket(n, self.chunk) // ALIGN) * ALIGN for n in range(1, self.chunk + 1, 32)})
        tokens = torch.zeros(1, self.chunk, dtype=torch.int64)
        for P in lens:
            ttnn.deallocate(self.forward(tokens[:, :P], [0], [P], tables, kv, layout))
        n_hp = 0
        if self.head_patch is not None:
            kinds = {}
            for i in range(self.n_layers):
                kinds.setdefault(self.cfg.is_full(i), i)
            keep = self._i32(torch.zeros(1, 8))
            for full, i in kinds.items():
                fk = self._views_for(kv[i], full)[2]
                nkv, hd = self.cfg.kv_heads(i), self.cfg.head_dim(i)
                spare_t = int(fk.shape[0]) - 1  # a 32-token block of the spare block
                for P in lens:
                    src = ttnn.zeros(
                        (1, nkv, P, hd), dtype=fk.dtype, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM
                    )
                    for nj in range(1, min(self.align, P) // TILE + 1):
                        tab = self._i32(torch.full((1, nj), spare_t))
                        self.head_patch(src, fk, tab, keep, nj, off=0)
                        ttnn.deallocate(tab)
                        n_hp += 1
                    ttnn.deallocate(src)
            ttnn.deallocate(keep)
        n_sdpa = self._warm_sdpa(kv, layout, lens)
        ttnn.synchronize_device(self.dev)
        return len(lens), n_hp, n_sdpa, time.perf_counter() - t0

    def sdpa_classes(self, lens, max_len, bs_of):
        """{(full, rows, width)}: SDPA program classes of one-row segments of `lens` rows at every aligned start below
        max_len (bs_of[full]: KV block size of the layer kind)."""
        keys = set()
        for full in (False, True):
            window = None if full else self.cfg.window
            for c0 in range(0, max_len, self.align):
                # a segment's padded length is at most the bucket of the tokens left before max_len
                cap = -(-_bucket(max_len - c0, self.chunk) // ALIGN) * ALIGN
                for P in lens:
                    if P > cap:
                        continue
                    for q0, q1, _b0, width, _st in self._sdpa_geoms(c0, P, bs_of[full], window):
                        keys.add((full, q1 - q0, width))
        return keys

    def _warm_sdpa(self, kv, layout, lens):
        if not self.flex_start:  # a host chunk start is a program argument: nothing position-free to warm
            return 0
        layer_of = {}
        for i in range(self.n_layers):
            layer_of.setdefault(self.cfg.is_full(i), i)
        views = {full: self._views_for(kv[i], full) for full, i in layer_of.items()}
        max_len = int(getattr(layout, "max_seq_len", 0) or self.chunk)
        keys = sorted(self.sdpa_classes(lens, max_len, {full: v[4] for full, v in views.items()}))
        start = self._i32(torch.tensor([0]))
        q_by_shape = {}
        for full, rows, width in keys:
            kc, vc = views[full][0], views[full][1]
            hd = self.cfg.head_dim(layer_of[full])
            q = q_by_shape.get((full, rows))
            if q is None:
                for t in q_by_shape.values():
                    ttnn.deallocate(t)
                q_by_shape = {}
                q = ttnn.zeros(
                    (1, self.cfg.n_heads, rows, hd),
                    dtype=self.qkv_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.dev,
                    memory_config=DRAM,
                )
                q_by_shape[(full, rows)] = q
            table = self._i32(torch.full((1, width), int(kc.shape[0]) - 1))  # the spare block
            a = self._sdpa(
                full,
                q,
                kc,
                vc,
                table,
                None,
                chunk_start_idx_tensor=start,
                scale=1.0,
                sliding_window_size=None if full else self.cfg.window,
                program_config=self._sdpa_prog(full, rows),
                compute_kernel_config=self.sdpa_cfg[full],
                memory_config=DRAM,
            )
            ttnn.deallocate(a)
            ttnn.deallocate(table)
        for t in q_by_shape.values():
            ttnn.deallocate(t)
        ttnn.deallocate(start)
        return len(keys)


def contiguous_page_tables(rows, max_len, layout, first_block=1):
    """Test helper: disjoint contiguous blocks per row and group (block 0 left as vLLM's null block).
    Returns (list of per-group tables, next free block)."""
    tables = []
    nxt = first_block
    for g in layout.groups:
        w = -(-max_len // g.block_size)
        t = torch.zeros(rows, w, dtype=torch.int32)
        for r in range(rows):
            t[r] = torch.arange(nxt, nxt + w, dtype=torch.int32)
            nxt += w
        tables.append(t)
    return tables, nxt
