# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hyper-connections of Qwen3.8-Flash-Next on Blackhole Galaxy (mesh (8, 4)).

Reference: HF Qwen4ExpTextGatedResidual. The residual stream is hc_count (4) parallel streams of hidden size H,
kept concatenated as h [1, 1, N, 4H]. Every attention / MoE block is wrapped by one module:

  pre:  x^ = per-stream RMSNorm(h) * (1 + w)
        g  = sigmoid(W_up silu(W_down x^ / 4))           (W_down 4H -> 320, W_up 320 -> 4H)
        x  = mean_s(g_s * x^_s)                           -> block input [N, H]
        inj = 2 sigmoid(W_inj x^ / 4)                     (W_inj 4H -> 4: one gain per stream and token)
  post: h_s = h_s + y * inj_s                              (y = block output [N, H]; h is the un-normed input)

The final hyper_connection_mixer is the same module without W_inj; its x feeds lm_head. These modules replace
the input / post-attention / final RMSNorms of the Qwen3.5 skeleton.

Device form (exact rewrites of the above, all scale factors are powers of two):
- The norm scale is (1 + w) / 4, which absorbs both "/ 4" and the mean (a sum of the scaled streams). It is the
  RMSNorm weight, so the scaled norm is rounded to bf16 once.
- W_down and W_inj share one matmul: W_di [4H, 352] = [W_down^T | W_inj^T | 0], split at tile boundaries.
- The per-stream gains are expanded to [N, 4H] by a matmul with E [32, 4H] (E[s, sH:(s+1)H] = 2, other rows 0),
  which also applies the factor 2; the zero-padded inject columns hit zero rows of E.

Layout: activations replicated on the 4 columns of a mesh row (each row holds its own tokens), as for the
GDN / attention / MoE blocks; weights replicated on all 32 chips. Same code for prefill (N = S) and decode
(N = users).

With fused=True (QWEN38_FUSED_HC, tt/run_config.py), a decode step (one tile row) runs the read as two programs
(tt/fused/hc_read.py: norm, W_di, act and gains, then gate and stream sum; the chain's rounding points, not its summation
order) and the write as one (tt/fused/hc_write.py, bitwise equal to the chain below). A prefill runs the same fused
write (any number of tile rows) with fused_prefill (QWEN38_FUSED_HC_PREFILL), and in the read the stream norms
(tt/fused/hc_stream_norm.py), the activations (tt/fused/hc_act.py) and the gate and stream sum
(tt/fused/hc_stream_sum.py) as one program each. With read_v2 on as well (QWEN38_HC_READ_V2, Task 137) a decode step's
read is one program (hc_read.hc_read_v2), bitwise the two.

Prefill and decode are told apart by shape: one tile row (N <= 32) is decode, more is prefill. That holds because the
model pads every prefill pass, prefix resumes and row-split steps included, to a multiple of PREFILL_CHUNK (128)
tokens (model.py prefill_passes, _slot_passes; row_split.py plan_row_split): a 1-token prompt or resume still runs
128 rows here. So QWEN38_FUSED_HC_PREFILL alone controls every prefill, and QWEN38_FUSED_HC every decode step
(tests/test_warm_plan.py pins the padding).
"""

import os
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.fused import hc_act, hc_read, hc_stream_norm, hc_stream_sum, hc_write
from models.demos.qwen38_flash_next.tt.fused import program as fp

TILE = ttnn.TILE_SIZE

# The down projection contracts over 4H = 10240: fp32 accumulation, full fidelity.
COMPUTE_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)
# W_di has only 11 (mixer: 10) output tiles, so its matmul gets 11 core columns whatever the program; the default
# program also steps over K = 4H in blocks of 2 tiles and is bound by those 160 steps. Wide K blocks cut it ~4x at
# decode and ~5x at 128 tokens (Blackhole, one chip).
DI_MAX_IN0_BLOCK_W = 40  # 8 K steps over 4H = 320 tiles; wider blocks gain < 1 us
DI_MAX_IN0_BLOCK_TILES = 128  # per_core_M * in0_block_w: double-buffered bf16 in0 blocks <= 512 KB of L1
# Beyond 16 tile rows per core the L1 cap narrows K blocks to <= 8 tiles and the default program is as fast
# (8192 tokens: 26 rows per core, 1297 us vs 1220 us default).
DI_MAX_PER_CORE_M = 16
MAX_FP32_DEST_TILES = 4  # fp32 dest accumulation halves the 8-tile dest
# The interleaved RMSNorm parallelises over tile rows only (one core per stream at decode). For few rows each stream
# is sliced straight into width-sharded L1 and normed on a core grid instead: (max M tiles, (x, y) core grid), the
# smallest fitting entry wins. Beyond the last entry the interleaved norm is as fast (512 tokens: 247 us both, all
# 4 streams on Blackhole) and the sharded one runs out of L1 on narrow grids.
NORM_SHARD_GRIDS = ((2, (8, 2)), (8, (10, 4)))


def _largest_divisor(n, at_most):
    return max(d for d in range(1, at_most + 1) if n % d == 0)


def di_program_config(grid, n, k):
    """Program config of the W_di projection [n, k] x [k, di_width] on a compute grid (CoreCoord): one output tile
    column per core column; one tile row (decode) multicasts in0 along a row of cores, more rows spread over the
    core rows (2D). None (the default program) for long prefill."""
    m_tiles = -(-n // TILE)
    k_tiles = k // TILE
    if m_tiles == 1:
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=_largest_divisor(k_tiles, DI_MAX_IN0_BLOCK_W),
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )
    per_core_m = -(-m_tiles // grid.y)
    if per_core_m > DI_MAX_PER_CORE_M:
        return None
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=_largest_divisor(k_tiles, min(DI_MAX_IN0_BLOCK_W, max(1, DI_MAX_IN0_BLOCK_TILES // per_core_m))),
        out_subblock_h=_largest_divisor(per_core_m, MAX_FP32_DEST_TILES),
        out_subblock_w=1,
        per_core_M=per_core_m,
        per_core_N=1,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )


def norm_sharding(grid, n, hidden):
    """(memory config, program config) of the width-sharded per-stream RMSNorm of [n, hidden] on a compute grid
    (CoreCoord), or None for the interleaved norm."""
    m_tiles = -(-n // TILE)
    width_tiles = hidden // TILE
    for max_m_tiles, (gx, gy) in NORM_SHARD_GRIDS:
        if m_tiles <= max_m_tiles:
            break
    else:
        return None
    cores = gx * gy
    if gx > grid.x or gy > grid.y or width_tiles % cores:
        return None
    block_w = width_tiles // cores
    core_range = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    shard = ttnn.ShardSpec(core_range, (m_tiles * TILE, block_w * TILE), ttnn.ShardOrientation.ROW_MAJOR)
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard)
    program_config = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=[gx, gy],
        subblock_w=_largest_divisor(block_w, MAX_FP32_DEST_TILES),
        block_h=m_tiles,
        block_w=block_w,
        inplace=False,
    )
    return memory_config, program_config


def expand_streams(x, hc_count):
    """Embedding output [1, 1, N, H] -> initial residual [1, 1, N, hc_count * H] (every stream a copy)."""
    # concat makes the same copies as ttnn.repeat, several times faster (forward_post: ~4 vs ~60 us at decode).
    return ttnn.concat([x] * hc_count, dim=-1)


_LOGGED_WRITE_PATHS = set()


def _operand(t):
    return f"{tuple(t.shape)} {t.dtype} {t.layout} {t.memory_config()}"


def _log_write_path(takes, h, y, gains):
    """Once per distinct operand set: whether the fused write took it (fused on), with each operand's shape, dtype,
    layout and memory config, so a run shows why it fell back to the chain."""
    key = (takes, _operand(h), _operand(y), _operand(gains))
    if key in _LOGGED_WRITE_PATHS:
        return
    _LOGGED_WRITE_PATHS.add(key)
    path = "fused write" if takes else "fused write NOT taken (chain)"
    logger.info(f"hyper-connection {path}: h {key[1]} | y {key[2]} | gains {key[3]}")


class HyperConnection:
    def __init__(
        self,
        mesh,
        hidden,
        hc_count,
        hc_lowrank,
        sd,
        eps=1e-6,
        combine=True,
        cache_dir=None,
        fused=False,
        fused_prefill=False,
        read_v2=False,
    ):
        """sd: HF weights relative to the module (hc_norm.weight, input_mix_weight_down.weight,
        input_mix_weight_up.weight and, with combine, block_inject_weight.weight); a lazy mapping is read only
        for uncached weights. combine=False builds the final hyper_connection_mixer (no injection).
        cache_dir: device-weight cache directory (e.g. args.layer_cache_dir(i) / "attn_hyper_connection").
        fused: the fused decode programs (tt/fused/) where they take the operands, the chain otherwise.
        fused_prefill: for a prefill (more than one tile row) the fused write (tt/fused/hc_write.py) and the read's
        stream norms and gate and stream sum (tt/fused/hc_stream_norm.py, hc_stream_sum.py).
        read_v2: with fused, a decode step's read as the merged program (hc_read.hc_read_v2) where it takes the
        operands, else programs A and B (QWEN38_HC_READ_V2, tt/run_config.py). Set before capturing a trace, like
        fused."""
        self._fused_prefill = False
        self.read_v2 = read_v2
        self.mesh = mesh
        self.norm_scale = self.norm_scale_all = None  # norm_scale_all: the fused read's (see fused)
        self.hidden = hidden
        self.hc_count = hc_count

        # TEN-83: independently configurable stream reduction.
        self.balanced_stream_reduce = os.getenv("QWEN38_BALANCED_STREAM_REDUCE", "0") == "1"
        if self.balanced_stream_reduce and self.hc_count != 4:
            raise ValueError("Balanced stream reduction requires hc_count=4, " f"got hc_count={self.hc_count}")

        self.lowrank = hc_lowrank
        self.eps = eps
        self.combine = combine
        if hidden % TILE != 0 or hc_lowrank % TILE != 0:
            raise ValueError(f"hidden {hidden} and hc_lowrank {hc_lowrank} must be tile multiples")
        if hc_count > TILE:
            raise ValueError(f"hc_count {hc_count} does not fit one tile of inject columns")
        width = hc_count * hidden
        self.di_width = hc_lowrank + (TILE if combine else 0)
        replicate = ttnn.ReplicateTensorToMesh(mesh)
        self.grid = mesh.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        cache_dir = None if cache_dir is None else Path(cache_dir)

        def cached(name, dtype):
            if cache_dir is None:
                return False
            return Path(f"{cache_dir / name}_dtype_{dtype.name}_layout_TILE.tensorbin").is_file()

        def put(make, name, dtype=ttnn.bfloat16):
            # make() builds the host tensor from the checkpoint; it is not called when the device cache exists.
            def as_tensor(t):
                return ttnn.as_tensor(
                    t,
                    dtype=dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate,
                    cache_file_name=None if cache_dir is None else str(cache_dir / name),
                )

            if cached(name, dtype):
                try:
                    return as_tensor(None)
                except Exception:  # unreadable cache file: as_tensor falls back to dumping None, rebuild below
                    pass
            return as_tensor(make().contiguous())

        def norm_scale(s):
            w = sd["hc_norm.weight"].float().view(hc_count, hidden)[s]
            return ((1.0 + w) / hc_count)[None, None, None]  # [1, 1, 1, H]

        # fp32: 1 + w needs more mantissa bits than bf16 has (HF computes it in fp32 from the bf16 weight).
        # [1, 1, 1, H] in TILE layout is the RMSNorm weight format (one tile row, padded).
        self.norm_scale = [put(lambda s=s: norm_scale(s), f"hc_norm_{s}", dtype=ttnn.float32) for s in range(hc_count)]
        self.fused = fused  # with fused: the fused read's joined norm scale (see the property)
        self.fused_prefill = fused_prefill  # it needs the joined norm scale too

        def w_di():
            w = torch.zeros(width, self.di_width)
            w[:, :hc_lowrank] = sd["input_mix_weight_down.weight"].float().T
            if combine:
                w[:, hc_lowrank : hc_lowrank + hc_count] = sd["block_inject_weight.weight"].float().T
            return w[None, None]

        # The width differs with combine: separate cache names, so a mixer never loads a combine cache.
        self.w_di = put(w_di, "mix_down_inject" if combine else "mix_down")  # [1, 1, 4H, 320 (+32)]
        self.w_up = put(lambda: sd["input_mix_weight_up.weight"].float().T[None, None], "mix_up")  # [1, 1, 320, 4H]

        if combine:

            def expand():
                e = torch.zeros(TILE, width)
                for s in range(hc_count):
                    e[s, s * hidden : (s + 1) * hidden] = 2.0
                return e[None, None]

            self.inject_expand = put(expand, "inject_expand")  # [1, 1, 32, 4H]

    def _stream(self, t, s, memory_config=None):
        n = t.shape[-2]
        return ttnn.slice(t, (0, 0, 0, s * self.hidden), (1, 1, n, (s + 1) * self.hidden), memory_config=memory_config)

    def _mix(self, h):
        """h [1, 1, N, 4H] -> (block input x [1, 1, N, H], down/inject projection [1, 1, N, 320 (+32)] or None, gains
        or None): see _mix_from_norm."""
        prefill = self.fused_prefill and not fp.is_row_tile(h)
        if prefill and hc_stream_norm.supports(h, self.norm_scale_all, self.hc_count):
            # the stream slices, RMSNorms and the concat as one program (tt/fused/hc_stream_norm.py).
            xn = hc_stream_norm.hc_stream_norm(h, self.norm_scale_all, self.hc_count, self.eps)
        else:
            xn = self._stream_norms(h)
        return self._mix_from_norm(xn, prefill)

    def _stream_norms(self, h):
        """The chain's stream norms: S slices, S ttnn.rms_norm and the concat -> xn [1, 1, N, 4H] bf16."""
        memory_config, program_config = norm_sharding(self.grid, h.shape[-2], self.hidden) or (None, None)
        normed = []
        for s in range(self.hc_count):
            hs = self._stream(h, s, memory_config)
            normed.append(
                ttnn.rms_norm(
                    hs,
                    epsilon=self.eps,
                    weight=self.norm_scale[s],
                    program_config=program_config,
                    memory_config=memory_config,
                    compute_kernel_config=COMPUTE_HIFI4,
                )
            )
            ttnn.deallocate(hs)
        xn = ttnn.concat(normed, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in normed:
            ttnn.deallocate(t)
        return xn

    def _mix_from_norm(self, xn, prefill):
        """xn -> (x, di, gains): W_di, the activations, the gate and the stream sum (fused in a prefill with
        fused_prefill). di is None and gains [1, 1, N, 32] bf16 when the fused activations made the gains (hc_act.py,
        inject only); otherwise gains is None and di carries the inject logits for forward_pre."""

        di = ttnn.linear(
            xn,
            self.w_di,
            program_config=di_program_config(self.grid, xn.shape[-2], xn.shape[-1]),
            compute_kernel_config=COMPUTE_HIFI4,
            dtype=ttnn.float32,
        )
        gains = None
        if prefill and hc_act.supports(di, self.lowrank, self.combine):
            # the slices, silu, sigmoid and typecasts as one program (tt/fused/hc_act.py): act and the gains.
            act, gains = hc_act.hc_act(di, self.lowrank, self.combine)
            ttnn.deallocate(di)
            di = None
        else:
            n = di.shape[-2]
            down = ttnn.slice(di, (0, 0, 0, 0), (1, 1, n, self.lowrank)) if self.combine else di
            act_fp32 = ttnn.silu(down)
            if self.combine:
                ttnn.deallocate(down)
            act = ttnn.typecast(act_fp32, ttnn.bfloat16)
            ttnn.deallocate(act_fp32)
        # core_grid makes the matmul program apply the sigmoid before packing; without it, linear runs the
        # activation as a separate unary op on the bf16 output.
        gate = ttnn.linear(
            act, self.w_up, activation="sigmoid", compute_kernel_config=COMPUTE_HIFI4, core_grid=self.core_grid
        )
        ttnn.deallocate(act)
        if prefill and hc_stream_sum.supports(gate, xn, self.hc_count):
            # gated, the stream slices, the fp32 adds and the typecast as one program (tt/fused/hc_stream_sum.py).
            x_bf16 = hc_stream_sum.hc_stream_sum(gate, xn, self.hc_count)
            ttnn.deallocate(gate)
            ttnn.deallocate(xn)
            return x_bf16, di, gains
        gated = ttnn.multiply(gate, xn)
        ttnn.deallocate(gate)
        ttnn.deallocate(xn)

        # Sum of the streams accumulated in fp32 (HF takes the mean in fp32), rounded to bf16 once.
        if self.balanced_stream_reduce:
            if self.hc_count != 4:
                raise ValueError("Balanced stream reduction requires hc_count=4, " f"got hc_count={self.hc_count}")
            # TEN-83: balanced four-stream FP32 reduction.
            # Reduces serial addition depth from 3 to 2.
            streams = [self._stream(gated, s) for s in range(4)]
            left = ttnn.add(streams[0], streams[1], dtype=ttnn.float32)
            right = ttnn.add(streams[2], streams[3], dtype=ttnn.float32)
            for stream in streams:
                ttnn.deallocate(stream)
            x = ttnn.add(left, right, dtype=ttnn.float32)
            ttnn.deallocate(left)
            ttnn.deallocate(right)
        else:
            x = self._stream(gated, 0)
            for s in range(1, self.hc_count):
                xs = self._stream(gated, s)
                x_next = ttnn.add(x, xs, dtype=ttnn.float32)
                ttnn.deallocate(x)
                ttnn.deallocate(xs)
                x = x_next
        ttnn.deallocate(gated)
        x_bf16 = ttnn.typecast(x, ttnn.bfloat16)
        ttnn.deallocate(x)
        return x_bf16, di, gains

    @property
    def fused(self):
        return self._fused

    @fused.setter
    def fused(self, value):
        """The fused programs on or off. Switched on (at construction or later) it builds, once, the fused read's form
        of the norm scales: all streams in one row [1, 1, 1, 4H] (about 1.25 MiB of DRAM per instance, so only when
        fused). Switch it on before capturing a trace: the build allocates. Switched off it keeps that tensor, which a
        captured trace may still read."""
        self._fused = bool(value)
        if self._fused:
            self._join_norm_scale()

    @property
    def fused_prefill(self):
        return self._fused_prefill

    @fused_prefill.setter
    def fused_prefill(self, value):
        """The fused prefill programs (tt/fused/hc_write.py, hc_stream_norm.py, hc_stream_sum.py) on or off; switched on
        it builds the joined norm scale once, as fused does."""
        self._fused_prefill = bool(value)
        if self._fused_prefill:
            self._join_norm_scale()

    def _join_norm_scale(self):
        """The fused programs' norm scales: all streams in one row [1, 1, 1, 4H] fp32 (about 1.25 MiB of DRAM per
        instance), built once."""
        if self.norm_scale_all is None and self.norm_scale is not None:
            self.norm_scale_all = ttnn.concat(self.norm_scale, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _fused_read(self, h):
        """The fused read (tt/fused/hc_read.py) -> (x, gains or None), or None where it does not take h: the merged
        read (hc_read_v2) where it runs (runs_read_v2), else programs A and B."""
        if not (
            self.fused and hc_read.supports(h, self.norm_scale_all, self.w_di, self.w_up, self.hc_count, self.combine)
        ):
            return None
        if self.runs_read_v2(h):
            return hc_read.hc_read_v2(
                h, self.norm_scale_all, self.w_di, self.w_up, self.hc_count, self.eps, self.combine
            )
        xn, act, gains = hc_read.hc_read_a(h, self.norm_scale_all, self.w_di, self.hc_count, self.eps, self.combine)
        x = hc_read.hc_read_b(act, xn, self.w_up, self.hc_count)
        ttnn.deallocate(xn)
        ttnn.deallocate(act)
        return x, gains

    def runs_read_v2(self, h):
        """Whether the read of h runs as the merged program: fused and read_v2 on, and hc_read_v2 takes the operands
        (hc_read.v2_supports: those of the two programs, and the multicast rectangles fit the mesh)."""
        return (
            self.fused
            and self.read_v2
            and hc_read.v2_supports(h, self.norm_scale_all, self.w_di, self.w_up, self.hc_count, self.combine)
        )

    def forward_pre(self, h):
        """h [1, 1, N, 4H] -> (block input x [1, 1, N, H], gains [1, 1, N, 32]: sigmoid of the inject logits in
        columns 0..hc_count-1, padding after; forward_post applies the factor 2)."""
        assert self.combine, "the final mixer has no injection: use mix()"
        fused = self._fused_read(h)
        if fused is not None:
            return fused
        x, di, gains = self._mix(h)
        if gains is not None:
            return x, gains
        n = di.shape[-2]
        inj = ttnn.slice(di, (0, 0, 0, self.lowrank), (1, 1, n, self.di_width))
        ttnn.deallocate(di)
        gains_fp32 = ttnn.sigmoid(inj)
        ttnn.deallocate(inj)
        gains = ttnn.typecast(gains_fp32, ttnn.bfloat16)
        ttnn.deallocate(gains_fp32)
        return x, gains

    def forward_post(self, h, y, gains):
        """h [1, 1, N, 4H], block output y [1, 1, N, H], gains from forward_pre -> new residual [1, 1, N, 4H]."""
        assert self.combine, "the final mixer has no injection: use mix()"
        # addcmul and the fused write take one dtype: the GDN blocks return their all-reduced output in fp32 (prefill
        # and decode), rounded to bf16 here first on both paths, so they stay bitwise equal.
        y_cast = ttnn.typecast(y, h.dtype) if y.dtype != h.dtype else y
        fused = self.fused if fp.is_row_tile(h) else self.fused_prefill
        takes = fused and hc_write.supports(h, y_cast, gains, self.hc_count)
        if fused:
            _log_write_path(takes, h, y_cast, gains)
        if takes:
            out = hc_write.hc_write(h, y_cast, gains, self.hc_count)
        else:
            inj = ttnn.linear(gains, self.inject_expand, compute_kernel_config=COMPUTE_HIFI4)  # 2 sigmoid(.) per stream
            y_streams = ttnn.concat([y_cast] * self.hc_count, dim=-1)  # see expand_streams
            out = ttnn.addcmul(h, y_streams, inj)  # h + y * inj in one op, rounded to bf16 once
            ttnn.deallocate(y_streams)
            ttnn.deallocate(inj)
        if y_cast is not y:
            ttnn.deallocate(y_cast)
        return out

    def mix(self, h):
        """Final hyper_connection_mixer: h [1, 1, N, 4H] -> [1, 1, N, H] (the lm_head input)."""
        fused = self._fused_read(h)
        if fused is not None:
            return fused[0]
        x, di, _ = self._mix(h)
        if di is not None:
            ttnn.deallocate(di)
        return x
