# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of GLM-5.3 on pipeline-parallel TP stages, for ``tt/prefill`` and ``tt/decode`` (copied from
GLM-5.3-Flash): the per-stage TP context, layout helpers and the weight uploader.

Every pipeline stage is a ``1 x tp`` submesh. Inside a stage the layers are tensor parallel along mesh axis 1;
activations crossing a sublayer, layer or stage boundary are replicated bf16 ROW_MAJOR tensors (the residual
streams ``[1, hc, T, D]``), TILE layouts only live inside a sublayer's compute.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

import torch

import ttnn

TILE = 32
DRAM = ttnn.DRAM_MEMORY_CONFIG
RM = ttnn.ROW_MAJOR_LAYOUT
TL = ttnn.TILE_LAYOUT


def hifi4(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def hifi2(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def lofi(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


class TPContext:
    """One pipeline stage: a ``1 x tp`` row submesh (TP along mesh axis 1) or a ``tp x 1`` column submesh (TP8 on a
    Galaxy column, along mesh axis 0), its CCLs and its compute configs."""

    def __init__(self, device):
        self.device = device
        self.tp = device.get_num_devices()
        shape = tuple(device.shape)
        assert 1 in shape, f"a stage is a 1 x tp or tp x 1 submesh, got {shape}"
        self.axis = 1 if shape[0] == 1 else 0  # the mesh axis the TP group spans
        self.hifi4 = hifi4(device)
        self.hifi2 = hifi2(device)
        self.lofi = lofi(device)

    # ---- mesh mappers
    def replicate(self):
        return ttnn.ReplicateTensorToMesh(self.device) if self.tp > 1 else None

    def shard(self, dim: int):
        return ttnn.ShardTensorToMesh(self.device, dim=dim) if self.tp > 1 else None

    # ---- CCLs
    def all_reduce(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self.tp == 1:
            return x
        return ttnn.all_reduce(x, cluster_axis=self.axis, topology=ttnn.Topology.Linear, memory_config=DRAM)

    def local_slice(self, x: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """Each chip keeps its 1/tp slice of a replicated tensor along ``dim``."""
        if self.tp == 1:
            return x
        return ttnn.mesh_partition(x, dim=dim, cluster_axis=self.axis, memory_config=DRAM)

    # ---- host <-> device
    def upload(self, x: torch.Tensor, dtype=ttnn.bfloat16, layout=TL) -> ttnn.Tensor:
        return ttnn.from_torch(
            x.contiguous(),
            dtype=dtype,
            layout=layout,
            device=self.device,
            memory_config=DRAM,
            mesh_mapper=self.replicate(),
        )

    def zeros_rm(self, rows: int, width: int, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        return self.upload(torch.zeros(1, 1, rows, width), dtype, RM)

    def download(self, x: ttnn.Tensor) -> torch.Tensor:
        """A replicated tensor back to the host (chip 0's copy)."""
        return ttnn.to_torch(ttnn.get_device_tensors(x)[0])

    def download_sharded(self, x: ttnn.Tensor, dim: int) -> torch.Tensor:
        return torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(x)], dim=dim)


_TILE_BYTES = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_DECODE_CFG = {}


def decode_matmul_config(grid, k: int, n: int, w_dtype) -> ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig:
    """1D multicast config for a one-tile-row ([32, K] @ [K, N]) decode matmul: the weight's N tiles split evenly over
    as many cores as divide them, K read in blocks of up to 8 tiles (bounded so two weight blocks fit in L1). ttnn's
    default for these shapes runs well below the DRAM rate (the Blackhole port's ``decode_linear`` rule)."""
    key = (grid.x, grid.y, k, n, str(w_dtype))
    if key in _DECODE_CFG:
        return _DECODE_CFG[key]
    k_t, n_t = -(-k // TILE), -(-n // TILE)
    best, bx, by = 1, 1, 1
    for cores in range(1, min(grid.x * grid.y, n_t) + 1):
        if n_t % cores:
            continue
        for cy in range(1, grid.y + 1):
            if cores % cy == 0 and cores // cy <= grid.x:
                best, bx, by = cores, cores // cy, cy
                break
    per_n = n_t // best
    tile_b = _TILE_BYTES.get(str(w_dtype).split(".")[-1].upper(), 2048)
    kb = 1
    for c in range(1, 9):
        if k_t % c == 0 and 2 * c * per_n * tile_b <= 384 * 1024:
            kb = c
    sub_w = max(d for d in range(1, 5) if per_n % d == 0)
    cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(bx, by),
        in0_block_w=kb,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        out_block_h=1,
        out_block_w=per_n,
        per_core_M=1,
        per_core_N=per_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    _DECODE_CFG[key] = cfg
    return cfg


def decode_mm(ctx, x: ttnn.Tensor, w: ttnn.Tensor, dtype=ttnn.bfloat16, ckc=None) -> ttnn.Tensor:
    """``x @ w`` for one tile row of tokens (x [1, 1, 32, K] TILE, w [K, N] or [1, 1, K, N]) with a decode config."""
    k, n = w.shape[-2], w.shape[-1]
    pc = decode_matmul_config(ctx.device.compute_with_storage_grid_size(), k, n, w.dtype)
    return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=ckc or ctx.hifi2, memory_config=DRAM, program_config=pc)


# DRAM-sharded decode matmuls (WH): the weight WIDTH_SHARDED over the DRAM banks, each bank streamed by its own
# reader. One tile row against 4096 x 6144 bf8 runs ~105 us vs ~149 us with the 1D multicast config (~255 vs ~180 GB/s),
# the input / output reshards included. GLM_PP_DRAM_SHARDED=0 keeps the 1D config.
DRAM_SHARDED = os.environ.get("GLM_PP_DRAM_SHARDED", "1") not in ("0", "", "false")
# MatmulDecodeDram: each weight core's slab in a DRAM bank near it (bank_local_shard_order) instead of round robin by
# core index -- e.g. the verify step's o_proj 120 -> 75 us, TP8. GLM_MMD_BANK_LOCAL=0 keeps round robin.
MMD_BANK_LOCAL = os.environ.get("GLM_MMD_BANK_LOCAL", "1") not in ("0", "", "false")
_DS_CFG = {}


def _dram_banks(ctx) -> int:
    try:
        return int(ctx.device.dram_grid_size().x)
    except Exception:  # noqa: BLE001 -- older bindings: Wormhole's 12 banks
        return 12


def dram_sharded_weight(ctx, w: ttnn.Tensor) -> Optional[ttnn.Tensor]:
    """A DRAM WIDTH_SHARDED copy of a [K, N] (or [1, 1, K, N]) TILE weight for ``decode_mm_ds``, or None when the
    sharded path is off or the shape has no core count that splits both K and the bank-padded N."""
    if not DRAM_SHARDED:
        return None
    k, n = w.shape[-2], w.shape[-1]
    banks = _dram_banks(ctx)
    padded = -(-n // (TILE * banks)) * TILE * banks
    if _ds_cores(k // TILE, padded // TILE) is None:
        return None
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    spec = ttnn.ShardSpec(grid, (k, padded // banks), ttnn.ShardOrientation.ROW_MAJOR)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.to_memory_config(w, mem)


def _ds_cores(k_t: int, n_t: int):
    """(rows, cols) of the compute grid: the most cores (<= 16, a <= 8-wide grid) dividing both K and N tiles."""
    for c in range(16, 1, -1):
        if k_t % c == 0 and n_t % c == 0:
            for rows in range(1, 9):
                if c % rows == 0 and c // rows <= 8:
                    return rows, c // rows
    return None


def decode_mm_ds(ctx, x: ttnn.Tensor, w_ds: ttnn.Tensor, n: int, dtype=ttnn.bfloat16, ckc=None) -> ttnn.Tensor:
    """``x @ w`` for one tile row (x [1, 1, 32, K] TILE interleaved) against ``dram_sharded_weight(w)`` -> [1, 1, 32, n]
    DRAM interleaved (the logical N: the bank padding is dropped)."""
    k = x.shape[-1]
    key = (k, w_ds.shape[-1], n)
    decode_mm_ds_config(ctx, k, w_ds, n)
    in_mem, out_mem, pc = _DS_CFG[key]
    resident = x.memory_config() == in_mem  # already the activation spec (e.g. a norm wrote it there)
    xs = x if resident else ttnn.to_memory_config(x, in_mem)
    y = ttnn.matmul(
        xs, w_ds, dtype=dtype, compute_kernel_config=ckc or ctx.hifi2, memory_config=out_mem, program_config=pc
    )
    if not resident:
        ttnn.deallocate(xs)
    out = ttnn.to_memory_config(y, DRAM)
    ttnn.deallocate(y)
    return out


def decode_mm_ds_config(ctx, k: int, w_ds: ttnn.Tensor, n: int) -> None:
    """Builds (once) decode_mm_ds's (activation spec, output spec, program config) for [k] x w_ds -> n."""
    key = (k, w_ds.shape[-1], n)
    if key not in _DS_CFG:
        banks = _dram_banks(ctx)
        padded = -(-n // (TILE * banks)) * TILE * banks
        rows, cols = _ds_cores(k // TILE, padded // TILE)
        nc = rows * cols
        shard = lambda w: ttnn.create_sharded_memory_config(
            (TILE, w // nc),
            core_grid=ttnn.CoreGrid(x=cols, y=rows),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        k_pc = k // TILE // nc
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            # weight CB ~ in0_block_w x per_core_N tiles: keep it in L1 for wide outputs (the LM head's 101 tiles / core)
            in0_block_w=max(d for d in range(1, 9) if k_pc % d == 0 and d * padded // TILE // nc <= 128),
            per_core_M=1,
            per_core_N=padded // TILE // nc,
            fused_activation=None,
        )
        _DS_CFG[key] = (shard(k), shard(padded), pc)


# ---- the decode step's residual row (after DeepSeek V4.1's decode layout) ----
# The residual stream is one ROW_MAJOR [1, 1, 1, D] row, WIDTH_SHARDED in L1 over ROW_CORES cores (shards of D / 16):
# ``sharded_rmsnorm`` norms it in place (folding in the previous sublayer's output as its fused residual add) and
# ``width_sharded_all_reduce`` reduces the sublayers' partial rows straight into that layout -- no 32-row tile
# padding, no DRAM round trip. The grid is the 2 x 8 the DRAM-sharded decode matmuls stream a K = D activation from,
# so a norm's TILE output in ``row_tile_mem`` feeds them with no reshard.
ROW_CORES = 16


def row_mem(ctx, d: int) -> ttnn.MemoryConfig:
    """The residual row's memory config: [1, d] WIDTH_SHARDED, shard [1, d / ROW_CORES] on cores (0..7, 0..1)."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, ROW_CORES // 8 - 1))})
    spec = ttnn.ShardSpec(grid, (1, d // ROW_CORES), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def row_tile_mem(ctx, d: int) -> ttnn.MemoryConfig:
    """The same cores holding the row as one tile row [32, d / ROW_CORES] each (a norm's TILE output, the
    DRAM-sharded matmul's activation spec)."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, ROW_CORES // 8 - 1))})
    spec = ttnn.ShardSpec(grid, (TILE, d // ROW_CORES), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def verify_mem(ctx, d: int, tokens: int) -> ttnn.MemoryConfig:
    """The MTP verify step's residual stream: the ``tokens`` rows [tokens, d] in [tokens, 32] tiles, WIDTH_SHARDED
    [tokens, d / 64] on the first 64 cores row-wise -- o_proj's / down's / the all-reduce's own output layout, so no
    sublayer output is resharded into it."""
    grid = ttnn.num_cores_to_corerangeset(64, ctx.device.compute_with_storage_grid_size(), row_wise=True)
    spec = ttnn.ShardSpec(grid, (tokens, d // 64), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def to_row(ctx, t: ttnn.Tensor) -> ttnn.Tensor:
    """Row 0 of a [1, 1, 32, D] TILE tensor (any memory), or a [1, 1, 1, D] ROW_MAJOR row -> the residual row layout."""
    d = t.shape[-1]
    if t.layout == RM and t.shape[-2] == 1:
        return ttnn.to_memory_config(t, row_mem(ctx, d))
    if t.memory_config().is_sharded():
        t = ttnn.to_memory_config(t, DRAM)
    r = ttnn.to_layout(ttnn.slice(t, (0, 0, 0, 0), (1, 1, 1, d)), RM, memory_config=DRAM)
    return ttnn.to_memory_config(r, row_mem(ctx, d))


def row_all_reduce(ctx, partial: ttnn.Tensor) -> ttnn.Tensor:
    """A sublayer's partial sum ([1, 1, 32, D] TILE, row 0) -> its all-reduce as a residual row."""
    r = to_row(ctx, partial)
    if ctx.tp == 1:
        return r
    return ttnn.experimental.deepseek.width_sharded_all_reduce(
        r, cluster_axis=ctx.axis, num_links=1, topology=ttnn.Topology.Linear
    )


def row_norm(x_row, gamma, eps: float, residual=None, memory_config=None, layout=RM) -> ttnn.Tensor:
    """``sharded_rmsnorm`` of the residual row (``x_row += residual`` in place first, when given) -> ``layout`` in
    ``memory_config`` (default DRAM). ``gamma`` is [1, 1, 1, D] bf16 TILE, DRAM interleaved."""
    return ttnn.experimental.deepseek.sharded_rmsnorm(
        x_row,
        gamma,
        epsilon=eps,
        memory_config=memory_config or DRAM,
        output_layout=layout,
        residual=residual,
    )


class DecodeLinear:
    """``x @ w`` for one tile row with ``w`` held DRAM WIDTH_SHARDED (``dram_sharded_weight``), made once at build: each
    DRAM bank streams its slab to its own reader core, ~250 GB/s on Wormhole against ~180 for the interleaved 1D
    multicast matmul. It computes on at most 16 cores, so it pays only at HiFi2 or below and for moderate N per core
    (at HiFi4 a 4096 x 6144 runs ~200 us, compute bound; the 38720-wide LM head ~2.3 ms). ``free_src`` frees the interleaved ``w`` once the sharded copy exists (decode-only weights).
    Falls back to ``decode_mm`` on ``w`` when the shape has no DRAM-sharded split (or GLM_PP_DRAM_SHARDED=0)."""

    MIN_CORES = 8  # the DRAM-sharded matmul computes on (rows x cols) <= 16 cores: below 8 it is compute bound

    def __init__(self, ctx, w: ttnn.Tensor, ckc=None, free_src: bool = False):
        self.ctx, self.ckc, self.n = ctx, ckc, w.shape[-1]
        k, n, banks = w.shape[-2], w.shape[-1], _dram_banks(ctx)
        split = _ds_cores(k // TILE, -(-n // (TILE * banks)) * banks)
        ok = split is not None and split[0] * split[1] >= self.MIN_CORES
        self.w_ds = dram_sharded_weight(ctx, w) if ok else None
        self.w = w
        if self.w_ds is not None and free_src:
            ttnn.deallocate(w)
            self.w = None

    def __call__(self, x: ttnn.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """x [1, 1, 32, K] TILE -> [1, 1, 32, N] TILE DRAM interleaved."""
        if self.w_ds is not None:
            return decode_mm_ds(self.ctx, x, self.w_ds, self.n, dtype=dtype, ckc=self.ckc)
        return decode_mm(self.ctx, x, self.w, dtype=dtype, ckc=self.ckc)


def _largest_divisor(n: int, cap: int) -> int:
    return max(c for c in range(1, min(n, cap) + 1) if n % c == 0)


def bank_local_shard_order(ctx, cores: list, banks: int) -> list[int]:
    """For a DRAM weight ND-sharded round robin over ``banks`` banks (shard s in bank s % banks) and read by ``cores``
    (core p reads one shard): the shard each core should read, ``order[p]``, so that every core reads from a bank
    near it -- a balanced assignment minimizing the distance from each core to its bank's optimal reader core. With
    the row-major default (core p reads shard p) the reads cross the whole chip and contend for the same NoC links."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n = len(cores)
    near = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(ctx.device, ttnn.NOC.NOC_0)
    slots = [s % banks for s in range(n)]  # shard s's bank
    cost = np.array([[abs(c.x - near[b].x) + abs(c.y - near[b].y) for b in slots] for c in cores], dtype=float)
    rows, cols = linear_sum_assignment(cost)
    order = [0] * n
    for p, s in zip(rows, cols):
        order[p] = int(s)
    return order


def _permute_shards_device(w: ttnn.Tensor, order: list[int]) -> ttnn.Tensor:
    """:func:`permute_shards` of a TILE DRAM device weight (once, at build time)."""
    k, n, rank = w.shape[-2], w.shape[-1], len(w.shape)
    bw = n // len(order)
    lead = [0] * (rank - 2)
    blocks = [ttnn.slice(w, lead + [0, j * bw], list(w.shape)[:-1] + [(j + 1) * bw]) for j in range(len(order))]
    phys = [None] * len(order)
    for j, q in enumerate(order):
        phys[q] = blocks[j]
    out = ttnn.concat(phys, dim=-1, memory_config=DRAM)
    for b in blocks:
        ttnn.deallocate(b)
    return out


def permute_shards(w: torch.Tensor, order: list[int]) -> torch.Tensor:
    """[..., K, N] -> the same columns in the shard order ``order`` reads: N splits into ``len(order)`` blocks and
    physical shard ``order[j]`` holds block j."""
    blocks = w.chunk(len(order), -1)
    phys = [None] * len(order)
    for j, q in enumerate(order):
        phys[q] = blocks[j]
    return torch.cat(phys, -1)


class MatmulDecode:
    """``x @ w`` for one tile row through ``ttnn.experimental.matmul_decode`` (the L1 path of deepseek_v4_flash's
    ``LinearDecode``, no prefetcher).

    The [K, N] TILE weight is WIDTH_SHARDED in L1 over the most cores (row-major from (0, 0)) that split its N tiles,
    one [K, N / cores] slab each; the op gathers the WIDTH_SHARDED activation onto every one of them and writes the
    output on the same cores. ``resident`` keeps that L1 copy for the layer's lifetime; otherwise ``w`` stays in DRAM
    and each call copies it into L1 and frees it afterwards.
    """

    def __init__(self, ctx: TPContext, w: ttnn.Tensor, resident: bool = False, a_cores: int = 32):
        self.ctx = ctx
        self.w = w
        self.k, self.n = w.shape[-2], w.shape[-1]
        grid = ctx.device.compute_with_storage_grid_size()
        num_cores = grid.x * grid.y
        self.b_cores = _largest_divisor(self.n // TILE, num_cores)
        self.a_cores = _largest_divisor(self.k // TILE, min(a_cores, num_cores))
        self.b_grid = ttnn.num_cores_to_corerangeset(self.b_cores, grid, row_wise=True)
        self.a_grid = ttnn.num_cores_to_corerangeset(self.a_cores, grid, row_wise=True)
        self.w_mem = ttnn.create_sharded_memory_config(
            (self.k, self.n // self.b_cores),
            core_grid=self.b_grid,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.w_l1 = ttnn.to_memory_config(w, self.w_mem) if resident else None

    def _width_sharded(self, grid, rows: int, shard_w: int) -> ttnn.MemoryConfig:
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [rows, shard_w], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def __call__(self, x: ttnn.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """x [..., M, K] TILE (DRAM) -> [..., M, N] TILE DRAM interleaved."""
        rows = pad_rows(x.shape[-2], x.get_tile().tile_shape[0])
        xs = ttnn.to_memory_config(x, self._width_sharded(self.a_grid, rows, self.k // self.a_cores))
        w = self.w_l1 if self.w_l1 is not None else ttnn.to_memory_config(self.w, self.w_mem)
        y = ttnn.experimental.matmul_decode(
            xs, w, dtype=dtype, output_mem_config=self._width_sharded(self.b_grid, rows, self.n // self.b_cores)
        )
        ttnn.deallocate(xs)
        if self.w_l1 is None:
            ttnn.deallocate(w)
        out = ttnn.to_memory_config(y, DRAM)
        ttnn.deallocate(y)
        return out


class MatmulDecodeDram:
    """``x @ w`` through ``ttnn.experimental.matmul_decode`` with ``w`` kept in DRAM: ND-sharded one ``[K, N / cores]``
    slab per weight core (round robin over the banks; with ``MMD_BANK_LOCAL`` the slabs permuted so each core's sits in
    a bank near it, ``weight_shard_order``), which each core loads into L1 while the activation is gathered
    -- no L1 residency, and the activation keeps its ``[h, 32]`` tiles (custom_mm; ``ttnn.matmul``'s DRAM-sharded and
    multicast paths reject bfp weights under 16-row tiles).

    ``batch`` > 1: ``w`` is ``batch`` per-batch ``[K, N]`` weights side by side ``[1, 1, K, batch * N]`` (matmul_decode's
    folded form with one batch per block), x ``[1, batch, M, K]``: x[b] @ w[b] (block diagonal), on ``batch x
    n_blocks`` cores, each one batch's ``N / n_blocks`` columns.
    """

    def __init__(
        self,
        ctx: TPContext,
        w: ttnn.Tensor,
        batch: int = 1,
        a_cores: int = 32,
        swiglu: bool = False,
        max_cores: Optional[int] = None,
    ):
        self.ctx, self.batch, self.swiglu = ctx, batch, swiglu
        self.k, width = w.shape[-2], w.shape[-1]
        grid = ctx.device.compute_with_storage_grid_size()
        num_cores = min(grid.x * grid.y, max_cores or grid.x * grid.y)  # max_cores: at most this many weight cores
        n_t = width // batch // TILE  # one batch's N tiles
        # swiglu: w is :func:`swiglu_columns` of [gate | up], one [gate_j | up_j] slab per core
        n_blocks = _largest_divisor(n_t // 2, num_cores) if swiglu else _largest_divisor(n_t, num_cores // batch)
        self.b_cores = batch * n_blocks
        self.n = width // batch
        if batch > 1:
            assert n_blocks <= grid.x and batch <= grid.y, "the weight grid is n_blocks wide x batch tall"
            self.b_grid = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_blocks - 1, batch - 1))}
            )
        else:
            self.b_grid = ttnn.num_cores_to_corerangeset(self.b_cores, grid, row_wise=True)
        self.a_cores = _largest_divisor(self.k // TILE, min(a_cores, grid.x * grid.y))
        self.a_grid = ttnn.num_cores_to_corerangeset(self.a_cores, grid, row_wise=True)
        banks = _dram_banks(ctx)
        nd = ttnn.NdShardSpec(
            ttnn.Shape([self.k, width // self.b_cores]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
            ttnn.ShardOrientation.ROW_MAJOR,
            ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        )
        self.order = None
        if MMD_BANK_LOCAL and batch == 1:
            order = bank_local_shard_order(ctx, ttnn.corerange_to_cores(self.b_grid, row_wise=True), banks)
            if order != sorted(order):
                self.order = order
        src = _permute_shards_device(w, self.order) if self.order else w
        self.w = ttnn.to_memory_config(src, ttnn.MemoryConfig(ttnn.BufferType.DRAM, nd))
        if src is not w:
            ttnn.deallocate(src)

    def a_mem(self, m: int) -> ttnn.MemoryConfig:
        """The activation layout this matmul reads, for its producer to write directly: ``[batch * m, K]`` WIDTH_SHARDED
        in L1 on ``a_grid`` (``m`` rows per batch, a multiple of the ``[h, 32]`` tile height). The other accepted input
        is another ``MatmulDecodeDram``'s ``output_core_grid`` result: ``[m, K]`` replicated (HEIGHT_SHARDED) on a grid
        that contains this one's ``b_grid`` -- matmul_decode takes that as replicated A by itself."""
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.a_grid, [self.batch * m, self.k // self.a_cores], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def slot(self) -> ttnn.Tensor:
        """A zeroed L1 tensor of this weight's shape, one slab on each weight core: what ``w_l1`` takes, filled from
        ``self.w`` (``self.order[p]`` the slab of core p) by a prefetch."""
        rank4 = [1, 1, self.k, self.batch * self.n]
        return ttnn.from_torch(
            torch.zeros(rank4),
            dtype=self.w.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.ctx.device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(self.b_grid, [self.k, rank4[-1] // self.b_cores], ttnn.ShardOrientation.ROW_MAJOR),
            ),
            mesh_mapper=self.ctx.replicate(),
        )

    def __call__(self, x: ttnn.Tensor, dtype=ttnn.bfloat16, output_core_grid=None, w_l1=None) -> ttnn.Tensor:
        """x as ``a_mem`` (or replicated, see there) -> the op's own output, no reshard either side: WIDTH_SHARDED
        ``[M, N / b_cores]`` on ``b_grid``; with ``output_core_grid`` (batched) the block-diagonal result folded to the
        token-major row ``[M, batch * N]`` and multicast whole to every core of that grid (HEIGHT_SHARDED) -- the
        replicated A of the next ``MatmulDecodeDram`` when the grid is its ``b_grid``. ``w_l1``: the weight in L1
        (:meth:`slot`, already filled) instead of the DRAM slabs."""
        if w_l1 is not None:
            return ttnn.experimental.matmul_decode(
                x, w_l1, dtype=dtype, output_core_grid=output_core_grid, swiglu=self.swiglu
            )
        return ttnn.experimental.matmul_decode(
            x,
            self.w,
            dtype=dtype,
            weight_core_grid=self.b_grid,
            output_core_grid=output_core_grid,
            swiglu=self.swiglu,
            weight_shard_order=self.order,
        )

    @staticmethod
    def swiglu_cores(ctx: TPContext, inter: int) -> int:
        """The weight cores of a fused-SwiGLU ``MatmulDecodeDram`` whose output is ``inter`` wide."""
        grid = ctx.device.compute_with_storage_grid_size()
        return _largest_divisor(inter // TILE, grid.x * grid.y)


def swiglu_columns(gate: torch.Tensor, up: torch.Tensor, cores: int) -> torch.Tensor:
    """[K, I] gate and up -> [K, 2I] with core j's slab ``[gate_j | up_j]`` (``I / cores`` columns each): the weight
    layout of a ``MatmulDecodeDram(swiglu=True)`` on ``cores`` weight cores."""
    g, u = gate.chunk(cores, -1), up.chunk(cores, -1)
    return torch.cat([torch.cat([g[j], u[j]], -1) for j in range(cores)], -1)


_NORM_CFG = {}


def norm_gamma_rm(gamma: torch.Tensor) -> torch.Tensor:
    """[w] RMSNorm weight -> the [1, 1, w / 32, 32] ROW_MAJOR form the sharded norm reads."""
    return gamma.reshape(1, 1, -1, TILE)


def residual_mem(ctx, w: int) -> ttnn.MemoryConfig:
    """The decode step's residual-stream layout (after DeepSeek V4.1's decode, which keeps activations sharded in L1
    between ops): one tile row ``[1, 1, 32, w]`` WIDTH_SHARDED over the 16 cores ``decode_rms_norm`` computes on --
    the same spec ``decode_mm_ds`` streams a K = ``w`` activation from, so norm -> matmul and add -> norm need no
    reshard and no DRAM round trip."""
    return _norm_cfg(ctx, w)[0]


def _norm_cfg(ctx, w: int):
    key = (w, ctx.device.compute_with_storage_grid_size().x)
    if key not in _NORM_CFG:
        tiles = w // TILE
        cores = max(c for c in (16, 8, 4, 2, 1) if tiles % c == 0)
        gx, gy = (8, cores // 8) if cores >= 8 else (cores, 1)
        block_w = tiles // cores
        mem = ttnn.create_sharded_memory_config(
            (TILE, w // cores),
            core_grid=ttnn.CoreGrid(y=gy, x=gx),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            subblock_w=max(d for d in (4, 3, 2, 1) if block_w % d == 0),
            block_h=1,
            block_w=block_w,
            inplace=False,
        )
        _NORM_CFG[key] = (mem, pc)
    return _NORM_CFG[key]


def decode_rms_norm(ctx, x: ttnn.Tensor, gamma_rm: ttnn.Tensor, eps: float, sharded_out: bool = False) -> ttnn.Tensor:
    """RMSNorm of one tile row ([1, 1, 32, w] TILE) over 16 cores, width-sharded in L1 (ttnn's interleaved norm runs
    a single tile row on one core: ~190 us at w = 6144, vs ~13 here). ``x`` may already be in ``residual_mem``;
    ``sharded_out`` leaves the result there too (else DRAM interleaved)."""
    mem, pc = _norm_cfg(ctx, x.shape[-1])
    y = ttnn.rms_norm(
        ttnn.to_memory_config(x, mem),
        epsilon=eps,
        weight=gamma_rm,
        program_config=pc,
        memory_config=mem,
        compute_kernel_config=ctx.hifi4,
    )
    if sharded_out:
        return y
    out = ttnn.to_memory_config(y, DRAM)
    ttnn.deallocate(y)
    return out


def to_tile(x: ttnn.Tensor, dtype=None) -> ttnn.Tensor:
    if x.layout != TL:
        x = ttnn.to_layout(x, TL, memory_config=DRAM)
    if dtype is not None and x.dtype != dtype:
        x = ttnn.typecast(x, dtype, memory_config=DRAM)
    return x


def to_rm(x: ttnn.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    if x.dtype != dtype:
        x = ttnn.typecast(x, dtype, memory_config=DRAM)
    if x.layout != RM:
        x = ttnn.to_layout(x, RM, memory_config=DRAM)
    return x


def pad_rows(n: int, multiple: int = TILE) -> int:
    return -(-n // multiple) * multiple


class ChunkInfo:
    """Positions of one chunk -- rows [start, start + t) of the sequence, the first ``n_valid`` real -- and its
    position-only masks, built once per stage and shared by every layer of that stage.

    A chunk may start anywhere (a decode step is a chunk of one real row at ``start = position``). The attended KV is
    the ``start`` cached rows plus the chunk's ``t`` rows, padded to ``kv_pad`` (a tile multiple); the indexer scores
    ``pool_width`` (a tile multiple >= the complete pools) pool columns. Padded columns are never visible.
    """

    NEG = -1e9

    def __init__(self, ctx: TPContext, start: int, t: int, n_valid: int, kpool: int = 4):
        self.ctx = ctx
        self.start, self.t, self.n_valid, self.kpool = start, t, n_valid, kpool
        self.kv_len = start + t
        self.kv_pad = pad_rows(self.kv_len)
        self.pool_width = pad_rows(max((start + n_valid) // kpool, 1))
        self._cache = {}

    @property
    def aligned(self) -> bool:
        """Chunk and KV are SDPA-chunk (128) aligned and no KV padding is needed."""
        return self.start % 128 == 0 and self.t % 128 == 0

    def _get(self, name, build):
        if name not in self._cache:
            self._cache[name] = build()
        return self._cache[name]

    @property
    def last_pos(self) -> int:
        return self.start + self.n_valid - 1

    def valid(self) -> ttnn.Tensor:
        """fp32 [1, 1, t, 1]: 1 on real rows."""
        return self._get(
            "valid",
            lambda: self.ctx.upload((torch.arange(self.t) < self.n_valid).float().reshape(1, 1, -1, 1), ttnn.float32),
        )

    def _pos(self):
        return (self.start + torch.arange(self.t))[:, None]

    def causal(self) -> ttnn.Tensor:
        """bf16 [1, 1, t, kv_pad] additive causal mask."""

        def build():
            m = torch.arange(self.kv_pad)[None, :] <= self._pos()
            return self.ctx.upload(torch.where(m, 0.0, self.NEG).reshape(1, 1, self.t, self.kv_pad))

        return self._get("causal", build)

    def pool_valid(self) -> ttnn.Tensor:
        """fp32 [1, 1, t, pool_width]: pool p (tokens [kpool p, kpool (p + 1))) is selectable by the query."""

        def build():
            p = torch.arange(self.pool_width)[None, :]
            m = self.kpool * p + self.kpool - 1 <= self._pos()
            return self.ctx.upload(m.float().reshape(1, 1, self.t, -1), ttnn.float32)

        return self._get("pool_valid", build)

    def tail(self) -> ttnn.Tensor:
        """bf16 [1, 1, t, kv_pad]: the query's incomplete trailing pool [kpool floor((pos + 1) / kpool), pos]."""

        def build():
            pos = self._pos()
            j = torch.arange(self.kv_pad)[None, :]
            m = (j >= self.kpool * ((pos + 1) // self.kpool)) & (j <= pos)
            return self.ctx.upload(m.float().reshape(1, 1, self.t, self.kv_pad))

        return self._get("tail", build)


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------
class WeightLoader:
    """Uploads one layer's weights onto a stage, optionally through a converted-tensor disk cache.

    ``build`` thunks produce the host tensor (fp8-dequantized checkpoint values, already laid out for the device);
    they are only called on a cache miss, so a warm cache never touches the checkpoint.
    """

    def __init__(self, ctx: TPContext, cache_dir: Optional[Path], prefix: str):
        self.ctx = ctx
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.prefix = prefix
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _file(self, name: str, shard_dim) -> Optional[str]:
        """``ttnn.as_tensor`` cache stem (it appends ``_dtype_*_layout_*.tensorbin``)."""
        if self.cache_dir is None:
            return None
        placement = "rep" if shard_dim is None else f"tp{self.ctx.tp}d{shard_dim}"
        return str(self.cache_dir / f"{self.prefix}.{name}.{placement}")

    def __call__(
        self,
        name: str,
        build: Callable[[], torch.Tensor],
        *,
        dtype=ttnn.bfloat16,
        layout=TL,
        shard_dim: Optional[int] = None,
    ) -> ttnn.Tensor:
        ctx = self.ctx
        mapper = ctx.replicate() if shard_dim is None else ctx.shard(shard_dim)
        stem = self._file(name, shard_dim)
        hit = stem is not None and os.path.isfile(f"{stem}_dtype_{dtype.name}_layout_{layout.name}.tensorbin")
        host = None
        if not hit:
            host = build().contiguous()
            if dtype == ttnn.bfloat16:
                host = host.to(torch.bfloat16)
            elif host.dtype != torch.bfloat16:
                host = host.float()
        return ttnn.as_tensor(
            host,
            dtype=dtype,
            layout=layout,
            device=ctx.device,
            memory_config=DRAM,
            cache_file_name=stem,
            mesh_mapper=mapper,
            # each host keeps its own cache of the stages it runs; the default DISTRIBUTED_GATHER gathers the tensor
            # over every rank of a multi-host job, writes it on rank 0's host, and barriers every rank
            cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
        )


PACKET_WIDTH = 16  # int32 slots of a decode step packet: one 64 B (PCIe-aligned) row


class DecodeInfo:
    """The position-dependent inputs of a traced decode step, generated on device from the step's packet (same
    interface as ``ChunkInfo`` for the code shared with prefill). A step is ``t = 32`` rows with row 0 real; the
    KV / pool widths are the fixed ``max_seq`` / ``max_seq / kpool``, and the padding rows get row 0's masks so
    that every row stays finite.

    The packet is an int32 row ``[token, pos, tail_start, pool_start, pool_idx, 0 ...]`` (``PACKET_WIDTH`` wide, see
    ``packet``); every mask is a comparison of constant index tensors against those values (exact in fp32).

    ``sparse`` picks the step's form (one trace each, after the Blackhole port): a dense step (``pos <
    sparse_from(cfg)``, where the indexer keeps every token) attends causally up to ``pos`` and builds no mask; a
    sparse step builds the indexer's pool-validity / tail masks and the gather of the step's pool rows."""

    NEG = ChunkInfo.NEG

    def __init__(self, ctx: TPContext, max_seq: int, kpool: int = 4, t: int = 32, attention_masks: bool = True):
        self.ctx = ctx
        self.t, self.n_valid, self.kpool = t, 1, kpool
        self.kv_pad = max_seq
        self.pool_width = max_seq // kpool
        self.attention_masks = attention_masks
        self.sparse = False
        up = lambda x: ctx.upload(x, ttnn.float32)
        self._valid = up((torch.arange(t) < 1).float().reshape(1, 1, t, 1))
        if attention_masks:
            j = torch.arange(max_seq).float()
            self._j_rows = up(j.expand(1, 1, t, max_seq).contiguous())
            self._pool_end = up(
                (kpool * torch.arange(self.pool_width) + kpool - 1).float().expand(1, 1, t, -1).contiguous()
            )
            gather = torch.full(
                (1, 1, 32, max_seq), -1.0
            )  # row r < kpool: j - r (= pool_start picks row pool_start + r)
            gather[0, 0, :kpool] = j[None, :] - torch.arange(kpool).float()[:, None]
            self._j_gather = up(gather)

    @staticmethod
    def packet(token: int, pos: int, kpool: int = 4) -> torch.Tensor:
        p = torch.zeros(1, 1, 1, PACKET_WIDTH, dtype=torch.int32)
        vals = [int(token), pos, kpool * ((pos + 1) // kpool), kpool * (pos // kpool), pos // kpool]
        p[0, 0, 0, : len(vals)] = torch.tensor(vals, dtype=torch.int32)
        return p

    @staticmethod
    def token(pkt: ttnn.Tensor) -> ttnn.Tensor:
        """uint32 RM [1, 1] token id of a packet."""
        return ttnn.reshape(ttnn.typecast(ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, 1)), ttnn.uint32), (1, 1))

    @staticmethod
    def index(pkt: ttnn.Tensor, i: int) -> ttnn.Tensor:
        """int32 RM [1] (DRAM) holding packet slot ``i``: a cache row index for ``paged_update_cache`` / SDPA decode."""
        return ttnn.reshape(ttnn.slice(pkt, (0, 0, 0, i), (1, 1, 1, i + 1), memory_config=DRAM), (1,))

    def build(self, pkt: ttnn.Tensor) -> None:
        """Generate this step's inputs from the packet (an int32 RM [1, 1, 1, PACKET_WIDTH] device tensor)."""
        if not self.attention_masks:
            return
        self.cur_pos = self.index(pkt, 1)
        if not self.sparse:
            return
        self.pool_idx = self.index(pkt, 4)
        slot = lambda i: ttnn.typecast(
            ttnn.to_layout(ttnn.slice(pkt, (0, 0, 0, i), (1, 1, 1, i + 1)), TL), ttnn.float32
        )
        pos, tail_start, pool_start = slot(1), slot(2), slot(3)
        bf = lambda x: ttnn.typecast(x, ttnn.bfloat16)
        self.gather = bf(ttnn.eq(self._j_gather, pool_start))  # [1, 1, 32, S]: row r < kpool = e_{pool_start + r}
        self._pool_valid = ttnn.le(self._pool_end, pos)  # fp32 [1, 1, t, P]: pool complete at pos
        self._tail = bf(ttnn.multiply(ttnn.ge(self._j_rows, tail_start), ttnn.le(self._j_rows, pos)))

    def valid(self) -> ttnn.Tensor:
        return self._valid

    def pool_valid(self) -> ttnn.Tensor:
        return self._pool_valid

    def tail(self) -> ttnn.Tensor:
        return self._tail


def sparse_from(cfg) -> int:
    """First position whose DSA selection is sparse (a query sees more than ``index_topk`` tokens)."""
    return cfg.index_topk + cfg.index_kpool - 1


class _TokenInfo:
    """One token's view of a ``VerifyInfo`` (the ``DecodeInfo`` interface the one-token DSA helpers read)."""

    def __init__(self, parent: "VerifyInfo"):
        self.ctx = parent.ctx
        self.kv_pad, self.pool_width, self.kpool, self.sparse = (
            parent.kv_pad,
            parent.pool_width,
            parent.kpool,
            parent.sparse,
        )

    def pool_valid(self) -> ttnn.Tensor:
        return self._pool_valid

    def tail(self) -> ttnn.Tensor:
        return self._tail


class VerifyInfo:
    """The position inputs of a speculative verify step: ``n`` tokens at consecutive positions ``pos .. pos + n - 1``
    (the bonus token and its drafts), rows ``0 .. n - 1`` of the step's 32-row chunk. Built on device from the step's
    packet, an int32 row ``[tok_0 .. tok_{n-1} (slots 0 ..), sel (slot SEL), then per token t at 4 + 4 t: pos,
    tail_start, pool_start, pool_idx]``. ``sel`` (0 / 1) picks the KDA candidate state the previous step accepted.

    ``tok(t)`` exposes token ``t``'s ``DecodeInfo``-like view (cur_pos, gather, pool masks). ``mask(t)`` is the
    token's additive bf16 [1, 1, 1, max_seq] causal row (dense form)."""

    NEG = ChunkInfo.NEG
    SEL = 3
    MAX_TOK = 3

    def __init__(self, ctx: TPContext, max_seq: int, n: int, kpool: int = 4, attention_masks: bool = True):
        assert 1 <= n <= self.MAX_TOK
        self.ctx, self.n, self.kpool = ctx, n, kpool
        self.t = 32
        self.kv_pad = max_seq
        self.pool_width = max_seq // kpool
        self.attention_masks = attention_masks
        self.sparse = False
        up = lambda x: ctx.upload(x, ttnn.float32)
        rows = torch.zeros(n, 1, 1, 32, 1)
        for t in range(n):
            rows[t, 0, 0, t, 0] = 1.0
        self.row_sel = [up(rows[t]) for t in range(n)]  # fp32 [1, 1, 32, 1]: e_t
        if attention_masks:
            j = torch.arange(max_seq).float()
            self._j_row = up(j.reshape(1, 1, 1, max_seq))
            self._j_rows = up(j.expand(1, 1, 32, max_seq).contiguous())
            self._pool_end = up(
                (kpool * torch.arange(self.pool_width) + kpool - 1).float().expand(1, 1, 32, -1).contiguous()
            )
            gather = torch.full((1, 1, 32, max_seq), -1.0)
            gather[0, 0, :kpool] = j[None, :] - torch.arange(kpool).float()[:, None]
            self._j_gather = up(gather)
        self._tok = [_TokenInfo(self) for _ in range(n)]

    @staticmethod
    def packet(tokens, pos: int, sel: int, kpool: int = 4) -> torch.Tensor:
        p = torch.zeros(1, 1, 1, PACKET_WIDTH, dtype=torch.int32)
        for t, tok in enumerate(tokens):
            p[0, 0, 0, t] = int(tok)
            q = pos + t
            vals = [q, kpool * ((q + 1) // kpool), kpool * (q // kpool), q // kpool]
            p[0, 0, 0, 4 + 4 * t : 8 + 4 * t] = torch.tensor(vals, dtype=torch.int32)
        p[0, 0, 0, VerifyInfo.SEL] = int(sel)
        return p

    @staticmethod
    def tokens(pkt: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """uint32 RM [1, n] token ids of a packet."""
        return ttnn.reshape(ttnn.typecast(ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, n)), ttnn.uint32), (1, n))

    def tok(self, t: int) -> _TokenInfo:
        return self._tok[t]

    def build(self, pkt: ttnn.Tensor) -> None:
        slot = lambda i: ttnn.typecast(
            ttnn.to_layout(ttnn.slice(pkt, (0, 0, 0, i), (1, 1, 1, i + 1), memory_config=DRAM), TL), ttnn.float32
        )  # fp32 TILE [1, 1, 1, 1], in DRAM (the packet is in L1; nothing kept from it may stay there)
        self.sel = slot(self.SEL)  # [1, 1, 1, 1]
        # the fused KDA ops' keep code (drafts the last step accepted): uint32 RM [1, 1]
        self.keep = ttnn.reshape(
            ttnn.typecast(
                ttnn.slice(pkt, (0, 0, 0, self.SEL), (1, 1, 1, self.SEL + 1), memory_config=DRAM), ttnn.uint32
            ),
            (1, 1),
        )
        self.unsel = ttnn.rsub(self.sel, 1.0)
        self.sel3 = ttnn.reshape(self.sel, (1, 1, 1))
        self.unsel3 = ttnn.reshape(self.unsel, (1, 1, 1))
        if not self.attention_masks:
            return
        bf = lambda x: ttnn.typecast(x, ttnn.bfloat16)
        for t, ti in enumerate(self._tok):
            base = 4 + 4 * t
            ti.cur_pos = DecodeInfo.index(pkt, base)
            ti.sparse = self.sparse
            pos = slot(base)
            if not self.sparse:
                vis = ttnn.le(self._j_row, pos)  # [1, 1, 1, S]
                ti.mask = bf(ttnn.multiply(ttnn.rsub(vis, 1.0), self.NEG))
                continue
            tail_start, pool_start = slot(base + 1), slot(base + 2)
            ti.pool_idx = DecodeInfo.index(pkt, base + 3)
            ti.gather = bf(ttnn.eq(self._j_gather, pool_start))
            ti._pool_valid = ttnn.le(self._pool_end, pos)
            ti._tail = bf(ttnn.multiply(ttnn.ge(self._j_rows, tail_start), ttnn.le(self._j_rows, pos)))

    def rows32(self, parts) -> ttnn.Tensor:
        """Per-token rows ``parts[t]`` ([1, 1, 1, w] or broadcast-compatible) -> [1, 1, 32, w], row t = parts[t]."""
        out = None
        for t, p in enumerate(parts):
            y = ttnn.multiply(p, self.row_sel[t], dtype=p.dtype)
            out = y if out is None else ttnn.add(out, y, dtype=p.dtype)
        return out


def pad_rows32(x: ttnn.Tensor) -> ttnn.Tensor:
    """TILE [1, 1, r <= 32, w] -> [1, 1, 32, w], zero rows appended."""
    r = x.shape[-2]
    if r == 32:
        return x
    return ttnn.pad(x, [(0, 0), (0, 0), (0, 32 - r), (0, 0)], 0.0)
