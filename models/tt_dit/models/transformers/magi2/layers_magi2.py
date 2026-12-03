# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Building blocks shared by the MAGI-2 preview and refiner DiTs (stage 1c: correct first, not fast).

Layout on the mesh: one sequence (CFG cond and uncond run as separate forwards) is padded at its end and split into
equal row shards over the sequence-parallel axis; the hidden state is replicated over the tensor-parallel axis.
Column-parallel linears take the full hidden and give each device its heads (or its slice of the MLP intermediate);
row-parallel linears give partial sums that `all_reduce` adds over the tensor-parallel axis.

Per-modality weights (MAGI's `num_modality=3` norms and linears) are applied with per-row 0/1 masks (video, audio,
text; padding rows belong to none): a linear computes all three outputs from one concatenated weight and keeps each
row's own. That costs 3x the FLOPs of those linears; slicing per-modality row ranges is a stage 4 item.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, Parameter
from ....utils import tensor
from ....utils.mochi import get_rot_transformation_mat
from .router_kernel import row_sumsq

TILE = 32
KCAT = os.environ.get("MAGI2_KCAT", "1") != "0"  # multi-modality linears as one K-concatenated matmul
# MultiModalityRMSNorm.fused without RoPE as one dit_fused_distributed_rmsnorm op. Off by default: its FPU math (fp32
# operands truncated in the multiplies) is not lossless (test_preview_mlp RMSE 3.6e-3 -> 5.1e-3); off = `exact`.
FUSED_NORM = os.environ.get("MAGI2_FUSED_NORM", "0") == "1"
_ADD_ACT_OK = True
# Row sums of squares of bf16 inputs (RMS norms, the mHC norm) as one generic_op (router_kernel.row_sumsq, exact fp32
# SFPU sums) instead of typecast + multiply + ttnn.sum (FPU reduce: fp32 terms truncated); "on" is toggled by tests.
SUMSQ = {"on": os.environ.get("MAGI2_SUMSQ_KERNEL", "1") != "0"}
# Elementwise chains as generic_ops (eltwise_kernel.py, bit-identical): the RMSNorm apply of `exact` and MagiLinear's
# masked K-concatenation; "on" is toggled by tests (same-job A/B), MAGI2_ELTWISE_KERNEL=0 restores the ttnn ops.
ELTWISE = {"on": os.environ.get("MAGI2_ELTWISE_KERNEL", "1") != "0"}


def _eltwise_ok(x: ttnn.Tensor) -> bool:
    return (ELTWISE["on"] and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
            and not x.memory_config().is_sharded() and x.shape[-1] % TILE == 0)  # fmt: skip


def _eltwise_failed(what: str, e: Exception) -> None:
    ELTWISE["on"] = False
    logger.warning(f"eltwise kernel {what} failed, using the ttnn ops: {type(e).__name__}: {e}")


def sumsq(x: ttnn.Tensor) -> ttnn.Tensor:
    """sum(x^2) over the last dim, keepdim, fp32."""
    if SUMSQ["on"] and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded():
        try:
            return row_sumsq(x)
        except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
            SUMSQ["on"] = False
            logger.warning(f"row_sumsq kernel failed, using the ttnn ops: {e}")
    x = to_f32(x)
    return ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)


# Matmul blockings (stage 4; lossless: the same fidelity, dtypes and fp32 accumulation, only the blocking and core
# grid change). "narrow" (output <= 4 tiles wide: the mHC projection, head gate, RoPE rotation): a 1D matmul with the
# rows split over all cores and long K blocks (ttnn's auto config takes K 2 tiles at a time or leaves most cores
# idle). "wide" (the other linears): ttnn's 2D multicast with K blocks of up to 8 tiles (tt_dit's minimal_matmul
# on 11x10 was 5-40 % slower than ttnn's auto config here, profile 250111).
# MAGI2_MM=0 (ttnn's auto configs), narrow, wide, or 1 (both, default); `MM` is toggled by the pass test's A/B.
_MM_ENV = os.environ.get("MAGI2_MM", "1")
MM = {"narrow": _MM_ENV in ("1", "narrow"), "wide": _MM_ENV in ("1", "wide")}
_MM_BAD: set = set()  # shapes a config was rejected for (auto config from then on)
# Wide blocking with K blocks of up to 16 tiles and the per-core N not padded (a33's sweep at 1,888 rows, job 251838,
# trace-timed: qkv 218 -> 210 us, split 84 -> 81.5, MoE output 207 -> 203, down 207.5 -> 204, qkv + gate (GQKV)
# 282 -> 246). Same math, other blocking. MAGI2_MM_K16=1, the pass test's A/B "k16".
MM_K16 = {"on": os.environ.get("MAGI2_MM_K16", "0") == "1"}
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
_NARROW_L1 = 640 << 10  # CB budget per core of a narrow config
# Row-parallel linears and their reduce-scatter as one fused op (MeshLayout.linear_all_reduce, tt_dit's v2.3 MMRS rule
# configs). Lossless path only (bf16 weights). Opt-in (MAGI2_MMRS=1): with the expert kernel it is slower untraced
# (0.555 -> 0.604 s per CFG pass) and only ~7 ms faster traced (job 251288); tests at the bars with it on.
MMRS = {"on": os.environ.get("MAGI2_MMRS", "0") == "1"}
# The all-gathers of the TP all-reduce and of the MoE rows with tt_dit's row-count hyperparameters (more workers per
# link, chunked syncs) instead of the op defaults: no gain (job 251199), off; MAGI2_CCL_HYPER=1. Data movement only.
CCL_HYPER = {"on": os.environ.get("MAGI2_CCL_HYPER", "0") == "1"}
# Multi-modality linears on row pieces (a33): the rows split into tile-aligned pieces (`plan_row_pieces`, planned on the
# host from the modality of each device's rows), each piece one matmul over only the modalities it holds: one block
# (no zero K blocks) where every device's rows of the piece are one modality, a K-concatenation of 2 blocks where a
# device has two. The weight of a block may differ per device (the last SP device holds the audio and text rows):
# exact per-device copies (block * 0/1 + ...). Same bf16 products, fp32 accumulation, rounded once (lossless: the
# zero products are no longer added). Lossless path (bf16 weights); MAGI2_PIECES=1, the pass test's A/B "pieces".
# "moe": the MoE layers' modality fc1 too (MAGI2_PIECES_MOE; else the dense multi-modality layers only); "c0": the
# planner's cost per piece (MAGI2_PIECES_C0, in its matmul units).
PIECES = {"on": os.environ.get("MAGI2_PIECES", "0") == "1", "calls": 0,
          "moe": os.environ.get("MAGI2_PIECES_MOE", "1") != "0", "c0": float(os.environ.get("MAGI2_PIECES_C0", "6"))}  # fmt: skip


def _narrow_config(x: ttnn.Tensor, w: ttnn.Tensor, dtype):
    """1D config splitting the rows (all batches of x) over the cores, in1 multicast, the longest K block (<= 32
    tiles) that fits `_NARROW_L1`."""
    xs = list(x.padded_shape)
    k, n = xs[-1] // TILE, list(w.padded_shape)[-1] // TILE
    m = math.prod(xs[:-1]) // TILE
    g = x.device().compute_with_storage_grid_size()
    pm = -(-m // (g.x * g.y))
    t0, t1 = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype)
    if t0 is None or t1 is None:
        return None
    t_out = _TILE_BYTES.get(dtype, 4096)
    kb = next((b for b in range(min(k, 32), 0, -1)
               if k % b == 0 and 2 * b * (pm * t0 + n * t1) + pm * n * (2 * t_out + 4096) <= _NARROW_L1), None)  # fmt: skip
    if kb is None:
        return None
    sw = max(d for d in range(1, min(n, 4) + 1) if n % d == 0)
    sh = max(d for d in range(1, 4 // sw + 1) if pm % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=sh,
        out_subblock_w=sw, per_core_M=pm, per_core_N=n, fuse_batch=True, fused_activation=None, mcast_in0=False,
    )  # fmt: skip


def _wide_config(x: ttnn.Tensor, w: ttnn.Tensor, dtype):
    """2D multicast config on the full grid (rows of cores split M, columns split N) with K blocks of up to 8 tiles
    (ttnn's auto config uses K / grid-x tiles, 1-2 for the K 320 / 768 / 960 linears)."""
    xs = list(x.padded_shape)
    if any(d != 1 for d in xs[:-2]):
        return None
    k, n, m = xs[-1] // TILE, list(w.padded_shape)[-1] // TILE, xs[-2] // TILE
    g = x.device().compute_with_storage_grid_size()
    pm, pn = -(-m // g.y), -(-n // g.x)
    if not MM_K16["on"]:
        # a per-core N that is a multiple of 4 (or 2) allows 1 x 4 (1 x 2) output subblocks: worth up to 25 % idle
        # columns (MM_K16: never better at 1,888 rows, 7 -> 8 cost the qkv + gate matmul 12 %)
        pn = next(c for c in (-(-pn // 4) * 4, -(-pn // 2) * 2, pn) if 4 * c <= 5 * pn)
    t0, t1 = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype)
    if t0 is None or t1 is None:
        return None
    t_out = _TILE_BYTES.get(dtype, 4096)
    kb = next((b for b in range(min(k, 16 if MM_K16["on"] else 8), 0, -1)
               if k % b == 0 and 2 * b * (pm * t0 + pn * t1) + pm * pn * (2 * t_out + 4096) <= 1100 << 10), None)  # fmt: skip
    if kb is None:
        return None
    best = (1, 1)
    for h in range(1, 5):
        for sw in range(1, 5):
            if h * sw <= 4 and pm % h == 0 and pn % sw == 0 and (h == 1 or sw == pn) and h * sw > best[0] * best[1]:
                best = (h, sw)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=best[0],
        out_subblock_w=best[1], per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None,
    )  # fmt: skip


def _short_config(x: ttnn.Tensor, w: ttnn.Tensor, dtype):
    """1D config for few rows: the output columns split over the cores (in0 multicast), all rows per core; None when
    the 2D `_wide_config` keeps the cores at least as busy (its per-core M x N <= this one's)."""
    xs = list(x.padded_shape)
    if any(d != 1 for d in xs[:-2]):
        return None
    k, n, m = xs[-1] // TILE, list(w.padded_shape)[-1] // TILE, xs[-2] // TILE
    g = x.device().compute_with_storage_grid_size()
    pn = -(-n // (g.x * g.y))
    if -(-m // g.y) * -(-n // g.x) <= m * pn:
        return None
    t0, t1 = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype)
    if t0 is None or t1 is None:
        return None
    t_out = _TILE_BYTES.get(dtype, 4096)
    kb = next((b for b in range(min(k, 8), 0, -1)
               if k % b == 0 and 2 * b * (m * t0 + pn * t1) + m * pn * (2 * t_out + 4096) <= 1100 << 10), None)  # fmt: skip
    if kb is None:
        return None
    best = (1, 1)
    for h in range(1, 5):
        for sw in range(1, 5):
            if h * sw <= 4 and m % h == 0 and pn % sw == 0 and (h == 1 or sw == pn) and h * sw > best[0] * best[1]:
                best = (h, sw)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=best[0],
        out_subblock_w=best[1], per_core_M=m, per_core_N=pn, fuse_batch=True, fused_activation=None, mcast_in0=True,
    )  # fmt: skip


def matmul(x: ttnn.Tensor, w: ttnn.Tensor, *, compute, dtype, bias: ttnn.Tensor | None = None,
           short: bool = False) -> ttnn.Tensor:  # fmt: skip
    """x @ w (+ bias) with the `MM` blockings where they apply, else ttnn's auto config (same math either way).
    `short`: few rows (row pieces) may take `_short_config` (columns over the cores) instead of the 2D blocking."""
    xs, ws = list(x.padded_shape), list(w.padded_shape)
    n_t = ws[-1] // TILE
    w_flat = all(d == 1 for d in ws[:-2])
    if short and bias is None and w_flat and x.layout == ttnn.TILE_LAYOUT and n_t > 4:
        key = ("short", tuple(xs), tuple(ws), x.dtype, w.dtype, dtype)
        if key not in _MM_BAD and not x.memory_config().is_sharded():
            try:
                cfg = _short_config(x, w, dtype)
                if cfg is not None:
                    return ttnn.matmul(x, w, program_config=cfg, dtype=dtype, compute_kernel_config=compute)
            except Exception as e:  # noqa: BLE001 - any rejection: the configs below for this shape from then on
                _MM_BAD.add(key)
                logger.warning(f"short matmul config rejected for {key}: {e}")
    # bf8 weights (low-precision configuration only) keep ttnn's auto config: with the MM blockings the LP audio
    # drifted from lossless (one-step cond audio PCC 0.983 vs 0.996 with MAGI2_MM=0, jobs 250192 / 250257)
    if (bias is None and w_flat and w.dtype != ttnn.bfloat8_b and x.layout == ttnn.TILE_LAYOUT
            and not x.memory_config().is_sharded()):  # fmt: skip
        kind = "narrow" if n_t <= 4 else "wide"
        key = (kind, tuple(xs), tuple(ws), x.dtype, w.dtype, dtype)
        if MM[kind] and key not in _MM_BAD:
            try:
                if kind == "narrow":
                    cfg = _narrow_config(x, w, dtype)
                    if cfg is not None:
                        return ttnn.matmul(x, w, program_config=cfg, dtype=dtype, compute_kernel_config=compute)
                else:
                    cfg = _wide_config(x, w, dtype)
                    if cfg is not None:
                        return ttnn.matmul(x, w, program_config=cfg, dtype=dtype, compute_kernel_config=compute)
            except Exception as e:  # noqa: BLE001 - any rejection: ttnn's auto config for this shape from then on
                _MM_BAD.add(key)
                logger.warning(f"{kind} matmul config rejected for {key}: {e}")
    if bias is None:
        return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=compute)
    return ttnn.linear(x, w, bias=bias, dtype=dtype, compute_kernel_config=compute)


def hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def norm_compute(device) -> ttnn.DeviceComputeKernelConfig:
    """The fused RMSNorm's config (as tt_dit's DistributedRMSNorm): HiFi4, fp32 dest, no packer L1 accumulation."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


@dataclass
class MeshLayout:
    """Mesh axes and collectives for one DiT. `sp` / `tp` are the extents of `sp_axis` / `tp_axis`."""

    mesh_device: ttnn.MeshDevice
    ccl_manager: object
    sp_axis: int
    tp_axis: int

    @property
    def sp(self) -> int:
        return tuple(self.mesh_device.shape)[self.sp_axis]

    @property
    def tp(self) -> int:
        return tuple(self.mesh_device.shape)[self.tp_axis]

    def all_reduce(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Sum of `x` [1, 1, R, C] over the tensor-parallel axis, on every device (bf16 collectives)."""
        if self.tp == 1:
            return x
        x = ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x
        x = self.ccl_manager.reduce_scatter(x, dim=3, mesh_axis=self.tp_axis)
        return self.ccl_manager.all_gather(x, dim=3, mesh_axis=self.tp_axis, use_hyperparams=CCL_HYPER["on"])

    def linear_all_reduce(self, lin: MagiLinear, x: ttnn.Tensor, masks=None) -> ttnn.Tensor:
        """all_reduce(lin(x, masks)) (a row-parallel linear summed over TP, bf16); with MMRS the matmul and the
        reduce-scatter as one fused op (tt_dit's minimal_matmul_strided_reduce_scatter_async), then the all-gather."""
        if MMRS["on"] and self.tp > 1 and lin.bias is None and lin.weight.data.dtype == ttnn.bfloat16:
            try:
                xin, w = lin.operands(x, masks)
                return self.matmul_all_reduce(xin, w, lin.compute)
            except Exception as e:  # noqa: BLE001 - any rejection: matmul, then the all-reduce
                MMRS["on"] = False
                logger.warning(f"fused matmul + reduce-scatter failed, using the separate ops: {type(e).__name__}: {e}")
        return self.all_reduce(lin(x, masks))

    def matmul_all_reduce(self, x: ttnn.Tensor, w: ttnn.Tensor, compute) -> ttnn.Tensor:
        """sum over TP of x @ w (bf16 out): fused matmul + reduce-scatter over the TP axis, then the all-gather."""
        from ....utils.matmul import get_fused_mmrs_config

        ccl = self.ccl_manager
        m, k, n = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
        grid = self.mesh_device.compute_with_storage_grid_size()
        params = get_fused_mmrs_config(m, k, n, grid, ccl.num_links)
        l1 = params.get("mm_window_blocks") is not None
        _, out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            input_tensor=x, weight_tensor=w, dim=3,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(self.tp_axis), **params,
            memory_config_mm=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1 if l1
                                               else ttnn.BufferType.DRAM),
            rs_intermediate_mem_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            rs_output_mem_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            topology=ccl.topology, cluster_axis=self.tp_axis, compute_kernel_config=compute,
            barrier_semaphore=ccl.get_barrier_semaphore(self.tp_axis), using_persistent_buffers=False,
            dtype=ttnn.bfloat16, mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
            mm_credit_counters=ccl.get_mm_credit_counters_buffer() if l1 else None,
        )  # fmt: skip
        return ccl.all_gather(out, dim=3, mesh_axis=self.tp_axis, use_hyperparams=CCL_HYPER["on"])

    def replicated(self, x: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, layout=layout)

    def rows(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """Host [1, B, S_padded, C] -> device rows sharded over the sequence-parallel axis (dim 2)."""
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, mesh_axes=[None, None, self.sp_axis, None])

    def rows_to_torch(self, x: ttnn.Tensor) -> torch.Tensor:
        return tensor.to_torch(x, mesh_axes=[None, None, self.sp_axis, None])


class ModalityMasks(list):
    """The per-modality row masks (a list, as before) plus `onehot`: [1, 1, R, 32] bf16, column p * M + m = mask m
    for p = 0, 1, 2 (the per-row weight matmul of `MultiModalityRMSNorm.fused`); None when not built."""

    onehot: ttnn.Tensor | None = None
    bf16: list[ttnn.Tensor] | None = None  # the same masks in bf16 (MagiLinear's K-concatenated inputs)
    host: torch.Tensor | None = None  # modality id of each padded row (-1 padding), host, in the device row order
    pieces: list[RowPiece] | None = None  # row pieces of the multi-modality linears (`plan_row_pieces`), or None


class RowPiece:
    """Rows [start, end) of every device (tile-aligned) and, per SP device, the modalities its rows there hold
    (`sets`, sorted; padding rows hold none). `k` = the most modalities on one device: the piece's matmul has k K
    blocks; block j on device d is the weight of modality sets[d][j] (rows masked to it when k > 1)."""

    def __init__(self, start: int, end: int, host: torch.Tensor, sets: tuple[tuple[int, ...], ...]):
        self.start, self.end, self.host, self.sets = start, end, host, sets  # host: [sp, end - start] modality ids
        self.k = max(1, max(len(s) for s in sets))
        self._masks: list[ttnn.Tensor] | None = None

    def block_mods(self, j: int) -> tuple[int, ...]:
        """The modality of block j on each device (a device without one takes the most common other choice: its
        mask is zero there, and equal choices on all devices need no per-device weight)."""
        mods = [s[j] if j < len(s) else None for s in self.sets]
        known = [v for v in mods if v is not None]
        fill = max(set(known), key=known.count) if known else 0
        return tuple(fill if v is None else v for v in mods)

    def masks(self, layout: MeshLayout) -> list[ttnn.Tensor]:
        """k fp32 0/1 row masks [1, 1, end - start, 1] per device: block j's rows (zero where a device has < j + 1
        modalities)."""
        if self._masks is None:
            out = []
            for j in range(self.k):
                m = torch.zeros_like(self.host, dtype=torch.float32)
                for d, s in enumerate(self.sets):
                    if j < len(s):
                        m[d] = (self.host[d] == s[j]).float()
                out.append(layout.rows(m.reshape(1, 1, -1, 1), dtype=ttnn.float32))
            self._masks = out
        return self._masks

    def __repr__(self) -> str:
        return f"RowPiece({self.start}:{self.end}, k={self.k}, sets={sorted(set(self.sets))})"


def plan_row_pieces(host: torch.Tensor, sp: int, grid, *, num_modality: int = 3, n_tiles: int = 72,
                    c0: float = 3.0) -> list[RowPiece] | None:  # fmt: skip
    """Pieces for the multi-modality linears from the modality id of each padded row (`host`, [sp * R] in the device
    row order, -1 padding): a split of each device's R rows into tile-aligned ranges minimising the estimated matmul
    time (cost model: a linear `n_tiles` wide on the `grid`, per piece the busiest core's tile products times the
    number of K blocks, plus `c0` per piece for its ops). None when the K-concatenation of all rows is as good."""
    r = host.numel() // sp
    if r % TILE or host.numel() != sp * r:
        return None
    rows = host.view(sp, r)
    nt = r // TILE
    bits = [[0] * nt for _ in range(sp)]
    for d in range(sp):
        for t in range(nt):
            for v in torch.unique(rows[d, t * TILE : (t + 1) * TILE]).tolist():
                if v >= 0:
                    bits[d][t] |= 1 << int(v)
    gx, gy = grid.x, grid.y
    ncores = gx * gy

    def mm_cost(m: int, k: int) -> float:
        wide = -(-m // gy) * -(-n_tiles // gx)
        return k * min(wide, m * -(-n_tiles // ncores))

    inf = float("inf")
    best, back = [0.0] + [inf] * nt, [0] * (nt + 1)
    for i in range(nt):
        acc = [0] * sp
        for j in range(i + 1, nt + 1):
            for d in range(sp):
                acc[d] |= bits[d][j - 1]
            k = max(1, max(bin(a).count("1") for a in acc))
            c = best[i] + c0 + mm_cost(j - i, k) + (0.25 * (j - i) * k if k > 1 else 0.0)  # + the masked concat
            if c < best[j]:
                best[j], back[j] = c, i
    full = c0 + mm_cost(nt, num_modality) + 0.25 * nt * num_modality
    if best[nt] >= 0.9 * full:
        return None
    cuts, j = [], nt
    while j > 0:
        cuts.append((back[j], j))
        j = back[j]
    pieces = []
    for a, b in reversed(cuts):
        part = rows[:, a * TILE : b * TILE]
        sets = tuple(tuple(sorted(int(v) for v in torch.unique(part[d]).tolist() if v >= 0)) for d in range(sp))
        pieces.append(RowPiece(a * TILE, b * TILE, part.clone(), sets))
    return pieces


def attach_pieces(masks: ModalityMasks, host: torch.Tensor, layout: MeshLayout) -> ModalityMasks:
    """Sets `masks.host` and `masks.pieces` (host: modality id per row in the device row order, [sp * R])."""
    masks.host = host
    try:
        masks.pieces = plan_row_pieces(host, layout.sp, layout.mesh_device.compute_with_storage_grid_size(),
                                       c0=PIECES["c0"])  # fmt: skip
    except Exception as e:  # noqa: BLE001 - no pieces: the K-concatenated linears
        logger.warning(f"row pieces not planned: {type(e).__name__}: {e}")
        masks.pieces = None
    return masks


def split_rows(x: ttnn.Tensor, pieces: list[RowPiece]) -> list[ttnn.Tensor]:
    """x [1, 1, R, C] -> its rows of each piece (x itself for one piece)."""
    if len(pieces) == 1:
        return [x]
    c = x.shape[-1]
    return [ttnn.slice(x, [0, 0, p.start, 0], [1, 1, p.end, c]) for p in pieces]


def join_rows(parts: list[ttnn.Tensor]) -> ttnn.Tensor:
    """The pieces' outputs back as one tensor (row concatenation); the parts are freed."""
    if len(parts) == 1:
        return parts[0]
    out = ttnn.concat(parts, dim=2)
    for t in parts:
        ttnn.deallocate(t)
    return out


def free_split(xs: list[ttnn.Tensor], x: ttnn.Tensor) -> None:
    """Frees `split_rows`' slices (not x itself)."""
    for t in xs:
        if t is not x:
            ttnn.deallocate(t)


def active_pieces(masks) -> list[RowPiece] | None:
    return getattr(masks, "pieces", None) if PIECES["on"] else None


def pieces_failed(e: Exception) -> None:
    PIECES["on"] = False
    PIECES["failed"] = f"{type(e).__name__}: {e}"
    logger.warning(f"row pieces failed, using the K-concatenated linears: {PIECES['failed']}")


_SELECT: dict = {}  # (mesh id, per-device modalities, modality) -> per-device 0/1 bf16 scalar [1, 1, 1, 1]


def device_select(layout: MeshLayout, mods: tuple[int, ...], m: int) -> ttnn.Tensor:
    key = (id(layout.mesh_device), mods, m)
    hit = _SELECT.get(key)
    if hit is None:
        v = torch.tensor([1.0 if x == m else 0.0 for x in mods]).view(1, 1, len(mods), 1)
        hit = _SELECT[key] = layout.rows(v, dtype=ttnn.bfloat16)
    return hit


def modality_masks(modality_of_row: torch.Tensor, layout: MeshLayout, num_modality: int = 3,
                   extras: bool = True) -> ModalityMasks:  # fmt: skip
    """Per-row 0/1 masks [1, 1, R, 1] fp32 (sharded over SP) from a host vector of modality ids per padded row
    (-1 for padding); with `extras` also their one-hot rows (`ModalityMasks.onehot`) and bf16 copies
    (`ModalityMasks.bf16`), which switch on the fused multi-modality norms and linears, and the row pieces."""
    host = [(modality_of_row == m).float().view(1, 1, -1, 1) for m in range(num_modality)]
    masks = ModalityMasks(layout.rows(h, dtype=ttnn.float32) for h in host)
    if not extras:
        return masks
    if num_modality == 3:
        attach_pieces(masks, modality_of_row.reshape(-1).clone(), layout)
    masks.bf16 = [layout.rows(h, dtype=ttnn.bfloat16) for h in host]
    if 3 * num_modality <= TILE:
        onehot = torch.zeros(modality_of_row.shape[0], TILE)
        for p in range(3):
            for m in range(num_modality):
                onehot[:, p * num_modality + m] = (modality_of_row == m).float()
        masks.onehot = layout.rows(onehot.view(1, 1, -1, TILE), dtype=ttnn.bfloat16)
    return masks


def to_f32(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)


def to_bf16(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)


def select_rows(parts: list[ttnn.Tensor], masks: list[ttnn.Tensor]) -> ttnn.Tensor:
    """sum_m masks[m] * parts[m]: each row keeps its own modality's value (fp32)."""
    out = None
    for part, mask in zip(parts, masks):
        term = ttnn.multiply(to_f32(part), mask)
        out = term if out is None else ttnn.add(out, term)
    return out


def rms(x: ttnn.Tensor, eps: float) -> ttnn.Tensor:
    """x * rsqrt(mean(x^2) + eps) over the last dim, in fp32."""
    x = to_f32(x)
    ms = ttnn.multiply(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True), 1.0 / x.shape[-1])
    return ttnn.multiply(x, ttnn.rsqrt(ttnn.add(ms, eps)))


class MultiModalityRMSNorm(Module):
    """MAGI's MultiModalityRMSNorm: rms(x) * (1 + w_m) in fp32, w stored zero-centred [num_modality * dim]. With
    `num_modality` 3 each row takes its modality's weight (`masks`). Output fp32; callers round as the model does."""

    lp_fused = False  # low-precision configuration: `fused` as the fused op (as MAGI2_FUSED_NORM=1)

    def __init__(self, dim: int, *, num_modality: int = 1, eps: float = 1e-6, mesh_device=None):
        super().__init__()
        self.dim, self.num_modality, self.eps = dim, num_modality, eps
        self.mesh_device = mesh_device
        self.weight = Parameter(total_shape=[num_modality, 1, 1, dim], device=mesh_device, dtype=ttnn.float32)
        self._derived: dict = {}  # fused-norm weights made from `weight` (see fused_weight)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].float().view(self.num_modality, 1, 1, self.dim) + 1.0

    def scale(self, masks: list[ttnn.Tensor] | None) -> ttnn.Tensor:
        w = self.weight.data
        rows = [ttnn.slice(w, [m, 0, 0, 0], [m + 1, 1, 1, self.dim]) for m in range(self.num_modality)]
        if self.num_modality == 1:
            return rows[0]
        return select_rows(rows, masks)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None) -> ttnn.Tensor:
        return ttnn.multiply(rms(x, self.eps), self.scale(masks))

    def _weight_rows(self) -> list[ttnn.Tensor]:
        w = self.weight.data
        if self.num_modality == 1:
            return [w]
        hit = self._derived.get("rows")
        if hit is None or hit[0] is not w:
            rows = [ttnn.slice(w, [m, 0, 0, 0], [m + 1, 1, 1, self.dim]) for m in range(self.num_modality)]
            hit = self._derived["rows"] = (w, rows)
        return hit[1]

    def _weight_bcast(self) -> ttnn.Tensor:
        """The weight (1 + w) for eltwise_kernel.norm_apply: [1, 1, 32 * M, dim] fp32, tile row m = modality m's
        weight in all 32 rows (made once from the device weight, exact copies)."""
        w_dev = self.weight.data
        hit = self._derived.get("bcast")
        if hit is None or hit[0] is not w_dev:
            w = ttnn.to_torch(ttnn.get_device_tensors(w_dev)[0]).float().reshape(self.num_modality, 1, self.dim)
            wb = w.expand(self.num_modality, TILE, self.dim).reshape(1, 1, TILE * self.num_modality, self.dim)
            dev = tensor.from_torch(wb.contiguous(), device=self.mesh_device, dtype=ttnn.float32)
            hit = self._derived["bcast"] = (w_dev, dev)
        return hit[1]

    def exact(self, x: ttnn.Tensor, masks=None, *, dtype=None) -> ttnn.Tensor:
        """`forward` (rounded to `dtype`) in fewer ops with the same fp32 math: +eps as an output activation of the
        mean, the weight rows sliced once, the rounding in the last multiply. x [..., dim] -> same shape."""
        global _ADD_ACT_OK
        x_in = x
        ss = sumsq(x)
        ms = None
        if _ADD_ACT_OK:
            try:
                ms = ttnn.multiply(ss, 1.0 / x.shape[-1],
                                   activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, self.eps)])  # fmt: skip
            except Exception:  # noqa: BLE001 - scalar multiply without post activations: two ops
                _ADD_ACT_OK = False
        if ms is None:
            ms = ttnn.add(ttnn.multiply(ss, 1.0 / x.shape[-1]), self.eps)
        if x_in.dtype == ttnn.bfloat16 and _eltwise_ok(x_in) and (self.num_modality == 1 or masks is not None):
            try:
                from .eltwise_kernel import norm_apply

                return norm_apply(x_in, ttnn.rsqrt(ms), self._weight_bcast(),
                                  list(masks)[: self.num_modality] if self.num_modality > 1 else None,
                                  dtype=dtype or ttnn.float32)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
                _eltwise_failed("norm_apply", e)
        x = to_f32(x_in)
        y = ttnn.multiply(x, ttnn.rsqrt(ms))
        rows = self._weight_rows()
        w = rows[0] if self.num_modality == 1 else select_rows(rows, masks)
        return ttnn.multiply(y, w, dtype=dtype or ttnn.float32)

    def can_fuse(self, masks) -> bool:
        return self.num_modality == 1 or getattr(masks, "onehot", None) is not None

    def fused_weight(self, masks, *, perm: torch.Tensor | None = None, repeat: int = 1) -> ttnn.Tensor:
        """The weight (1 + w) for `fused`: [1, 1, 1, dim * repeat] fp32 with one modality, else per row
        [1, 1, R, dim * repeat] fp32 = masks.onehot @ (1 + w) split into three bf16 parts (exact: each row is
        hi + mid + lo of its modality's fp32 weight). `perm` reorders the dims, `repeat` tiles them (heads)."""
        w_dev = self.weight.data
        if self.num_modality == 1 and perm is None and repeat == 1:
            return w_dev
        key = (None if perm is None else tuple(perm.tolist()), repeat)
        hit = self._derived.get(key)
        if hit is None or hit[0] is not w_dev:
            w = ttnn.to_torch(ttnn.get_device_tensors(w_dev)[0]).float().reshape(self.num_modality, self.dim)
            if perm is not None:
                w = w[:, perm]
            w = w.repeat(1, repeat)
            if self.num_modality == 1:
                dev = tensor.from_torch(w.view(1, 1, 1, -1), device=self.mesh_device, dtype=ttnn.float32)
            else:
                nm = self.num_modality
                hi = w.bfloat16().float()
                mid = (w - hi).bfloat16().float()
                lo = (w - hi - mid).bfloat16().float()
                rows = torch.zeros(TILE, w.shape[1])
                rows[0:nm], rows[nm : 2 * nm], rows[2 * nm : 3 * nm] = hi, mid, lo
                dev = tensor.from_torch(rows.view(1, 1, TILE, -1), device=self.mesh_device, dtype=ttnn.bfloat16)
            hit = self._derived[key] = (w_dev, dev)
        if self.num_modality == 1:
            return hit[1]
        return ttnn.matmul(masks.onehot, hit[1], dtype=ttnn.float32, compute_kernel_config=hifi4(self.mesh_device))

    def fused(self, x: ttnn.Tensor, masks=None, *, dtype=None, rope: PartialRope | None = None,
              perm: torch.Tensor | None = None, heads: int = 1, per_head: bool = False) -> ttnn.Tensor:  # fmt: skip
        """`forward` (then rounded to `dtype`) as one fused op (dit_fused_distributed_rmsnorm, no collective; fp32
        internals). `rope`: RoPE on its interleaved tables after the norm (x must be in `rope_head_perm` order, `perm`
        the same order for the weight). heads > 1 with per_head: x [1, 1, R, heads * dim] -> [1, heads, R, dim]
        (norm per head); else x [1, B, R, dim] -> same shape (norm per row of each B)."""
        if not self.can_fuse(masks) or (rope is None and not (FUSED_NORM or self.lp_fused)):
            assert rope is None and not per_head
            return self.exact(x, masks if self.num_modality > 1 else None, dtype=dtype)
        kw = {} if rope is None else dict(transformation_mat=rope.trans_mat, rope_cos=rope.cos_i, rope_sin=rope.sin_i)
        return ttnn.experimental.dit_fused_distributed_rmsnorm(
            x, None, self.mesh_device, [], topology=ttnn.Topology.Linear, epsilon=self.eps,
            num_heads_per_device=heads if per_head else 1, per_head_norm=per_head,
            weight=self.fused_weight(masks, perm=perm, repeat=heads if per_head else 1), dtype=dtype,
            compute_kernel_config=norm_compute(self.mesh_device), **kw,
        )  # fmt: skip


class MagiLinear(Module):
    """MAGI's (multi-modality) bias-free linear, weight [num_modality * out, in] in torch.

    mode "col": out features split over the tensor-parallel axis; `segments` (sizes summing to `out`) are split
    separately, so device t gets [seg0 part t, seg1 part t, ...] (e.g. q, k, v heads), each part zero-padded to whole
    tiles. `out_perm` reorders the out features first (e.g. de-interleaving swiglu's gate / linear columns).
    mode "row": in features split over the tensor-parallel axis, each device's part zero-padded to whole tiles (so it
    takes a "col" linear's padded output); the output is a partial sum (see `MeshLayout.all_reduce`).
    mode "replicated": the whole weight on every device."""

    def __init__(self, in_features: int, out_features: int, *, layout: MeshLayout, mode: str = "replicated",
                 num_modality: int = 1, segments: list[int] | None = None, out_perm: torch.Tensor | None = None,
                 dtype=ttnn.bfloat16, bias: bool = False):  # fmt: skip
        super().__init__()
        assert mode in ("col", "row", "replicated")
        assert not bias or mode == "replicated", "biases only on replicated linears (the adapters)"
        self.layout, self.mode, self.num_modality = layout, mode, num_modality
        self.in_features, self.out_features = in_features, out_features
        self.segments = segments or [out_features]
        self.out_perm = out_perm
        tp = layout.tp if mode != "replicated" else 1
        self.parts = tp
        pad = lambda n: TILE * math.ceil(n / TILE)  # noqa: E731
        if mode == "col":
            assert all(s % tp == 0 for s in self.segments), (self.segments, tp)
            self.local_out = sum(pad(s // tp) for s in self.segments)
            shape, axes = [in_features, tp * num_modality * self.local_out], [None, layout.tp_axis]
        elif mode == "row":
            assert in_features % tp == 0
            self.local_in = pad(in_features // tp)
            self.local_out = out_features
            shape, axes = [tp * self.local_in, num_modality * out_features], [layout.tp_axis, None]
        else:
            self.local_out = out_features
            shape, axes = [in_features, num_modality * out_features], [None, None]
        self.weight = Parameter(total_shape=shape, mesh_axes=axes, device=layout.mesh_device, dtype=dtype)
        self.bias = (
            Parameter(total_shape=[1, num_modality * out_features], device=layout.mesh_device, dtype=dtype)
            if bias
            else None
        )
        self.compute = hifi4(layout.mesh_device)

    def _arrange_out(self, w: torch.Tensor) -> torch.Tensor:
        """[M * out, ...] -> per-device blocks [tp, M, local_out, ...] flattened to [tp * M * local_out, ...]."""
        m = self.num_modality
        w = w.reshape(m, self.out_features, *w.shape[1:])
        if self.out_perm is not None:
            w = w[:, self.out_perm]
        tp = self.parts if self.mode == "col" else 1
        segs = []
        for seg in torch.split(w, self.segments, dim=1):
            seg = seg.reshape(m, tp, -1, *seg.shape[2:])
            extra = (-seg.shape[2]) % TILE if self.mode == "col" else 0
            if extra:
                seg = torch.cat([seg, seg.new_zeros(m, tp, extra, *seg.shape[3:])], dim=2)
            segs.append(seg)
        w = torch.cat(segs, dim=2)  # [m, tp, local_out, ...]
        return w.transpose(0, 1).reshape(-1, *w.shape[3:])

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            w = self._arrange_out(state["weight"].float())  # [tp * M * local_out, in] or [M * out, in]
            if self.mode == "row":
                w = w.reshape(w.shape[0], self.parts, -1)
                w = torch.cat([w, w.new_zeros(w.shape[0], self.parts, self.local_in - w.shape[2])], dim=2)
                w = w.reshape(w.shape[0], -1)
            state["weight"] = w.T.contiguous()
        if "bias" in state:
            state["bias"] = self._arrange_out(state["bias"].float().view(-1, 1)).view(1, -1)

    def uses_kcat(self, masks) -> bool:
        """Several modalities by one matmul over the K-concatenated masked inputs (see `forward`)."""
        return KCAT and self.num_modality > 1 and self.bias is None and getattr(masks, "bf16", None) is not None

    @staticmethod
    def kcat_blocks(w: ttnn.Tensor, num_modality: int) -> ttnn.Tensor:
        """Per-device [in, M * n] (modality blocks side by side) -> [M * in, n] (stacked), on device."""
        n = w.shape[-1] // num_modality
        blocks = [ttnn.slice(w, [0, m * n], [w.shape[0], (m + 1) * n]) for m in range(num_modality)]
        out = ttnn.concat(blocks, dim=0)
        for b in blocks:
            ttnn.deallocate(b)
        return out

    def _kcat_weight(self) -> ttnn.Tensor:
        w = self.weight.data
        hit = getattr(self, "_kcat", None)
        if hit is None or hit[0] is not w:
            hit = self._kcat = (w, self.kcat_blocks(w, self.num_modality))
        return hit[1]

    def pieces_for(self, masks) -> list[RowPiece] | None:
        """The row pieces this linear runs on (`PIECES`), or None: K-concatenated (or one modality)."""
        pieces = active_pieces(masks)
        if getattr(self, "moe_linear", False) and not PIECES["moe"]:
            return None
        if (pieces is None or not self.uses_kcat(masks) or self.weight.data.dtype != ttnn.bfloat16
                or self.num_modality != 3):  # fmt: skip
            return None
        return pieces

    def _block_weight(self, mods: tuple[int, ...]) -> ttnn.Tensor:
        """[1, 1, in, n]: on each SP device the weight block of its modality mods[d] (exact copies: one modality
        everywhere is a slice; else sum_m block_m * (0/1 per device))."""
        w = self.weight.data
        cache = getattr(self, "_piece_w", None)
        if cache is None or cache[0] is not w:
            if cache is not None:
                for t in cache[1].values():
                    ttnn.deallocate(t)
            cache = self._piece_w = (w, {})
        hit = cache[1].get(mods)
        if hit is None:
            k_in, n = w.shape[-2], w.shape[-1] // self.num_modality

            def block(m):
                return ttnn.reshape(ttnn.slice(w, [0, m * n], [k_in, (m + 1) * n]), [1, 1, k_in, n])

            used = sorted(set(mods))
            if len(used) == 1:
                hit = block(used[0])
            else:
                for m in used:
                    b = block(m)
                    t = ttnn.multiply(b, device_select(self.layout, mods, m), dtype=w.dtype)
                    ttnn.deallocate(b)
                    if hit is None:
                        hit = t
                    else:
                        s = ttnn.add(hit, t, dtype=w.dtype)
                        ttnn.deallocate(hit)
                        ttnn.deallocate(t)
                        hit = s
            cache[1][mods] = hit
        return hit

    def _piece_weight(self, p: RowPiece) -> ttnn.Tensor:
        """The weight of piece p: its k blocks stacked along K (per device)."""
        blocks = tuple(p.block_mods(j) for j in range(p.k))
        parts = [self._block_weight(b) for b in blocks]  # (re)makes the cache for the current weight
        if p.k == 1:
            return parts[0]
        cache = self._piece_w[1]
        hit = cache.get(blocks)
        if hit is None:
            hit = cache[blocks] = ttnn.concat(parts, dim=2)
        return hit

    def piece(self, xp: ttnn.Tensor, p: RowPiece, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """This linear on piece p's rows xp [1, 1, rows, in] -> [1, 1, rows, local_out] (`forward`'s values)."""
        from .eltwise_kernel import mask_kcat

        PIECES["calls"] += 1
        w = self._piece_weight(p)
        if p.k == 1:
            return matmul(xp, w, compute=self.compute, dtype=dtype, short=True)
        if _eltwise_ok(xp):
            xc = mask_kcat(xp, p.masks(self.layout))
        else:  # the ttnn ops (exact: x * 0/1)
            xc = ttnn.concat([ttnn.multiply(xp, mk, dtype=ttnn.bfloat16) for mk in p.masks(self.layout)], dim=-1)
        y = matmul(xc, w, compute=self.compute, dtype=dtype, short=True)
        ttnn.deallocate(xc)
        return y

    def operands(self, x: ttnn.Tensor, masks=None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """(input, weight) of `forward`'s one matmul with one output per row (one modality, or K-concatenated)."""
        if self.uses_kcat(masks):
            from .eltwise_kernel import mask_kcat

            if _eltwise_ok(x) and len(masks) >= self.num_modality:
                xc = mask_kcat(x, list(masks)[: self.num_modality])
            else:
                xc = ttnn.concat([ttnn.multiply(x, mb) for mb in masks.bf16], dim=-1)
            return xc, self._kcat_weight()
        assert self.num_modality == 1, "operands: several modalities need the K-concatenated layout"
        return x, self.weight.data

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None, *, dtype=ttnn.bfloat16,
                weight: ttnn.Tensor | None = None) -> ttnn.Tensor:  # fmt: skip
        """x [1, 1, R, in(_local)] -> [1, 1, R, local_out]. With several modalities each row keeps its own (fp32).
        `weight`: a derived copy of the weight to use instead (the K-concatenated layout when `uses_kcat`).
        uses_kcat: y = [m_0 x | m_1 x | m_2 x] @ [W_0; W_1; W_2] with the bf16 row masks m: each row's sum holds
        only its modality's products (the rest are exact zeros), rounded once to `dtype` as before."""
        if self.uses_kcat(masks):
            pieces = self.pieces_for(masks) if weight is None else None
            if pieces is not None:
                try:
                    xs = split_rows(x, pieces)
                    y = join_rows([self.piece(xp, p, dtype=dtype) for xp, p in zip(xs, pieces)])
                    free_split(xs, x)
                    return y
                except Exception as e:  # noqa: BLE001 - any rejection: the K-concatenated matmul from then on
                    pieces_failed(e)
            xc = None
            if _eltwise_ok(x) and len(masks) >= self.num_modality:
                try:
                    from .eltwise_kernel import mask_kcat

                    xc = mask_kcat(x, list(masks)[: self.num_modality])
                except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
                    _eltwise_failed("mask_kcat", e)
            if xc is None:
                xc = ttnn.concat([ttnn.multiply(x, mb) for mb in masks.bf16], dim=-1)
            y = matmul(xc, self._kcat_weight() if weight is None else weight, compute=self.compute, dtype=dtype)
            ttnn.deallocate(xc)
            return y
        y = matmul(x, self.weight.data if weight is None else weight,
                   bias=self.bias.data if self.bias is not None else None,
                   compute=self.compute, dtype=dtype if self.num_modality == 1 else ttnn.float32)  # fmt: skip
        if self.num_modality == 1:
            return y
        n = self.local_out
        parts = [ttnn.slice(y, [0, 0, 0, m * n], [y.shape[0], y.shape[1], y.shape[2], (m + 1) * n])
                 for m in range(self.num_modality)]  # fmt: skip
        out = select_rows(parts, masks)
        return out if dtype == ttnn.float32 else ttnn.typecast(out, dtype)


def swiglu7(gate: ttnn.Tensor, up: ttnn.Tensor, alpha: float = 1.702, limit: float = 7.0) -> ttnn.Tensor:
    """MAGI's swiglu7 on de-interleaved halves, fp32: clamp(g, max=7) * sigmoid(1.702 g) * (clamp(u, +-7) + 1)."""
    g = ttnn.clamp(to_f32(gate), min=-3.0e38, max=limit)
    u = ttnn.clamp(to_f32(up), min=-limit, max=limit)
    return ttnn.multiply(ttnn.multiply(g, ttnn.sigmoid(ttnn.multiply(g, alpha))), ttnn.add(u, 1.0))


def swiglu7_scaled(gate: ttnn.Tensor, up: ttnn.Tensor, scale: ttnn.Tensor, alpha: float = 1.702,
                   limit: float = 7.0, dtype=ttnn.bfloat16) -> ttnn.Tensor:  # fmt: skip
    """swiglu7(gate, up) * scale -> bf16, the clamps, sigmoid and +1 fused into three fp32 multiplies as input
    activations (gate / up fp32, scale fp32 broadcast over the last dim)."""
    op, act = ttnn.UnaryOpType, ttnn.UnaryWithParam
    g_max = act(op.MINIMUM, limit)
    swish = ttnn.multiply(gate, gate, input_tensor_a_activations=[g_max],
                          input_tensor_b_activations=[g_max, act(op.MUL_UNARY_SFPU, alpha), act(op.SIGMOID)])  # fmt: skip
    swish = ttnn.multiply(swish, scale)
    return ttnn.multiply(swish, up, dtype=dtype, input_tensor_b_activations=[
        act(op.MAXIMUM, -limit), act(op.MINIMUM, limit), act(op.ADD_UNARY_SFPU, 1.0)])  # fmt: skip


def swiglu7_bf16(gate: ttnn.Tensor, up: ttnn.Tensor, alpha: float = 1.702, limit: float = 7.0,
                 dtype=ttnn.bfloat16) -> ttnn.Tensor:  # fmt: skip
    """swiglu7(gate, up) -> bf16 in two fp32 multiplies (clamps, sigmoid and +1 as input activations, as
    `swiglu7_scaled`); gate / up fp32."""
    op, act = ttnn.UnaryOpType, ttnn.UnaryWithParam
    g_max = act(op.MINIMUM, limit)
    swish = ttnn.multiply(gate, gate, input_tensor_a_activations=[g_max],
                          input_tensor_b_activations=[g_max, act(op.MUL_UNARY_SFPU, alpha), act(op.SIGMOID)])  # fmt: skip
    return ttnn.multiply(swish, up, dtype=dtype, input_tensor_b_activations=[
        act(op.MAXIMUM, -limit), act(op.MINIMUM, limit), act(op.ADD_UNARY_SFPU, 1.0)])  # fmt: skip


def swiglu7_halves(h: ttnn.Tensor, *, dtype=ttnn.bfloat16, f32: bool = True) -> ttnn.Tensor:
    """[1, 1, R, 2n] bf16 (gate | up, de-interleaved) -> swiglu7 [1, 1, R, n] `dtype` (fp32 math; bf16 math with
    f32=False, low-precision configuration only)."""
    h = to_f32(h) if f32 else h
    r, half = h.shape[2], h.shape[-1] // 2
    g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, r, half])
    u = ttnn.slice(h, [0, 0, 0, half], [1, 1, r, 2 * half])
    return swiglu7_bf16(g, u, dtype=dtype)


def deinterleave_perm(n: int) -> torch.Tensor:
    """Out-feature order that turns MAGI's interleaved [g0, l0, g1, l1, ...] into [g0, g1, ... | l0, l1, ...]."""
    return torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)])


def split_heads(x: ttnn.Tensor, heads: int, head_dim: int) -> ttnn.Tensor:
    """[1, 1, R, heads * head_dim] -> [1, heads, R, head_dim]."""
    r = x.shape[2]
    return ttnn.permute(ttnn.reshape(x, [1, r, heads, head_dim]), (0, 2, 1, 3))


def merge_heads(x: ttnn.Tensor) -> ttnn.Tensor:
    """[1, heads, R, head_dim] -> [1, 1, R, heads * head_dim]."""
    _, h, r, d = x.shape
    return ttnn.reshape(ttnn.permute(x, (0, 2, 1, 3)), [1, 1, r, h * d])


# ---------------------------------------------------------------- RoPE


def fourier_rope_table(coords: torch.Tensor, head_dim: int, bands: torch.Tensor | None = None) -> torch.Tensor:
    """MAGI's ElementWiseFourierEmbed (inverse-frequency bands, `in_pixels=False`), host: coords [L, 9] = (t, h, w,
    T, H, W, ref_T, ref_H, ref_W) -> [L, 6 * head_dim // 8] = (sin over (t, h, w) bands | cos ...). `bands`: the
    checkpoint's `rope.bands` buffer if given, else the default inverse-frequency bands."""
    if bands is None:
        bands = 1.0 / (10000.0 ** (torch.arange(0, head_dim // 8, 1, dtype=torch.int64).float() / (head_dim // 8)))
    bands = bands.float()
    xyz, sizes, refs = coords[:, :3].float(), coords[:, 3:6].float(), coords[:, 6:9].float()
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


class PartialRope:
    """Non-interleaved RoPE on the first `rot` dims of each head (MAGI: 96 of 128), the rest passed through:
    out = x * cos + rotate_half(x) * sin, with rotate_half a +-1 permutation matmul. Tables [1, 1, R, head_dim] per
    row (sharded over SP), from `fourier_rope_table` rows (sin | cos halves)."""

    def __init__(self, table_rows: torch.Tensor, head_dim: int, layout: MeshLayout):
        """table_rows [S_padded, rot] host, in device row order (zeros for padding rows)."""
        half = table_rows.shape[-1] // 2
        sin, cos = table_rows[:, :half], table_rows[:, half:]
        pad = head_dim - 2 * half
        cos_full = torch.cat([cos, cos, torch.ones(cos.shape[0], pad)], dim=-1)
        sin_full = torch.cat([sin, sin, torch.zeros(sin.shape[0], pad)], dim=-1)
        self.cos = layout.rows(cos_full.view(1, 1, -1, head_dim))
        self.sin = layout.rows(sin_full.view(1, 1, -1, head_dim))
        # sin with rotate_half's sign folded in (-sin on the first half): the table of rope_apply's in-reader rotation
        self.half = half
        self.sin_s = layout.rows(torch.cat([-sin, sin, torch.zeros(sin.shape[0], pad)], dim=-1).view(1, 1, -1, head_dim))
        p = torch.zeros(head_dim, head_dim)
        j = torch.arange(half)
        p[j + half, j] = -1.0
        p[j, j + half] = 1.0
        self.rot = layout.replicated(p.view(1, 1, head_dim, head_dim))
        self.compute = hifi4(layout.mesh_device)
        # The same RoPE on head dims in `rope_head_perm` order (pairs (j, j + half) adjacent), the interleaved
        # layout of the fused norm + RoPE (tt_dit's rotary_embedding_llama convention): cos / sin per pair, 1 / 0 on
        # the pass-through dims, and the 32 x 32 pair-rotation matrix.
        cos_i, sin_i = torch.ones(cos.shape[0], head_dim), torch.zeros(sin.shape[0], head_dim)
        cos_i[:, 0 : 2 * half : 2], cos_i[:, 1 : 2 * half : 2] = cos, cos
        sin_i[:, 0 : 2 * half : 2], sin_i[:, 1 : 2 * half : 2] = sin, sin
        self.cos_i = layout.rows(cos_i.view(1, 1, -1, head_dim))
        self.sin_i = layout.rows(sin_i.view(1, 1, -1, head_dim))
        self.trans_mat = layout.replicated(get_rot_transformation_mat(), dtype=ttnn.bfloat16)

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, H, R, D] fp32 -> fp32."""
        rotated = matmul(x, self.rot, dtype=ttnn.float32, compute=self.compute)
        return ttnn.add(ttnn.multiply(x, self.cos), ttnn.multiply(rotated, self.sin))

    def apply(self, x: ttnn.Tensor, *, dtype=ttnn.float32) -> ttnn.Tensor:
        """`__call__` rounded to `dtype` in its last op."""
        from . import eltwise_kernel as ek

        kernel_ok = (ek.ROPE["on"] and dtype == ttnn.bfloat16 and x.dtype == ttnn.float32
                     and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded())  # fmt: skip
        half = getattr(self, "half", 0)
        if kernel_ok and ek.ROPE_ROT["on"] and getattr(self, "sin_s", None) is not None and half % 16 == 0:
            try:  # rotation inside the kernel (exact): no rotation matmul
                return ek.rope_apply(x, None, self.cos, self.sin_s, half=half)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the matmul rotation
                ek.ROPE_ROT["on"] = False
                logger.warning(f"rope kernel rotation failed, using the rotation matmul: {type(e).__name__}: {e}")
        rotated = matmul(x, self.rot, dtype=ttnn.float32, compute=self.compute)
        if kernel_ok and not rotated.memory_config().is_sharded():
            try:
                return ek.rope_apply(x, rotated, self.cos, self.sin)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
                ek.ROPE["on"] = False
                logger.warning(f"rope kernel failed, using the ttnn ops: {type(e).__name__}: {e}")
        return ttnn.add(ttnn.multiply(x, self.cos), ttnn.multiply(rotated, self.sin), dtype=dtype)

    @classmethod
    def concat_rows(cls, first: PartialRope, second: PartialRope) -> PartialRope:
        """Each device's rows of `first` then its rows of `second` (two sequences in one set of rows)."""
        out = cls.__new__(cls)
        cat = lambda a, b: ttnn.concat([a, b], dim=2)  # noqa: E731
        for name in ("cos", "sin", "cos_i", "sin_i", "sin_s"):
            setattr(out, name, cat(getattr(first, name), getattr(second, name)))
        out.rot, out.compute, out.trans_mat, out.half = first.rot, first.compute, first.trans_mat, first.half
        return out


def rope_head_perm(head_dim: int, rot: int) -> torch.Tensor:
    """Head-dim order (new[i] = old[perm[i]]) that puts each RoPE pair (j, j + rot / 2), j < rot / 2, side by side
    (2j, 2j + 1), the pass-through dims after. Applied to q and k alike it leaves q . k unchanged."""
    half = rot // 2
    j = torch.arange(half)
    return torch.cat([torch.stack([j, j + half], dim=1).flatten(), torch.arange(rot, head_dim)])


def head_perm_matrix(heads: int, head_dim: int, perm: torch.Tensor) -> torch.Tensor:
    """0/1 [heads * head_dim]^2 P with (w @ P)[:, h * head_dim + i] = w[:, h * head_dim + perm[i]] (exact in a bf16
    matmul: one 1 per column)."""
    n = heads * head_dim
    src = torch.cat([perm + h * head_dim for h in range(heads)])
    p = torch.zeros(n, n)
    p[src, torch.arange(n)] = 1.0
    return p


def head_gate_expand(heads: int, head_dim: int, layout: MeshLayout) -> ttnn.Tensor:
    """0/1 [heads, heads * head_dim]: broadcasts a per-head gate over its head_dim columns."""
    e = torch.zeros(heads, heads * head_dim)
    for h in range(heads):
        e[h, h * head_dim : (h + 1) * head_dim] = 1.0
    return layout.replicated(e.view(1, 1, heads, heads * head_dim), dtype=ttnn.bfloat16)


def sdpa_setup(mesh_device, *, q_chunk: int, k_chunk: int, reserve: str, worker=None):
    """SDPA program config with one row ("row") or column ("column") of cores left for the ring's collectives, as the
    stage 1b op tests ran them (HiFi2, fp32_dest_acc off: streaming compute)."""
    grid = mesh_device.compute_with_storage_grid_size()
    if reserve == "row":
        worker, offset = worker or (grid.x, grid.y - 1), (0, grid.y - 1)
    else:
        worker, offset = worker or (grid.x - 1, grid.y), (grid.x - 1, 0)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*worker),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    return program_config, compute, offset


def padded_len(n: int, sp: int) -> int:
    return math.ceil(n / (TILE * sp)) * TILE * sp
