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


# a36 "pmss": id(x) -> (x, partial square sums, q) of the pre mix that made x (transformer_magi2.PreviewLayer._pre),
# read by the next MultiModalityRMSNorm.exact of x; at most one entry
PRE_SS: dict = {}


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
# Low-precision configuration (MAGI2_LP_MM=1, set_low_precision): the MM blockings for bf8 weights too (off: ttnn's
# auto config for bf8 weights, see `matmul`)
MM_BF8 = {"on": False}
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
_NARROW_L1 = 640 << 10  # CB budget per core of a narrow config
# Row-parallel linears and their reduce-scatter as one fused op (MeshLayout.linear_all_reduce, tt_dit's v2.3 MMRS rule
# configs). Lossless path only (bf16 weights). Opt-in (MAGI2_MMRS=1): with the expert kernel it is slower untraced
# (0.555 -> 0.604 s per CFG pass) and only ~7 ms faster traced (job 251288); tests at the bars with it on.
MMRS = {"on": os.environ.get("MAGI2_MMRS", "0") == "1"}
# a46: multi-modality linears with the video weight on every row and the K-concatenated matmul only on the tail
# row-tiles that hold audio / text rows (MagiLinear._modsplit), for >= min_rows rows. MAGI2_MODSPLIT=1 (opt-in until
# measured).
MODSPLIT = {"on": os.environ.get("MAGI2_MODSPLIT", "1") != "0", "min_rows": 4096}
# a52 (stage 4, full-size linears). "remap": the MODSPLIT tail's K-concat input built straight from x's tail row-tiles
# (mask_kcat with a row remap) instead of 2 slices + a concat + mask_kcat (data movement only, bit-identical).
# "tune": exact-shape blockings (MM_TUNE, filled from the a52 sweep) before MM_BIG. MAGI2_A52_REMAP=0 /
# MAGI2_A52_TUNE=0: off.
A52 = {"remap": os.environ.get("MAGI2_A52_REMAP", "1") != "0", "tune": os.environ.get("MAGI2_A52_TUNE", "1") != "0",
       # tail = the row-tiles holding audio / text rows only, not the padding after them (tail_of); opt-in
       "tailreal": os.environ.get("MAGI2_A52_TAILREAL", "1") == "1"}
# a46: the low-precision configuration's fused pre-norms only below this many rows per device; above it the exact
# norms (norm_apply), which lets the column-split residual run in LP too (job 254290, full size: LP CFG step 2.317 ->
# 2.141 s, PCC 0.9995 vs the fused norms). MAGI2_LP_NORM_ROWS=0: fused at every size (as before).
LP_NORM = {"fused_max_rows": int(os.environ.get("MAGI2_LP_NORM_ROWS", "4096")) or (1 << 30)}
# The all-gathers of the TP all-reduce and of the MoE rows with tt_dit's row-count hyperparameters (more workers per
# link, chunked syncs) instead of the op defaults: no gain (job 251199) with the old reduce-scatter; with
# ttnn.reduce_scatter (CCL_OPS rs) on by default (a38): TP all-reduce 235 -> 218 us traced at 1888 rows (shared host),
# CFG step 0.4239 -> 0.4225 s same job (252698), bit-identical. MAGI2_CCL_HYPER=0 for the op defaults.
CCL_HYPER = {"on": os.environ.get("MAGI2_CCL_HYPER", "1") == "1"}
# a38: the reduce-scatters / all-gathers of the TP all-reduce and of the MoE rows (bf16) as ttnn.reduce_scatter /
# ttnn.all_gather instead of the experimental *_async ops through the CCLManager. The same ring kernels; the
# reduce-scatter stages through an input-shaped tiled intermediate (the async op without persistent buffers takes the
# chunk-paged one, slower for bf16) and the ops own their semaphores. "rs_workers": workers per link of the
# reduce-scatters (either op; the manager's default 2). Bit-identical (the same per-device sum order: test_ccl_perf).
# MAGI2_CCL_OPS=rs,ag (or 0), MAGI2_CCL_RS_WORKERS; toggled by the pass test's A/B (a38rs, a38ag, a38ccl, a38rsw).
# Default "rs": 252603 same-job alternated A/B 0.4470 -> 0.4428 s per CFG step, bit-identical, moe tests pass;
# "ag" (ttnn.all_gather) was slower (0.4427 -> 0.4462: host cost per call).
# a61: on the row-split residual (MeshLayout.rs_only + rs_rows, a50), a row-parallel linear's TP sum + row scatter as
# an all-to-all of its input over TP (each device's rows split, K gathered: 1 / tp of the reduce-scatter's bytes for
# the attention projection, 2 / 3 for the MoE output) and one full-K matmul against the weight's TP shards stacked in
# TP order (fp32 accumulation over the whole K instead of 4 bf16-rounded partial sums). The fused CCL matmuls of
# tt-metal gather / scatter along the last dim only, so they do not apply to row collectives. MAGI2_TP_A2A=1.
# "mm": blockings (MM_BIG_CFG format) per (K tiles, N tiles) of the full-K matmul (test_a61_tpccl.py).
# "mmrs_min_k": from this many K tiles per device (the MoE output's 64) instead the fused matmul + reduce-scatter
# along the columns (minimal_matmul_strided_reduce_scatter_async) and an all-to-all columns -> rows of its output.
# "max_k": only up to this many K tiles per device (MAGI2_TP_A2A_MAX_K=24: the attention projection only).
# 255299 (TDP off, isolated, 14,592 rows): attention proj + reduce-scatter 1.65 -> 1.03 ms; MoE output 2.71 -> 2.51.
# Default on, attention projection only (max_k 24): 255356 (160 W, tip de576adb, full-size CFG step, alternated x4)
# 2.009 -> 1.966 s with TP_AGMM; with the MoE output too (no max_k) 2.007 -> 1.965 (no extra gain, +50 MB weights per
# MoE layer); outputs vs off PCC 0.9995 (40 layers); full-size pipeline CLIP 34.79, frames clean.
TP_A2A = {"on": os.environ.get("MAGI2_TP_A2A", "1") == "1",
          "mm": {(96, 96): ("mm", 12, 10, 16, 8, 4, 1, 4)},  # 255299: 0.68 (auto) -> 0.63 ms at 3,648 rows
          "mmrs_min_k": int(os.environ.get("MAGI2_TP_A2A_MMRS_K", "1000000")),
          "max_k": int(os.environ.get("MAGI2_TP_A2A_MAX_K", "24"))}
# a61: on the row-split residual, the rows all-gather of a sublayer's normalised input + its first column-parallel
# linear (attention qkv, MoE split) as an all-to-all rows -> columns ([R / tp, C] -> [R, C / tp], 1 / tp of the
# all-gather's bytes) and tt-metal's all_gather_minimal_matmul_async (the K all-gather under the matmul); its gathered
# input buffer is the rows all-gather's result, used by the sublayer's other linears. Same products and K order.
# MAGI2_TP_AGMM=1. "ft": the op's force_transpose.
TP_AGMM = {"on": os.environ.get("MAGI2_TP_AGMM", "1") == "1", "ft": os.environ.get("MAGI2_TP_AGMM_FT", "1") == "1"}
_CCL_ENV = os.environ.get("MAGI2_CCL_OPS", "rs")
CCL_OPS = {"rs": "rs" in _CCL_ENV.split(","), "ag": "ag" in _CCL_ENV.split(","),
           "rs_workers": int(os.environ.get("MAGI2_CCL_RS_WORKERS", "0"))}  # fmt: skip


def reduce_scatter(ccl, x: ttnn.Tensor, *, dim: int, mesh_axis: int) -> ttnn.Tensor:
    """ccl.reduce_scatter(x, dim, mesh_axis) (bf16 sums over the axis), or ttnn.reduce_scatter with CCL_OPS["rs"]."""
    w = CCL_OPS["rs_workers"] or None
    if CCL_OPS["rs"] and tuple(ccl.mesh_device.shape)[mesh_axis] > 1 and len(x.shape) == 4:
        try:
            return ttnn.reduce_scatter(x, dim, cluster_axis=mesh_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                       num_links=ccl.num_links, topology=ccl.reduce_scatter_topology,
                                       num_workers_per_link=w)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - any rejection: the manager's op from then on
            CCL_OPS["rs"] = False
            logger.warning(f"ttnn.reduce_scatter failed, using reduce_scatter_minimal_async: {type(e).__name__}: {e}")
    if w is not None and tuple(ccl.mesh_device.shape)[mesh_axis] > 1 and len(x.shape) == 4:
        return ttnn.experimental.reduce_scatter_minimal_async(
            x, persistent_output_buffers=None, barrier_semaphore=ccl.get_barrier_semaphore(mesh_axis), dim=dim,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(mesh_axis), num_links=ccl.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ccl.reduce_scatter_topology, cluster_axis=mesh_axis,
            **{**ccl.get_rs_hyperparams(x.shape), "num_workers_per_link": w},
        )  # fmt: skip
    return ccl.reduce_scatter(x, dim=dim, mesh_axis=mesh_axis)


def all_gather(ccl, x: ttnn.Tensor, *, dim: int, mesh_axis: int, use_hyperparams: bool = False) -> ttnn.Tensor:
    """ccl.all_gather(x, dim, mesh_axis), or ttnn.all_gather with CCL_OPS["ag"] (data movement either way)."""
    if CCL_OPS["ag"] and tuple(ccl.mesh_device.shape)[mesh_axis] > 1 and len(x.shape) == 4:
        try:
            return ttnn.all_gather(x, dim, cluster_axis=mesh_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=ccl.num_links, topology=ccl.topology)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - any rejection: the manager's op from then on
            CCL_OPS["ag"] = False
            logger.warning(f"ttnn.all_gather failed, using all_gather_async: {type(e).__name__}: {e}")
    return ccl.all_gather(x, dim=dim, mesh_axis=mesh_axis, use_hyperparams=use_hyperparams)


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
    # a per-core N that is a multiple of 4 (or 2) allows 1 x 4 (1 x 2) output subblocks: worth up to 25 % idle columns
    pn = next(c for c in (-(-pn // 4) * 4, -(-pn // 2) * 2, pn) if 4 * c <= 5 * pn)
    t0, t1 = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype)
    if t0 is None or t1 is None:
        return None
    t_out = _TILE_BYTES.get(dtype, 4096)
    kb = next((b for b in range(min(k, 8), 0, -1)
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


# a46: blockings for the full-size row counts (>= MM_BIG["min_rows"] rows per device, e.g. 14,496 at the 10 s clip),
# where the "wide" config's per-core output no longer fits L1 and ttnn's auto config ran (27-60 % of peak). Per
# (K tiles, N tiles, in dtype, out dtype) from the full-size sweep (test_a46_full.py::test_mm_sweep_full, job ids in
# the entries): ("mm", grid x, grid y, M block, K block, N block, subblock h, subblock w) = minimal_matmul, or
# ("mc2d", out_block_h, in0_block_w) = the 2D multicast with output blocks. Same fidelity / fp32 accumulation; the K
# blocking (accumulation order) may differ. MAGI2_MM_BIG=0: off.
MM_BIG = {"on": os.environ.get("MAGI2_MM_BIG", "1") != "0", "min_rows": 4096}
_BF = ("DataType.BFLOAT16",) * 3
MM_BIG_CFG: dict[tuple, tuple] = {  # job 254109 (b04u08, 160 W): ms current -> chosen, 14,496 rows
    (288, 128, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # dense up_gate K-concat 22.2 -> 8.0
    (96, 128, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # dense up_gate, video rows (MODSPLIT): not swept
    (288, 1, *_BF): ("mm", 12, 10, 8, 8, 1, 1, 1),  # dense linear_g K-concat 1.20 -> 0.92
    (96, 1, *_BF): ("mm", 12, 10, 16, 8, 1, 4, 1),  # linear_g 0.44 -> 0.38
    (96, 72, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # MoE-layer qkv 1.76 -> 1.70
    (72, 96, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # dense proj K-concat 1.83 -> 1.72
    (192, 96, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # dense down K-concat 4.20 -> 3.98
    (96, 24, *_BF): ("mm", 12, 10, 16, 8, 4, 1, 4),  # MoE split 0.98 -> 0.69
    (96, 20, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # shared fc1 0.95 -> 0.50
    (288, 20, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # modality fc1 K-concat 2.60 -> 1.23
    (64, 96, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # MoE output K-concat 1.76 -> 1.63
    (384, 2, *(("DataType.FLOAT32",) * 3)): ("mm", 12, 10, 8, 8, 2, 2, 2),  # post-adapter fp32 2.99 -> 2.30
    (44, 96, *_BF): ("mm", 12, 10, 8, 4, 8, 2, 2),  # a52 MoE output, video K (MOE_KSPLIT): not swept
    (96, 76, *_BF): ("mm", 12, 10, 8, 8, 8, 2, 2),  # a52 qkv + gate head (GQKV): not swept
}
# a52 sweeps 254810 (14,496 rows) / 254814 (row split, 14,592 rows), TDP off, ms current -> chosen (same winner in
# both); used with A52["tune"] (MAGI2_A52_TUNE=0: the a46 entries above)
MM_BIG_A52: dict[tuple, tuple] = {
    (96, 72, *_BF): ("mm", 12, 10, 8, 8, 4, 1, 4),  # MoE-layer qkv 1.76 -> 1.68 / 1.84 -> 1.82
    (24, 96, *_BF): ("mm", 12, 10, 8, 8, 4, 1, 4),  # attention proj 0.86 -> 0.74 / 0.90 -> 0.77 (was ttnn's wide config)
    (96, 128, *_BF): ("mm", 12, 10, 16, 8, 4, 1, 4),  # dense up_gate video 2.96 -> 2.86 / 3.25 -> 3.10
    (64, 96, *_BF): ("mm", 12, 10, 8, 8, 4, 1, 4),  # MoE output K-concat 1.64 -> 1.51 / 1.75 -> 1.56
    (44, 96, *_BF): ("mm", 12, 10, 8, 4, 4, 1, 4),  # MoE output video K (MOE_KSPLIT) 1.26 -> 1.16 / 1.28 -> 1.21
}
# MODSPLIT tails (1,024 .. min_rows rows: 1,280 rows, 2,048 with the row split), with A52["tune"]
MM_TAIL_A52: dict[tuple, tuple] = {
    (288, 1, *_BF): ("mm", 12, 10, 8, 8, 1, 1, 1),  # dense linear_g tail 0.48 -> 0.19 / 0.23 -> 0.23
    (288, 128, *_BF): ("mm", 12, 10, 8, 8, 4, 1, 4),  # dense up_gate tail 0.79 -> 0.76 / 1.44 -> 1.30
    (288, 20, *_BF): ("mm", 12, 10, 8, 4, 8, 2, 2),  # modality fc1 tail 0.18 -> 0.18 / 0.29 -> 0.25
}
# a52: exact-shape blockings (M tiles, K tiles, N tiles, in dtype, weight dtype, out dtype) -> MM_BIG_CFG format,
# looked up first with A52["tune"] at any row count (the MODSPLIT tails' 1,280 rows too). Filled by
# test_a52_full.py's sweep (in-job) or the table below.
MM_TUNE: dict[tuple, tuple] = {}
# the low-precision configuration's bf8 weights (MM_BF8): the same blockings (not swept separately)
MM_BIG_CFG.update({(k, n, a, "DataType.BFLOAT8_B", o): c for (k, n, a, w, o), c in list(MM_BIG_CFG.items())
                   if w == "DataType.BFLOAT16"})  # fmt: skip


def _big_matmul(x: ttnn.Tensor, w: ttnn.Tensor, compute, dtype):
    xs, ws = list(x.padded_shape), list(w.padded_shape)
    if any(d != 1 for d in xs[:-2]):
        return None
    k, n, m = xs[-1] // TILE, ws[-1] // TILE, xs[-2] // TILE
    dts = (str(x.dtype), str(w.dtype), str(dtype))
    tune = A52["tune"]
    cfg = MM_TUNE.get((m, k, n, *dts)) if tune and MM_TUNE else None
    if cfg is None:
        if xs[-2] < MM_BIG["min_rows"]:
            if not tune or xs[-2] < 512:
                return None
            cfg = MM_TAIL_A52.get((k, n, *dts[:1], "DataType.BFLOAT16", *dts[2:])) if dts[1] in (
                "DataType.BFLOAT16", "DataType.BFLOAT8_B") else None
        else:
            key = (k, n, *dts)
            key16 = (k, n, dts[0], "DataType.BFLOAT16", dts[2])
            cfg = (MM_BIG_A52.get(key16) if tune and dts[1] in ("DataType.BFLOAT16", "DataType.BFLOAT8_B") else None) \
                or MM_BIG_CFG.get(key)  # fmt: skip
    if cfg is None:
        return None
    return run_mm_cfg(x, w, cfg, compute, dtype)


def run_mm_cfg(x: ttnn.Tensor, w: ttnn.Tensor, cfg: tuple, compute, dtype) -> ttnn.Tensor:
    """x @ w with a blocking in MM_BIG_CFG's format ("mm", ... minimal_matmul / "mc2d", ... 2D multicast)."""
    m, n = x.padded_shape[-2] // TILE, w.padded_shape[-1] // TILE
    if cfg[0] == "auto":
        return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=compute)
    if cfg[0] == "mm":
        _, gx, gy, mb, kb, nb, sh, sw = cfg
        mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw,
                                      compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip
        return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=mc, compute_kernel_config=compute,
                                                dtype=dtype)  # fmt: skip
    _, obh, kb = cfg
    g = x.device().compute_with_storage_grid_size()
    pm, pn = -(-m // g.y), -(-n // g.x)
    sw = next(s for s in (4, 2, 1) if pn % s == 0)
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=1, out_subblock_w=sw,
        out_block_h=obh, out_block_w=pn, per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None)  # fmt: skip
    return ttnn.matmul(x, w, program_config=pc, dtype=dtype, compute_kernel_config=compute)


def matmul(x: ttnn.Tensor, w: ttnn.Tensor, *, compute, dtype, bias: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """x @ w (+ bias) with the `MM` blockings where they apply, else ttnn's auto config (same math either way)."""
    xs, ws = list(x.padded_shape), list(w.padded_shape)
    n_t = ws[-1] // TILE
    w_flat = all(d == 1 for d in ws[:-2])
    if MM_BIG["on"] and MM_BIG_CFG and bias is None and w_flat and x.layout == ttnn.TILE_LAYOUT:
        key = ("big", tuple(xs), tuple(ws), x.dtype, w.dtype, dtype)
        if key not in _MM_BAD:
            try:
                y = _big_matmul(x, w, compute, dtype)
                if y is not None:
                    return y
            except Exception as e:  # noqa: BLE001 - any rejection: the other configs for this shape from then on
                _MM_BAD.add(key)
                logger.warning(f"big matmul config rejected for {key}: {e}")
    # bf8 weights (low-precision configuration only) take the MM blockings with MM_BF8 (MAGI2_LP_MM, default on since
    # 252564: one-step PCC vs lossless as without; the 0.983 cond audio of 250192 came from a noisy lossless reference)
    if (bias is None and w_flat and (w.dtype != ttnn.bfloat8_b or MM_BF8["on"]) and x.layout == ttnn.TILE_LAYOUT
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


# a74 (stage 4 session 22, the lossless rule "bf16 with HiFi2 math and fp32 accumulation"): the bf16 linears
# (attention qkv / gate / o-proj incl. the fused all-gather and reduce-scatter matmuls, dense MLP, MoE split / merge /
# shared experts, refiner linears) and the routed experts (expert kernel, unified_routed_expert_ffn precise mode,
# tiered path) run HiFi2 with fp32 accumulation. HiFi4 stays where exactness needs it: the router, mHC, norms, RoPE,
# the 0/1 selection / permutation matmuls and the fp32 adapters. MAGI2_HIFI4=1 restores HiFi4 for all of them.
LIN_FID = {"hifi4": os.environ.get("MAGI2_HIFI4", "0") == "1"}
# Session 24: MAGI2_EXPERT_HIFI4=1 puts only the routed experts back on HiFi4 (the MoE layer tests' RMSE/std is 1.40 %
# at HiFi2 against the 1 % bar, 257421; 0.58 % at HiFi4).
LIN_FID["experts_hifi4"] = os.environ.get("MAGI2_EXPERT_HIFI4", "0") == "1"
# Session 24: the MoE split linear's output is the exact fp32 router's input: at HiFi2 the MoE layer test's top-6
# agreement with the CPU reference fell from 0.9918 to 0.9697 (257464); on HiFi4 it is 0.9918 again (257477) for +11 ms
# per full-size preview CFG step (257479, 160 W). Default on; MAGI2_SPLIT_HIFI4=0: the linear fidelity.
LIN_FID["split_hifi4"] = os.environ.get("MAGI2_SPLIT_HIFI4", "1") == "1"


def linear_fidelity() -> ttnn.MathFidelity:
    """The lossless bf16 linears' / routed experts' math fidelity: HiFi2 (default) or HiFi4 (MAGI2_HIFI4=1)."""
    return ttnn.MathFidelity.HiFi4 if LIN_FID["hifi4"] else ttnn.MathFidelity.HiFi2


def expert_fidelity() -> ttnn.MathFidelity:
    """The lossless routed experts' math fidelity: linear_fidelity(), or HiFi4 with MAGI2_EXPERT_HIFI4=1."""
    return ttnn.MathFidelity.HiFi4 if LIN_FID["experts_hifi4"] else linear_fidelity()


def linear_compute(device, experts: bool = False, router_input: bool = False) -> ttnn.DeviceComputeKernelConfig:
    """hifi4's config at linear_fidelity() (expert_fidelity() with `experts`; HiFi4 for the router's input linear with
    MAGI2_SPLIT_HIFI4=1) (fp32 dest, packer L1 accumulation)."""
    if router_input and LIN_FID["split_hifi4"]:
        fid = ttnn.MathFidelity.HiFi4
    else:
        fid = expert_fidelity() if experts else linear_fidelity()
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fid,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def set_linear_fidelity(root, hifi4: bool) -> None:
    """Switch a built model (preview or refiner) between the lossless HiFi2 and HiFi4 linears / routed experts (same-
    job A/B). Only the lossless items move: linears with bf16 weights, and MoE expert configs not set by the low-
    precision configuration. Drops a captured trace (made with the old configs)."""
    LIN_FID["hifi4"] = hifi4
    if hasattr(root, "release_trace"):
        root.release_trace()
    cfg = linear_compute(root.layout.mesh_device)
    for mod in root._all_modules():
        if isinstance(mod, MagiLinear) and mod.weight.dtype == ttnn.bfloat16:
            mod.compute = linear_compute(root.layout.mesh_device, router_input=True) if mod.router_input else cfg
        elif hasattr(mod, "expert_compute") and hasattr(mod, "fused_precise"):  # CoreMultiHeadMoE
            if getattr(mod, "lp_expk_fidelity", None) is None and getattr(mod, "fused_compute", None) is None \
                    and not getattr(mod, "bf8_experts", False):  # fmt: skip
                mod.expert_compute = mod.fused_precise = linear_compute(root.layout.mesh_device, experts=True)
        rw = mod.__dict__.get("_rows_w")  # refiner row-split weights (refiner_rows.RowWeights)
        if rw is not None and hasattr(mod, "attention"):
            rw.compute = mod.attention.linear_qkv.compute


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
    # column-split residual (PreviewLayer, MAGI2_COLSPLIT): while set, `all_reduce` / `matmul_all_reduce` stop after
    # the reduce-scatter (device t keeps output columns t * C / tp ...: its own columns), no all-gather
    rs_only: bool = False
    # a50 row-split residual (PreviewLayer._forward_rowsplit): with rs_only, the reduce-scatter along the rows (dim 2:
    # device t keeps rows t * R / tp ... of the sum, all columns) instead of the columns
    rs_rows: bool = False

    @property
    def sp(self) -> int:
        return tuple(self.mesh_device.shape)[self.sp_axis]

    @property
    def tp(self) -> int:
        return tuple(self.mesh_device.shape)[self.tp_axis]

    def all_reduce(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Sum of `x` [1, 1, R, C] over the tensor-parallel axis, on every device (bf16 collectives); with `rs_only`
        each device's column chunk of the sum only."""
        if self.tp == 1:
            return x
        x = ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x
        if self.rs_only and self.rs_rows:
            return reduce_scatter(self.ccl_manager, x, dim=2, mesh_axis=self.tp_axis)
        x = reduce_scatter(self.ccl_manager, x, dim=3, mesh_axis=self.tp_axis)
        if self.rs_only:
            return x
        return all_gather(self.ccl_manager, x, dim=3, mesh_axis=self.tp_axis, use_hyperparams=CCL_HYPER["on"])

    def tp_sum(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Exact-fp32 sum over the tensor-parallel axis of small fp32 partials x [1, 1, R, W] (row statistics), the
        same bits on every device: an all-gather along the rows (data movement), then fp32 adds in device order."""
        if self.tp == 1:
            return x
        assert x.dtype == ttnn.float32 and x.padded_shape[-2] == x.shape[-2], (x.dtype, x.shape, x.padded_shape)
        r, w = x.shape[-2], x.shape[-1]
        g = self.ccl_manager.all_gather(x, dim=2, mesh_axis=self.tp_axis, use_hyperparams=False)  # [1, 1, tp * R, W]
        acc = None
        for t in range(self.tp):
            part = ttnn.slice(g, [0, 0, t * r, 0], [1, 1, (t + 1) * r, w])
            acc = part if acc is None else ttnn.add(acc, part, dtype=ttnn.float32)
        ttnn.deallocate(g)
        return acc

    def tp_gather_cols(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """All-gather over the tensor-parallel axis along the last dim (data movement; device t's x at columns
        t * W ...): the fp32 statistics partials of mhc_stats._finish_tp."""
        return self.ccl_manager.all_gather(x, dim=3, mesh_axis=self.tp_axis, use_hyperparams=False)

    def cols_local(self, s: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """[1, 1, R, n * C] (n streams side by side, the same on every TP device) -> [1, 1, R, n * C / tp]: device t
        keeps columns t * C / tp ... of each stream, streams side by side (local slices, no fabric)."""
        r, c = s.shape[-2], s.shape[-1] // n
        parts = [ttnn.mesh_partition(ttnn.slice(s, [0, 0, 0, i * c], [1, 1, r, (i + 1) * c]), 3,
                                     cluster_axis=self.tp_axis) for i in range(n)]  # fmt: skip
        out = ttnn.concat(parts, dim=-1)
        for p in parts:
            ttnn.deallocate(p)
        return out

    def cols_full(self, s: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """Inverse of `cols_local`: each stream's local columns all-gathered over TP, streams side by side."""
        r, c = s.shape[-2], s.shape[-1] // n
        parts = [self.ccl_manager.all_gather(ttnn.slice(s, [0, 0, 0, i * c], [1, 1, r, (i + 1) * c]), dim=3,
                                             mesh_axis=self.tp_axis, use_hyperparams=False) for i in range(n)]  # fmt: skip
        out = ttnn.concat(parts, dim=-1)
        for p in parts:
            ttnn.deallocate(p)
        return out

    def rows_local(self, s: ttnn.Tensor) -> ttnn.Tensor:
        """a50: [1, 1, R, C] (the same on every TP device) -> [1, 1, R / tp, C]: device t keeps rows t * R / tp ...
        (a local slice, no fabric)."""
        return ttnn.mesh_partition(s, 2, cluster_axis=self.tp_axis)

    def rows_full(self, s: ttnn.Tensor) -> ttnn.Tensor:
        """Inverse of `rows_local`: the rows all-gathered over TP in device order. ROWS_AG (MAGI2_ROWS_AG=1): by
        ttnn.all_gather (data movement only)."""
        if ROWS_AG["on"] and self.tp > 1:
            try:
                return ttnn.all_gather(s, 2, cluster_axis=self.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                       num_links=self.ccl_manager.num_links, topology=self.ccl_manager.topology)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - the async op from then on
                ROWS_AG["on"] = False
                logger.warning(f"ttnn.all_gather of the row-split rows failed, using the async op: {e}")
        return all_gather(self.ccl_manager, s, dim=2, mesh_axis=self.tp_axis, use_hyperparams=CCL_HYPER["on"])

    def tp_all_to_all(self, x: ttnn.Tensor, split_dim: int, cat_dim: int) -> ttnn.Tensor:
        """a61: all-to-all over TP: x split into tp pieces along split_dim (piece j to device j), the received
        pieces concatenated along cat_dim in device order (data movement). The op's in_dim is the concatenated dim,
        out_dim the split one (job 255285: [R, 768] with in_dim 2, out_dim 3 -> [4 R, 192])."""
        ccl = self.ccl_manager
        return ttnn.experimental.all_to_all_async_generic(
            x, in_dim=cat_dim, out_dim=split_dim, num_links=ccl.num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ccl.topology, cluster_axis=self.tp_axis)  # fmt: skip

    def full_k_weight(self, w: ttnn.Tensor) -> ttnn.Tensor:
        """a61: a row-parallel weight's TP shards [K_local, N] stacked in TP order, [tp * K_local, N] on every
        device (all-gather, once per weight tensor)."""
        cache = self.__dict__.setdefault("_a61_wfull", {})
        hit = cache.get(id(w))
        if hit is None or hit[0] is not w:
            k, n = w.shape[-2], w.shape[-1]
            g = ttnn.all_gather(ttnn.reshape(w, [1, 1, k, n]), 2, cluster_axis=self.tp_axis,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=self.ccl_manager.num_links,
                                topology=self.ccl_manager.topology)  # fmt: skip
            hit = cache[id(w)] = (w, ttnn.reshape(g, [*list(w.shape)[:-2], self.tp * k, n]))
        return hit[1]

    def full_n_weight(self, w: ttnn.Tensor) -> ttnn.Tensor:
        """a61: a column-parallel weight's TP shards [K, N_local] side by side in TP order, [K, tp * N_local] on
        every device (all-gather, once per weight tensor)."""
        cache = self.__dict__.setdefault("_a61_wfull_n", {})
        hit = cache.get(id(w))
        if hit is None or hit[0] is not w:
            k, n = w.shape[-2], w.shape[-1]
            g = ttnn.all_gather(ttnn.reshape(w, [1, 1, k, n]), 3, cluster_axis=self.tp_axis,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=self.ccl_manager.num_links,
                                topology=self.ccl_manager.topology)  # fmt: skip
            hit = cache[id(w)] = (w, ttnn.reshape(g, [*list(w.shape)[:-2], k, self.tp * n]))
        return hit[1]

    def rows_full_mm(self, xn: ttnn.Tensor, lin: MagiLinear, small: tuple = ()) -> ttnn.Tensor | None:
        """a61 TP_AGMM, in place of rows_full(xn) for a sublayer whose only consumers of the gathered rows are `lin`
        and the narrow column-parallel linears `small`: lin(x_full) by the all-to-all rows -> columns + the fused
        all-gather matmul (K gathered), each small linear on the local rows against its weight's TP shards side by
        side + an all-to-all columns -> rows of the (narrow) output. The results are left in the linears
        (`MagiLinear.forward` returns them when called with the returned tensor, a stand-in for x_full: it holds
        this device's column chunk of the rows, not x_full). None if it does not apply (then rows_full as before)."""
        lins = (lin, *small)
        if not (TP_AGMM["on"] and self.tp > 1 and all(li.num_modality == 1 and li.bias is None for li in lins)
                and len(xn.shape) == 4 and xn.dtype == ttnn.bfloat16 and xn.shape[-2] == xn.padded_shape[-2]
                and xn.padded_shape[-1] % (self.tp * TILE) == 0):  # fmt: skip
            return None
        from ....utils.matmul import get_agmm_config

        try:
            ccl, w = self.ccl_manager, lin.weight.data
            outs = []
            for s in small:
                gl = matmul(xn, self.full_n_weight(s.weight.data), compute=s.compute, dtype=ttnn.bfloat16)
                outs.append(self.tp_all_to_all(gl, 3, 2))  # [1, 1, R, N_local]
                ttnn.deallocate(gl)
            xc = self.tp_all_to_all(xn, 3, 2)  # [1, 1, R, C / tp]
            m, k, n = xc.padded_shape[-2], w.padded_shape[-2], w.padded_shape[-1]
            _, cfg, workers = get_agmm_config(m, k, n, full_grid=self.mesh_device.compute_with_storage_grid_size(),
                                              cluster_size=self.tp, num_links=ccl.num_links,
                                              force_transpose=TP_AGMM["ft"])  # fmt: skip
            buf = ccl.get_ag_ping_pong_buffer(xc.shape, -1, self.tp_axis, dtype=xc.dtype)
            y = ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=xc, weight_tensor=w, bias_tensor=None, config=cfg, compute_kernel_config=lin.compute,
                persistent_output_buffer=buf, multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(self.tp_axis),
                num_links=ccl.num_links, topology=ccl.topology, cluster_axis=self.tp_axis, barrier_semaphore=None,
                force_transpose=TP_AGMM["ft"], num_workers_per_link=workers, num_buffers_per_channel=24, chunks=1,
                dtype=ttnn.bfloat16)[0]  # fmt: skip
        except Exception as e:  # noqa: BLE001 - any rejection: rows_full + matmul from then on
            TP_AGMM["on"] = False
            logger.warning(f"a61 all-to-all + all-gather matmul failed, using the rows all-gather: {type(e).__name__}: {e}")
            return None
        # job 255299: the op's gathered-input buffer did not always hold x_full afterwards: not used
        lin._a61_pre = (xc, y)
        for s, o in zip(small, outs):
            s._a61_pre = (xc, o)
        return xc

    def a2a_ok(self, x: ttnn.Tensor) -> bool:
        return (TP_A2A["on"] and self.rs_only and self.rs_rows and self.tp > 1 and len(x.shape) == 4
                and x.padded_shape[-1] // TILE <= TP_A2A["max_k"]
                and x.shape[-2] == x.padded_shape[-2] and x.padded_shape[-2] % (self.tp * TILE) == 0)  # fmt: skip

    def matmul_sum(self, x: ttnn.Tensor, w: ttnn.Tensor, compute) -> ttnn.Tensor:
        """all_reduce(x @ w) (bf16 out); on the row-split residual with TP_A2A: the all-to-all + full-K matmul."""
        if self.a2a_ok(x):
            try:
                if x.padded_shape[-1] // TILE >= TP_A2A["mmrs_min_k"] and w.dtype == ttnn.bfloat16:
                    # fused matmul + reduce-scatter along the columns, then the all-to-all columns -> rows (the
                    # reduce-scatter's bf16 partial sums as before, another order)
                    rs_rows, self.rs_rows = self.rs_rows, False
                    try:
                        yc = self.matmul_all_reduce(x, w, compute)  # [1, 1, R, N / tp]
                    finally:
                        self.rs_rows = rs_rows
                    y = self.tp_all_to_all(yc, 2, 3)
                    ttnn.deallocate(yc)
                    return y
                xa = self.tp_all_to_all(x, 2, 3)  # [1, 1, R / tp, tp * K_local]
                wf = self.full_k_weight(w)
                cfg = TP_A2A["mm"].get((wf.padded_shape[-2] // TILE, wf.padded_shape[-1] // TILE))
                y = run_mm_cfg(xa, wf, cfg, compute, ttnn.bfloat16) if cfg else \
                    matmul(xa, wf, compute=compute, dtype=ttnn.bfloat16)  # fmt: skip
                ttnn.deallocate(xa)
                return y
            except Exception as e:  # noqa: BLE001 - any rejection: matmul, then the reduce-scatter
                TP_A2A["on"] = False
                logger.warning(f"a61 all-to-all + full-K matmul failed, using the reduce-scatter: {type(e).__name__}: {e}")
        return self.all_reduce(matmul(x, w, compute=compute, dtype=ttnn.bfloat16))

    def linear_all_reduce(self, lin: MagiLinear, x: ttnn.Tensor, masks=None) -> ttnn.Tensor:
        """all_reduce(lin(x, masks)) (a row-parallel linear summed over TP, bf16); with MMRS the matmul and the
        reduce-scatter as one fused op (tt_dit's minimal_matmul_strided_reduce_scatter_async), then the all-gather.
        a61 TP_A2A (row-split residual, one modality): `matmul_sum`'s all-to-all + full-K matmul."""
        if lin.num_modality == 1 and lin.bias is None and self.a2a_ok(x):
            return self.matmul_sum(x, lin.weight.data, lin.compute)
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
        if self.rs_only and self.rs_rows:  # a50: the matmul, then the reduce-scatter along the rows (a61: matmul_sum)
            return self.matmul_sum(x, w, compute)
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
        if self.rs_only:
            return out
        return all_gather(ccl, out, dim=3, mesh_axis=self.tp_axis, use_hyperparams=CCL_HYPER["on"])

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
    tail: list[tuple[int, int]] | None = None  # a46: row-tile ranges with modality != 0 rows on some device
    tail_real: list[tuple[int, int]] | None = None  # a52: ... with audio / text rows (padding rows excluded)


def tail_of(masks) -> list[tuple[int, int]] | None:
    """The MODSPLIT tail row-tile ranges: audio / text rows only with A52["tailreal"] (the padding rows then take the
    video weight's product instead of zeros; they are never read back), else every row-tile with modality != 0."""
    t = getattr(masks, "tail_real", None) if A52["tailreal"] else None
    return t if t else getattr(masks, "tail", None)


def modality_masks(modality_of_row: torch.Tensor, layout: MeshLayout, num_modality: int = 3,
                   extras: bool = True) -> ModalityMasks:  # fmt: skip
    """Per-row 0/1 masks [1, 1, R, 1] fp32 (sharded over SP) from a host vector of modality ids per padded row
    (-1 for padding); with `extras` also their one-hot rows (`ModalityMasks.onehot`) and bf16 copies
    (`ModalityMasks.bf16`), which switch on the fused multi-modality norms and linears."""
    host = [(modality_of_row == m).float().view(1, 1, -1, 1) for m in range(num_modality)]
    masks = ModalityMasks(layout.rows(h, dtype=ttnn.float32) for h in host)
    # a46: local row-tiles [a, b) that hold a row of modality != 0 (or padding) on some SP device (MODSPLIT)
    sp = getattr(layout, "sp", 1)
    if modality_of_row.shape[0] % (sp * TILE) == 0:
        local = modality_of_row.shape[0] // sp
        other = (modality_of_row.view(sp, local) != 0).any(dim=0).nonzero()
        if len(other):
            masks.tail = [(int(other.min()) // TILE, local // TILE)]
        # a52: the row-tiles with audio / text rows only (not the padding rows after them)
        real = (modality_of_row.view(sp, local) > 0).any(dim=0).nonzero()
        if len(real):
            masks.tail_real = [(int(real.min()) // TILE, int(real.max()) // TILE + 1)]
    if not extras:
        return masks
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
        from . import a36_kernels as a36k

        hit = PRE_SS.pop(id(x), None)
        if (hit is not None and hit[0] is x and a36k.A36["pmss"] and x.dtype == ttnn.bfloat16 and _eltwise_ok(x)
                and (self.num_modality == 1 or masks is not None)):  # fmt: skip
            # a36 "pmss": the row sums of squares from the pre mix's partials (no row_sumsq), the multiply / rsqrt
            # in norm_apply; another fp32 summation order: checked close (not bitwise) once per shape
            from .eltwise_kernel import norm_apply

            mk = list(masks)[: self.num_modality] if self.num_modality > 1 else None
            fast = lambda: norm_apply(x, hit[1], self._weight_bcast(), mk, dtype=dtype or ttnn.float32,  # noqa: E731
                                      ss=(1.0 / x.shape[-1], self.eps), parts=hit[2])  # fmt: skip
            got = a36k.checked("pmss", (tuple(x.padded_shape), self.num_modality, dtype), fast,
                               lambda: self._exact_tail(x, sumsq(x), masks, dtype), close=True)  # fmt: skip
            if got is not None:
                return got
        x_in = x
        ss = sumsq(x)

        if (a36k.A36["nrs"] and x_in.dtype == ttnn.bfloat16 and _eltwise_ok(x_in) and SUMSQ["on"]
                and ss.dtype == ttnn.float32 and (self.num_modality == 1 or masks is not None)):  # fmt: skip
            # a36: the scalar multiply (+eps) and rsqrt inside norm_apply (2 ops fewer), checked bitwise once
            from .eltwise_kernel import norm_apply

            mk = list(masks)[: self.num_modality] if self.num_modality > 1 else None
            inv = 1.0 / x.shape[-1]
            fast = lambda: norm_apply(x_in, ss, self._weight_bcast(), mk, dtype=dtype or ttnn.float32,  # noqa: E731
                                      ss=(inv, self.eps))  # fmt: skip
            got = a36k.checked("nrs", (tuple(x_in.padded_shape), self.num_modality, dtype), fast,
                               lambda: self._exact_tail(x_in, ss, masks, dtype))  # fmt: skip
            if got is not None:
                return got
        return self._exact_tail(x_in, ss, masks, dtype)

    def _exact_tail(self, x_in: ttnn.Tensor, ss: ttnn.Tensor, masks, dtype) -> ttnn.Tensor:
        """`exact` after the row sums of squares."""
        global _ADD_ACT_OK
        x = x_in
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

    def _weight_bcast_tp(self, layout: MeshLayout) -> ttnn.Tensor:
        """`_weight_bcast` split by columns over the TP axis: device t holds [1, 1, 32 * M, dim / tp] = columns
        t * dim / tp ... (exact copies)."""
        w_dev = self.weight.data
        hit = self._derived.get("bcast_tp")
        if hit is None or hit[0] is not w_dev:
            w = ttnn.to_torch(ttnn.get_device_tensors(w_dev)[0]).float().reshape(self.num_modality, 1, self.dim)
            wb = w.expand(self.num_modality, TILE, self.dim).reshape(1, 1, TILE * self.num_modality, self.dim)
            dev = tensor.from_torch(wb.contiguous(), device=self.mesh_device, dtype=ttnn.float32,
                                    mesh_axes=[None, None, None, layout.tp_axis])  # fmt: skip
            hit = self._derived["bcast_tp"] = (w_dev, dev)
        return hit[1]

    def colsplit(self, x: ttnn.Tensor, masks, layout: MeshLayout, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """`exact` on a column-split input: x [1, 1, R, dim / tp] bf16 = this TP device's columns of the rows. The row
        sum of squares is this device's partial (row_sumsq) summed over TP in fp32 (`MeshLayout.tp_sum`): the same
        squares added in another order; mean, eps, rsqrt and the apply as `exact` on the local columns (norm_apply
        with the local weight columns). Returns the local columns of `exact`'s output in `dtype`."""
        global _ADD_ACT_OK
        assert x.shape[-1] * layout.tp == self.dim and _eltwise_ok(x), (x.shape, self.dim)
        ss = layout.tp_sum(sumsq(x))
        ms = None
        if _ADD_ACT_OK:
            try:
                ms = ttnn.multiply(ss, 1.0 / self.dim,
                                   activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, self.eps)])  # fmt: skip
            except Exception:  # noqa: BLE001 - scalar multiply without post activations: two ops
                _ADD_ACT_OK = False
        if ms is None:
            ms = ttnn.add(ttnn.multiply(ss, 1.0 / self.dim), self.eps)
        from .eltwise_kernel import norm_apply

        m = list(masks)[: self.num_modality] if self.num_modality > 1 else None
        return norm_apply(x, ttnn.rsqrt(ms), self._weight_bcast_tp(layout), m, dtype=dtype)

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
        lp_fused = self.lp_fused and x.padded_shape[-2] < LP_NORM["fused_max_rows"]
        if not self.can_fuse(masks) or (rope is None and not (FUSED_NORM or lp_fused)):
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
        # a74: bf16 weights at the lossless linear fidelity (HiFi2, MAGI2_HIFI4=1: HiFi4); fp32 (adapters) HiFi4
        self.compute = linear_compute(layout.mesh_device) if dtype == ttnn.bfloat16 else hifi4(layout.mesh_device)
        self.router_input = False  # the MoE split linear (feeds the router): set_router_input()

    def set_router_input(self) -> None:
        """Mark this linear as the exact router's input (HiFi4 with MAGI2_SPLIT_HIFI4=1, else the linear fidelity)."""
        self.router_input = True
        if self.weight.dtype == ttnn.bfloat16:
            self.compute = linear_compute(self.layout.mesh_device, router_input=True)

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

    def _w0(self) -> ttnn.Tensor:
        """The modality-0 (video) block of the weight, [in, n] per device (a copy, made once)."""
        w = self.weight.data
        hit = getattr(self, "_w0c", None)
        if hit is None or hit[0] is not w:
            n = w.shape[-1] // self.num_modality
            hit = self._w0c = (w, ttnn.slice(w, [0, 0], [w.shape[0], n]))
        return hit[1]

    def _modsplit(self, x: ttnn.Tensor, masks, dtype) -> ttnn.Tensor:
        """a46 (MODSPLIT): y = x @ W_video on every row, then the tail row-tiles (`masks.tail`: the local row-tile
        ranges holding audio / text rows on some device, at the end of each sequence's rows) again by the K-concat
        matmul and written over y's rows in place. Video rows: the same products, another K blocking."""
        from .eltwise_kernel import mask_kcat, patch_rows

        tail = tail_of(masks)
        assert 1 <= len(tail) <= 2
        y = matmul(x, self._w0(), compute=self.compute, dtype=dtype)
        n0 = tail[0][1] - tail[0][0]
        d1 = tail[1][0] if len(tail) > 1 else 0
        xc = None
        if A52["remap"]:
            try:
                xc = mask_kcat(x, list(masks)[: self.num_modality], rows=(n0, tail[0][0], d1, sum(b - a for a, b in tail)))
            except Exception as e:  # noqa: BLE001 - any rejection: the slices + concat from then on
                A52["remap"] = False
                logger.warning(f"a52 row-remapped mask_kcat failed, using slices: {type(e).__name__}: {e}")
        if xc is not None:
            yt = matmul(xc, self._kcat_weight(), compute=self.compute, dtype=dtype)
            ttnn.deallocate(xc)
            patch_rows(y, yt, n0, tail[0][0], d1)
            ttnn.deallocate(yt)
            return y
        cache = masks.__dict__.setdefault("_tail_masks", {})
        key = (tuple(tail), self.num_modality)
        if key not in cache:
            ms = [ttnn.concat([ttnn.slice(m, [0, 0, a * TILE, 0], [1, 1, b * TILE, m.shape[-1]]) for a, b in tail], dim=2)
                  if len(tail) > 1 else ttnn.slice(m, [0, 0, tail[0][0] * TILE, 0], [1, 1, tail[0][1] * TILE, m.shape[-1]])
                  for m in list(masks)[: self.num_modality]]  # fmt: skip
            cache[key] = ms
        xs = [ttnn.slice(x, [0, 0, a * TILE, 0], [1, 1, b * TILE, x.shape[-1]]) for a, b in tail]
        xt = ttnn.concat(xs, dim=2) if len(xs) > 1 else xs[0]
        xc = mask_kcat(xt, cache[key])
        yt = matmul(xc, self._kcat_weight(), compute=self.compute, dtype=dtype)
        for t in (*xs, xt, xc) if len(xs) > 1 else (xt, xc):
            ttnn.deallocate(t)
        patch_rows(y, yt, n0, tail[0][0], d1)
        ttnn.deallocate(yt)
        return y

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None, *, dtype=ttnn.bfloat16,
                weight: ttnn.Tensor | None = None) -> ttnn.Tensor:  # fmt: skip
        """x [1, 1, R, in(_local)] -> [1, 1, R, local_out]. With several modalities each row keeps its own (fp32).
        `weight`: a derived copy of the weight to use instead (the K-concatenated layout when `uses_kcat`).
        uses_kcat: y = [m_0 x | m_1 x | m_2 x] @ [W_0; W_1; W_2] with the bf16 row masks m: each row's sum holds
        only its modality's products (the rest are exact zeros), rounded once to `dtype` as before."""
        pre = self.__dict__.pop("_a61_pre", None)  # a61 MeshLayout.rows_full_mm: this linear of x, already computed
        if pre is not None:
            if pre[0] is x and weight is None and dtype == ttnn.bfloat16:
                return pre[1]
            ttnn.deallocate(pre[1])
        if self.uses_kcat(masks):
            if (MODSPLIT["on"] and weight is None and tail_of(masks)
                    and x.padded_shape[-2] >= MODSPLIT["min_rows"] and _eltwise_ok(x)):  # fmt: skip
                try:
                    return self._modsplit(x, masks, dtype)
                except Exception as e:  # noqa: BLE001 - any rejection: the K-concat on every row from then on
                    MODSPLIT["on"] = False
                    logger.warning(f"modality split linear failed, K-concat on all rows: {type(e).__name__}: {e}")
            xc = None
            if _eltwise_ok(x) and len(masks) >= self.num_modality:
                try:
                    from .eltwise_kernel import mask_kcat

                    xc = mask_kcat(x, list(masks)[: self.num_modality])
                except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
                    _eltwise_failed("mask_kcat", e)
            if xc is None:
                xc = ttnn.concat([ttnn.multiply(x, mb) for mb in masks.bf16], dim=-1)
            y = matmul_rf(xc, self._kcat_weight() if weight is None else weight, compute=self.compute, dtype=dtype,
                          minimal=_minimal_of(self))  # fmt: skip
            ttnn.deallocate(xc)
            return y
        y = matmul_rf(x, self.weight.data if weight is None else weight,
                      bias=self.bias.data if self.bias is not None else None, minimal=_minimal_of(self),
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
    from . import a36_kernels as a36k

    if a36k.A36["swiglu"] and f32 and dtype == ttnn.bfloat16 and a36k._ok(h, ttnn.bfloat16) \
            and h.shape[-1] == h.padded_shape[-1] and h.shape[-1] % 64 == 0:  # fmt: skip
        got = a36k.checked("swiglu", tuple(h.padded_shape), lambda: a36k.swiglu7(h),
                           lambda: _swiglu7_halves_ops(h, dtype, f32))  # fmt: skip
        if got is not None:
            return got
    return _swiglu7_halves_ops(h, dtype, f32)


def _swiglu7_halves_ops(h: ttnn.Tensor, dtype, f32: bool) -> ttnn.Tensor:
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


# a59: ring SDPA also on the reserved row's cores the ring all-gather leaves free (2 per link from the row's start):
# 12 x 9 + 8 = 116 workers instead of 108 on a 12 x 10 grid (MAGI2_SDPA_EXTRA=1; program_config.sub_core_grids).
SDPA_CCL_CORES = 4  # 2 links x 2 directions (CCLManager num_links 2)


def sdpa_setup(mesh_device, *, q_chunk: int, k_chunk: int, reserve: str, worker=None, extra: bool = False,
               ccl_cores: int = SDPA_CCL_CORES):  # fmt: skip
    """SDPA program config with one row ("row") or column ("column") of cores left for the ring's collectives, as the
    stage 1b op tests ran them (HiFi2, fp32_dest_acc off: streaming compute). extra (row reserve, full width): the
    reserved row's cores past the all-gather's also run SDPA (sub_core_grids)."""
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
    if extra:
        assert reserve == "row" and worker == (grid.x, grid.y - 1), "extra SDPA cores need the full-width row reserve"
        program_config.sub_core_grids = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(ccl_cores, grid.y - 1), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
        )
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    return program_config, compute, offset


def sdpa_auto_chunks(rows: int, heads: int, grid_x: int, grid_y: int, k_chunk: int = 512,
                     extra: int = 0) -> tuple[int, int | None]:  # fmt: skip
    """Ring SDPA Q chunk (rows) and worker grid width (None: full width) for `rows` local Q rows and `heads` local
    heads on a grid_x x grid_y worker grid (a34, measured at 160 W, 4x8 Galaxy). Cost: the busiest core's work,
    (Q chunks per core) x (chunk tiles + 1/3), full width; or, with one head per grid row (the worker grid as wide as
    a head's chunks, one chunk per core), chunk tiles + 1/3 - 1: the op then multicasts each head's K / V along its row
    instead of the store-and-forward chain. Ties: the larger chunk.
    Q chunks up to 8 tiles with 512-row K chunks (12 / 13 tiles do not fit L1), 14 with smaller K chunks.
    Test size (29 tiles), k 512: 96 rows, 10 wide: 340 vs 381 us (128 / 256, full width).
    Full size (226 tiles), k 512: 224 rows, 2 chunks per core: 7.54 vs 9.63 ms.
    K chunk 512 rather than 256: also closer to the fp32 reference at full size (sink test PCC 0.99988 vs 0.99975).
    extra: worker cores past the grid (sdpa_setup extra, full width only)."""
    max_q_tiles = 8 if k_chunk >= 512 else 14
    t = math.ceil(rows / TILE)
    cores = grid_x * grid_y + extra
    options = []
    for qt in range(1, max_q_tiles + 1):
        per_head = math.ceil(t / qt)
        options.append((math.ceil(heads * per_head / cores) * (qt + 1 / 3), -qt, None))
        if not extra and qt >= 2 and per_head <= grid_x and heads <= grid_y:
            options.append((qt + 1 / 3 - 1, -qt, per_head))
    _, neg_qt, width = min(options, key=lambda o: (o[0], o[1]))
    return -neg_qt * TILE, width


def sdpa_auto_chunks_extra(rows: int, heads: int, grid_x: int, grid_y: int, k_chunk: int, extra: int):
    """sdpa_auto_chunks with the reserved row's extra cores as an option (full width only): (q chunk rows, width or
    None, use the extra cores). Same cost model; the extra cores win when they cut the busiest core's Q chunks."""
    cost = lambda qt, per_core: per_core * (qt + 1 / 3)  # noqa: E731
    q0, w0 = sdpa_auto_chunks(rows, heads, grid_x, grid_y, k_chunk)
    t = math.ceil(rows / TILE)
    qt0 = q0 // TILE
    c0 = qt0 + 1 / 3 - 1 if w0 else cost(qt0, math.ceil(heads * math.ceil(t / qt0) / (grid_x * grid_y)))
    if extra <= 0:
        return q0, w0, False
    q1, _ = sdpa_auto_chunks(rows, heads, grid_x, grid_y, k_chunk, extra=extra)
    qt1 = q1 // TILE
    c1 = cost(qt1, math.ceil(heads * math.ceil(t / qt1) / (grid_x * grid_y + extra)))
    return (q1, None, True) if c1 < c0 else (q0, w0, False)


def sdpa_single_chunk(rows: int, heads: int, cores: int, busiest_tiles: int, max_q_tiles: int = 12) -> int | None:
    """Q chunk tiles that give every core at most one Q chunk (K / V then stream once per ring step instead of once
    per Q chunk, and Q and the running state stay in L1), if one of at least 8 and at most max_q_tiles tiles keeps the
    busiest core's Q tiles <= busiest_tiles; else None. a59: q384 / k384 on 116 cores at full size, 7.0 vs 7.2 ms, but
    RMSE/std 2.5 % vs fp32 on the structured preview sink test (bar 2 %): opt-in only (MAGI2_SDPA_EXTRA_K1)."""
    t = math.ceil(rows / TILE)
    for qt in range(8, max_q_tiles + 1):
        if heads * math.ceil(t / qt) <= cores and qt <= busiest_tiles:
            return qt
    return None


# a50 (row-split residual, transformer_magi2.ROWSPLIT): sequences padded so each SP device's rows split into whole
# tiles over the TP devices too (pad rows are padding as before). 1 = the old padding (multiple of 32 * sp).
ROW_PAD = {"tp": int(os.environ.get("MAGI2_ROW_PAD", "4" if os.environ.get("MAGI2_ROWSPLIT", "1") == "1" else "1")),
           # CFG pair (Magi2PreviewTransformer.cfg_sequences): "each" sequence to whole tiles per TP device, or only
           # the pair's total ("last": the extra tiles on the last sequence)
           "mode": os.environ.get("MAGI2_ROW_PAD_MODE", "each"), "force": None}


# a50: MeshLayout.rows_full by ttnn.all_gather: mixed (254716 -21 ms, 254769 +15 ms per CFG step): off by default
ROWS_AG = {"on": os.environ.get("MAGI2_ROWS_AG", "0") == "1"}


def padded_len(n: int, sp: int) -> int:
    force = ROW_PAD.get("force")  # (tests: the next sequences' padded length, list consumed in order)
    if force:
        return force.pop(0)
    q = TILE * sp * max(1, ROW_PAD["tp"])
    return math.ceil(n / q) * q


def _minimal_matmul(x: ttnn.Tensor, w: ttnn.Tensor, *, compute, dtype) -> ttnn.Tensor | None:
    """a45 (refiner, many rows per device): tt_dit's minimal_matmul with its blocking table / heuristic on the 11x10
    Galaxy grid; same fidelity and fp32 accumulation (only the blocking changes). None where it does not apply."""
    from ....utils.matmul import get_matmul_config, get_matmul_core_grid

    xs, ws = list(x.padded_shape), list(w.padded_shape)
    if any(d != 1 for d in xs[:-2]) or any(d != 1 for d in ws[:-2]) or ws[-1] // TILE <= 4:
        return None
    key = ("minimal", tuple(xs), tuple(ws), x.dtype, w.dtype, dtype)
    if key in _MM_BAD:
        return None
    try:
        grid = get_matmul_core_grid(x.device())
        cfg = get_matmul_config(xs[-2], xs[-1], ws[-1], grid, use_heuristic=True)
        return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg,
                                                compute_kernel_config=compute, dtype=dtype)  # fmt: skip
    except Exception as e:  # noqa: BLE001 - any rejection: the other paths for this shape from then on
        _MM_BAD.add(key)
        logger.warning(f"minimal_matmul rejected for {key}: {type(e).__name__}: {e}")
        return None


def matmul_rf(x: ttnn.Tensor, w: ttnn.Tensor, *, compute, dtype, bias: ttnn.Tensor | None = None,
              minimal: bool = False) -> ttnn.Tensor:  # fmt: skip
    """`matmul`, with `minimal` (refiner only, a45) tt_dit's minimal_matmul first (`_minimal_matmul`)."""
    if minimal and bias is None and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded():
        y = _minimal_matmul(x, w, compute=compute, dtype=dtype)
        if y is not None:
            return y
    return matmul(x, w, compute=compute, dtype=dtype, bias=bias)


def _minimal_of(lin) -> bool:
    """a45: `lin.mm_opts` ({"mm": bool}, set by the refiner on its linears) asks for minimal_matmul blockings; the
    preview's linears have none."""
    opts = getattr(lin, "mm_opts", None)
    return bool(opts and opts.get("mm"))
