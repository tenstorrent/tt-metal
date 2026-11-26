# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d_nhwc — ProgramDescriptor builder.

Implements op_design.md §Blocking Model on the host:
  * regime selection R1 (window cache) / R2 (direct gather), with the
    TT_CONV2D_NHWC_FORCE_REGIME=direct test hook read on every call;
  * the closed-form extent solve (occupancy / R10 n-split, coarsest fit
    against the l1_ledger.md total, spatial M-block shape);
  * the flat unit list (m_block, band, n_block) split across the grid.

Every block knob (block_h_out / block_w_out / block_n_tiles / block_k_tiles
and the buffer depths) is defined once here and handed to the kernels as a
named compile-time arg; every CB size and trip count derives from them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- CB slots (semantic names) ---------------------------------------------
CB_WINDOW_CACHE = 0  # reader-private: m-block input footprint (R1)
CB_FILL_CONSTANTS = 1  # reader-private: zero row + bias ones-panel
CB_IM2COL_ROWS = 2  # reader -> compute: RM panels (32 pixels x chunk)
CB_IM2COL_TILES = 3  # compute -> compute: tilized A K-block
CB_WEIGHT_TILES = 4  # reader -> compute: W K-block x n-block
CB_MATMUL_PARTIALS = 5  # compute: spill/reload + final block (SubblockMajor)
CB_OUTPUT_ROWS = 6  # compute -> writer: untilized tile-rows

# --- Block-schedule constants (op_design.md §Axes / §Buffer-depth knobs) -----
BLOCK_IMAGES = 1
BLOCK_BANDS = 1
IM2COL_ROWS_DEPTH = 2
WEIGHT_DEPTH = 2
OUTPUT_ROWS_DEPTH = 2
WINDOW_CACHE_DEPTH = 1
# Share of the allocatable worker L1 the CB set may use (headroom for anything
# else resident in L1 alongside the program).
L1_BUDGET_FRACTION = 0.85

FORCE_REGIME_ENV = "TT_CONV2D_NHWC_FORCE_REGIME"


def _cdiv(a, b):
    return -(-a // b)


@dataclass
class Plan:
    regime: str  # "window" (R1) or "direct" (R2)
    block_h_out: int
    block_w_out: int
    block_m_tiles: int
    block_n_tiles: int
    k_block_taps: int
    k_block_chunk_tiles: int
    block_k_tiles: int
    cache_rows: int
    cache_cols: int
    l1_bytes: int


def _k_split(g, block_k):
    """block_k_tiles -> (k_block_taps, k_block_chunk_tiles)."""
    if g.tap_tiles <= block_k:
        return min(g.num_taps, block_k // g.tap_tiles), g.tap_tiles
    return 1, block_k


def _cache_extent(g, bh, bw):
    rows = (bh - 1) * g.s_h + (g.kH - 1) * g.d_h + 1
    cols = (bw - 1) * g.s_w + (g.kW - 1) * g.d_w + 1
    return rows, cols


def _spatial_shape(g, regime, block_m):
    """Step 3 of the extent selection: (block_h_out, block_w_out) for a target block_m."""
    px = 32 * block_m
    if regime == "direct":
        bw = min(g.W_out, px)
        bh = max(1, min(g.H_out, px // bw))
        return bh, bw
    cands = []
    if g.W_out <= px:
        cands.append(g.W_out)
    c = 1
    while 32 * c < g.W_out and c <= block_m:
        cands.append(32 * c)
        c += 1
    if not cands:
        cands.append(min(g.W_out, 32))
    best = None
    for bw in cands:
        bh = max(1, min(g.H_out, px // bw))
        rows, cols = _cache_extent(g, bh, bw)
        npx = bh * bw
        key = (rows * cols / npx, -npx)
        if best is None or key < best[0]:
            best = (key, bh, bw)
    return best[1], best[2]


def _l1_total(g, regime, bh, bw, block_n, block_k, has_bias, t_act, t_w, t_p, t_out):
    """The l1_ledger.md closed-form per-core footprint."""
    taps, chunk = _k_split(g, block_k)
    bk = taps * chunk
    bm = _cdiv(bh * bw, 32)
    rows, cols = _cache_extent(g, bh, bw)
    slot = g.tap_stride * g.e_act
    total = 0
    if regime == "window":
        total += WINDOW_CACHE_DEPTH * rows * cols * slot
    total += slot + has_bias * chunk * t_act  # fill constants
    total += (IM2COL_ROWS_DEPTH + 1) * bm * bk * t_act
    total += WEIGHT_DEPTH * bk * block_n * t_w
    total += bm * block_n * t_p
    total += OUTPUT_ROWS_DEPTH * block_n * t_out
    return total


def _solve(g, regime, num_cores, budget, has_bias, tiles):
    """Steps 1-2 (+3) of op_design.md §Extent selection. Returns a Plan or None."""
    t_act, t_w, t_p, t_out = tiles
    m_tiles_total = g.N * _cdiv(g.H_out * g.W_out, 32)
    if m_tiles_total * g.num_bands < num_cores:  # R10 occupancy n-split
        n_split = _cdiv(num_cores, m_tiles_total * g.num_bands)
        block_n = max(1, _cdiv(g.N_band_tiles, n_split))
    else:
        block_n = g.N_band_tiles
    num_n_blocks = _cdiv(g.N_band_tiles, block_n)
    block_m = max(1, _cdiv(m_tiles_total * g.num_bands * num_n_blocks, num_cores))
    block_k = g.K_band_tiles
    k_floor = min(g.K_band_tiles, 4)

    def fits(bm, bn, bk):
        bh, bw = _spatial_shape(g, regime, bm)
        return _l1_total(g, regime, bh, bw, bn, bk, has_bias, t_act, t_w, t_p, t_out) <= budget

    while not fits(block_m, block_n, block_k):
        if block_k > k_floor:
            block_k = max(k_floor, block_k // 2)
        elif block_n > 1:
            block_n = max(1, block_n // 2)
        elif block_m > 1:
            block_m -= 1
        else:
            return None
    bh, bw = _spatial_shape(g, regime, block_m)
    taps, chunk = _k_split(g, block_k)
    rows, cols = _cache_extent(g, bh, bw)
    return Plan(
        regime=regime,
        block_h_out=bh,
        block_w_out=bw,
        block_m_tiles=_cdiv(bh * bw, 32),
        block_n_tiles=block_n,
        k_block_taps=taps,
        k_block_chunk_tiles=chunk,
        block_k_tiles=taps * chunk,
        cache_rows=rows,
        cache_cols=cols,
        l1_bytes=_l1_total(g, regime, bh, bw, block_n, block_k, has_bias, t_act, t_w, t_p, t_out),
    )


def select_plan(g, num_cores, budget, has_bias, tiles):
    """Regime-selection function (op_design.md §Regimes) + extent solve."""
    overlap = (g.kH - 1) * g.d_h >= g.s_h or (g.kW - 1) * g.d_w >= g.s_w
    forced = os.environ.get(FORCE_REGIME_ENV, "").strip().lower()
    if overlap and forced != "direct":
        t_act, t_w, t_p, t_out = tiles
        min_bw = min(g.W_out, 32)
        min_fp = _l1_total(g, "window", 1, min_bw, 1, min(g.K_band_tiles, 4), has_bias, t_act, t_w, t_p, t_out)
        if min_fp <= budget:
            plan = _solve(g, "window", num_cores, budget, has_bias, tiles)
            if plan is not None:
                return plan
    plan = _solve(g, "direct", num_cores, budget, has_bias, tiles)
    if plan is None:
        raise RuntimeError("conv2d_nhwc: no block extents fit the L1 budget")
    return plan


def _subblock(block_m, block_n, fp32_dest):
    """Host port of the matmul subblock rule: largest h*w <= DEST limit, h | block_m, w | block_n."""
    limit = 4 if fp32_dest else 8
    best = (1, 1)
    for h in range(1, limit + 1):
        for w in range(1, limit + 1):
            if h * w > limit or block_m % h or block_n % w:
                continue
            if (h * w, w) > (best[0] * best[1], best[1]):
                best = (h, w)
    return best


def _partials_dtype(fp32_dest):
    return ttnn.float32 if fp32_dest else ttnn.bfloat16


def create_program_descriptor(g, input_tensor, weight_tensor, bias_tensor, output_tensor, compute_cfg):
    device = input_tensor.device()
    has_bias = 1 if bias_tensor is not None else 0
    fp32_dest = bool(compute_cfg.fp32_dest_acc_en)
    act_dtype, w_dtype, out_dtype = input_tensor.dtype, weight_tensor.dtype, output_tensor.dtype
    p_dtype = _partials_dtype(fp32_dest)
    t_act, t_w, t_p, t_out = (ttnn.tile_size(d) for d in (act_dtype, w_dtype, p_dtype, out_dtype))
    e_out = output_tensor.element_size()

    grid = device.compute_with_storage_grid_size()
    num_cores_avail = grid.x * grid.y
    budget = int(ttnn.get_max_worker_l1_unreserved_size() * L1_BUDGET_FRACTION)
    plan = select_plan(g, num_cores_avail, budget, has_bias, (t_act, t_w, t_p, t_out))

    # --- derived (§Extent selection step 4) ---------------------------------
    num_h_blks = _cdiv(g.H_out, plan.block_h_out)
    num_w_blks = _cdiv(g.W_out, plan.block_w_out)
    num_m_blocks = g.N * num_h_blks * num_w_blks
    num_n_blocks = _cdiv(g.N_band_tiles, plan.block_n_tiles)
    num_units = num_m_blocks * g.num_bands * num_n_blocks
    num_tap_groups = _cdiv(g.num_taps, plan.k_block_taps)
    chunks_per_tap = _cdiv(g.tap_tiles, plan.k_block_chunk_tiles)
    num_k_blocks = num_tap_groups * chunks_per_tap + has_bias
    sb_h, sb_w = _subblock(plan.block_m_tiles, plan.block_n_tiles, fp32_dest)

    (_, all_cores, core_group_1, core_group_2, units_g1, units_g2) = ttnn.split_work_to_cores(
        grid, num_units, row_wise=True
    )
    assignment = []
    start = 0
    for group, per_core in ((core_group_1, units_g1), (core_group_2, units_g2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core, start, per_core))
            start += per_core
    assert start == num_units

    # --- CBs ------------------------------------------------------------------
    slot_bytes = g.tap_stride * g.e_act
    bm, bn, bk = plan.block_m_tiles, plan.block_n_tiles, plan.block_k_tiles
    chunk = plan.k_block_chunk_tiles

    def cb(index, dtype, page_size, num_pages):
        return ttnn.CBDescriptor(
            total_size=page_size * num_pages,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
        )

    fill_bytes = slot_bytes + has_bias * chunk * t_act
    cbs = [
        cb(CB_FILL_CONSTANTS, act_dtype, fill_bytes, 1),
        cb(CB_IM2COL_ROWS, act_dtype, t_act, IM2COL_ROWS_DEPTH * bm * bk),
        cb(CB_IM2COL_TILES, act_dtype, t_act, bm * bk),
        cb(CB_WEIGHT_TILES, w_dtype, t_w, WEIGHT_DEPTH * bk * bn),
        cb(CB_MATMUL_PARTIALS, p_dtype, t_p, bm * bn),
        cb(CB_OUTPUT_ROWS, out_dtype, t_out, OUTPUT_ROWS_DEPTH * bn),
    ]
    if plan.regime == "window":
        cbs.insert(
            0, cb(CB_WINDOW_CACHE, act_dtype, slot_bytes, WINDOW_CACHE_DEPTH * plan.cache_rows * plan.cache_cols)
        )

    # --- shared named CT args (single source of truth for every knob) --------
    common = dict(
        cb_window_cache=CB_WINDOW_CACHE,
        cb_fill_constants=CB_FILL_CONSTANTS,
        cb_im2col_rows=CB_IM2COL_ROWS,
        cb_im2col_tiles=CB_IM2COL_TILES,
        cb_weight_tiles=CB_WEIGHT_TILES,
        cb_matmul_partials=CB_MATMUL_PARTIALS,
        cb_output_rows=CB_OUTPUT_ROWS,
        im2col_rows_depth=IM2COL_ROWS_DEPTH,
        is_window=1 if plan.regime == "window" else 0,
        img_n=g.N,
        img_h=g.H,
        img_w=g.W,
        out_h=g.H_out,
        out_w=g.W_out,
        k_h=g.kH,
        k_w=g.kW,
        s_h=g.s_h,
        s_w=g.s_w,
        pad_t=g.pt,
        pad_l=g.pl,
        d_h=g.d_h,
        d_w=g.d_w,
        c_in=g.C_in,
        c_out=g.C_out,
        band_cin=g.band_cin,
        band_cout=g.band_cout,
        e_act=g.e_act,
        e_out=e_out,
        gather_align=g.gather_align,
        tap_stride=g.tap_stride,
        tap_tiles=g.tap_tiles,
        num_taps=g.num_taps,
        block_h_out=plan.block_h_out,
        block_w_out=plan.block_w_out,
        block_m_tiles=bm,
        block_n_tiles=bn,
        block_k_tiles=bk,
        k_block_taps=plan.k_block_taps,
        k_block_chunk_tiles=chunk,
        num_h_blks=num_h_blks,
        num_w_blks=num_w_blks,
        num_bands=g.num_bands,
        num_n_blocks=num_n_blocks,
        num_tap_groups=num_tap_groups,
        chunks_per_tap=chunks_per_tap,
        num_k_blocks=num_k_blocks,
        has_bias=has_bias,
        cache_rows=plan.cache_rows,
        cache_cols=plan.cache_cols,
        k_band_tiles=g.K_band_tiles,
        n_band_tiles=g.N_band_tiles,
        act_tile_bytes=t_act,
        w_tile_bytes=t_w,
        out_tile_bytes=t_out,
        out_subblock_h=sb_h,
        out_subblock_w=sb_w,
    )
    named = list(common.items())

    reader_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct += ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()
    reader_ct += (
        ttnn.TensorAccessorArgs(bias_tensor).get_compile_time_args()
        if bias_tensor is not None
        else ttnn.TensorAccessorArgs().get_compile_time_args()
    )
    writer_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    in_addr = input_tensor.buffer_address()
    w_addr = weight_tensor.buffer_address()
    b_addr = bias_tensor.buffer_address() if bias_tensor is not None else 0
    out_addr = output_tensor.buffer_address()
    for core, first, count in assignment:
        reader_rt[core.x][core.y] = [in_addr, w_addr, b_addr, first, count]
        writer_rt[core.x][core.y] = [out_addr, first, count]
        compute_rt[core.x][core.y] = [count]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = compute_cfg.math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest
    cfg.math_approx_mode = bool(compute_cfg.math_approx_mode)
    if hasattr(compute_cfg, "dst_full_sync_en"):
        cfg.dst_full_sync_en = bool(compute_cfg.dst_full_sync_en)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        named_compile_time_args=named,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        named_compile_time_args=named,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[],
        named_compile_time_args=named,
        runtime_args=compute_rt,
        config=cfg,
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
