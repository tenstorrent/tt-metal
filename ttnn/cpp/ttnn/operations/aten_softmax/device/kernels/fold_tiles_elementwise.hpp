// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// fold_tiles_elementwise<MAX | SUM> — the elementwise tile fold the helper library does not provide
// (op_design.md → API Mapping, "Helpers considered and rejected"): N tiles fold into ONE DEST accumulator tile on the
// SFPU at float32, lane by lane (no reduction inside a tile). Callers finalize within the tile once per tile row with
// the reduce helper when they need a row statistic.
//
// Raw-LLK justification (the kernel_lib alternatives and why they cannot express this block):
//  - compute_kernel_lib::reduce's SFPU path always runs the within-tile finalize per call
//    (reduce_helpers_compute.inl, REDUCE_ROW: sfpu_reduce after every row) and its Accumulate reload copies back the
//    col-0-MASKED packed result, so a chunked MAX would fold the pack mask's zero columns into an all-negative row's
//    max; ReduceWithinTile::Skip exists only for AccumulateViaAdd + SUM, whose FPU add_tiles truncates float32 to tf32.
//  - eltwise_chain keeps DEST across tiles only for BinaryFpu DestAccumulation (FPU, tf32 again); SFPU chain elements
//    run one DEST window per lane group, so an SFPU accumulator cannot persist across a chunk.
// So this op owns its DEST window, copy / SFPU inits and format reconfigs; it mirrors the reduce helper's SFPU fold
// body (copy_tile into a work slot + binary_max_tile / add_binary_tile into the accumulator).
//
// Contract of the primitive (fold_tiles_elementwise): call inside an acquired DEST window, after
// load_tiles_from<cb_in>() pointed the unpacker at cb_in, with tiles first, first + stride, ..., first + (n-1)*stride
// of cb_in waited for by the caller. acc = op(acc, pre(tile_t)) for each t; with `seed` the first (pre-applied) tile
// initializes acc instead. stride 1 folds a contiguous run (a streamed tile row's chunk); stride `extent` folds one
// line of a row-major [element][line] block (dim_kind outer / second_last: the reader lays a block out in DRAM page
// order, the lines contiguous).

#pragma once

#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/shifted_exp_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/row_scope_sfpu.hpp"

namespace aten_softmax {

enum class FoldOp { Max, Sum };

// IEEE-754 float32 bit patterns (clamp_tile takes raw float bits).
constexpr uint32_t NEG_FLT_MAX_BITS = 0xFF7FFFFFu;  // -FLT_MAX
constexpr uint32_t FLT_MAX_BITS = 0x7F7FFFFFu;      //  FLT_MAX

struct NoPreOp {
    static constexpr bool active = false;
    ALWI void operator()(uint32_t) const {}
};

// Point the unpacker (SrcA format + A2D copy MOP) at cb. Unconditional: the previous block operation may have left
// the unpacker on any CB, and the reconfig is a handful of register writes per chunk.
template <uint32_t cb>
ALWI void load_tiles_from() {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

template <FoldOp op>
ALWI void fold_op_init() {
    if constexpr (op == FoldOp::Max) {
        binary_max_tile_init();
    } else {
        add_binary_tile_init();
    }
}

// H < 32 (Perf 1): row-scoped to rows 0..H-1 (row_scope_sfpu.hpp; H = 32 the stock call).
template <FoldOp op, uint32_t H = 32>
ALWI void fold_op_tile(uint32_t acc, uint32_t work) {
    if constexpr (op == FoldOp::Max) {
        row_scope::binary_max_tile<H>(acc, work, acc);
    } else {
        row_scope::add_binary_tile<H>(acc, work, acc);
    }
}

template <FoldOp op, uint32_t cb_in, typename PreOp = NoPreOp, uint32_t H = 32>
ALWI void fold_tiles_elementwise(
    uint32_t first, uint32_t n, uint32_t acc, uint32_t work, bool seed, PreOp pre = PreOp{}, uint32_t stride = 1) {
    // Without a pre-op the fold op's SFPU config survives across tiles (copy_tile only drives unpack + A2D datacopy),
    // so it is initialized once; a pre-op reprograms the SFPU every tile, so the fold op re-inits after it.
    if constexpr (!PreOp::active) {
        fold_op_init<op>();
    }
    for (uint32_t i = 0; i < n; ++i) {
        const bool seeding = seed && i == 0;
        const uint32_t dst = seeding ? acc : work;
        copy_tile(cb_in, first + i * stride, dst);
        pre(dst);
        if (!seeding) {
            if constexpr (PreOp::active) {
                fold_op_init<op>();
            }
            fold_op_tile<op, H>(acc, work);
        }
    }
}

// exp(x - L) of the fold's work / seed slot, L held in DEST slot `lane_max` (the online sum's per-tile transform):
// the op's fused float32 shifted exp (shifted_exp_sfpu.hpp), on compile-time DEST slots.
template <uint32_t lane_max, uint32_t work, uint32_t seed, uint32_t H = 32>
struct ShiftedExp {
    static constexpr bool active = true;
    ALWI void operator()(uint32_t dst) const {
        aten_softmax_shifted_exp_tile_init();
        if (dst == work) {
            aten_softmax_shifted_exp_tile<work, lane_max, work, H>();
        } else {
            aten_softmax_shifted_exp_tile<seed, lane_max, seed, H>();
        }
    }
};

// One chunk of a streamed segment's online statistics, lane-wise over the 32x32 tile, in ONE DEST window:
//   L_new = clamp(max(L_old, x_0, ..., x_{n-1}), -FLT_MAX)          (elementwise; L_old absent on the first chunk)
//   S_new = S_old * exp(L_old - L_new) + sum_t exp(x_t - L_new)     (elementwise)
// The -FLT_MAX clamp keeps an all -inf lane finite, so x - L is never -inf - (-inf). cb_x: n valid tiles of a chunk
// (tiles first, first + stride, ...) already waited for (the caller owns its wait / pop); cb_lane_max / cb_lane_sum:
// the running state, one tile each at the front, popped (when present) and re-pushed here (several lines rotate their
// states through the same CBs in line order). The row statistics come later from one within-tile finalize (last,
// second_last) or are the state itself (outer).
// H < 32 (Perf 1): every SFPU pass row-scoped to rows 0..H-1 (row_scope_sfpu.hpp; the caller selects per row).
template <uint32_t cb_x, uint32_t cb_lane_max, uint32_t cb_lane_sum, uint32_t H = 32, class DataflowBufferT>
ALWI void online_stats_chunk(
    uint32_t n,
    bool first_chunk,
    DataflowBufferT& dfb_lane_max,
    DataflowBufferT& dfb_lane_sum,
    uint32_t first = 0,
    uint32_t stride = 1) {
    constexpr uint32_t L = 0, WORK = 1, S = 2, RESCALE = 3;  // fp32 half-sync DEST holds 4 tiles

    tile_regs_acquire();
    // 1. Lane max.
    if (first_chunk) {
        load_tiles_from<cb_x>();
        fold_tiles_elementwise<FoldOp::Max, cb_x, NoPreOp, H>(first, n, L, WORK, /*seed=*/true, NoPreOp{}, stride);
    } else {
        dfb_lane_max.wait_front(1);
        dfb_lane_sum.wait_front(1);
        load_tiles_from<cb_lane_max>();
        copy_tile(cb_lane_max, 0, L);
        load_tiles_from<cb_x>();
        fold_tiles_elementwise<FoldOp::Max, cb_x, NoPreOp, H>(first, n, L, WORK, /*seed=*/false, NoPreOp{}, stride);
    }
    clamp_tile_init();
    row_scope::clamp_tile<H>(L, NEG_FLT_MAX_BITS, FLT_MAX_BITS);

    // 2. Rescale the running sum to the new lane max.
    if (!first_chunk) {
        load_tiles_from<cb_lane_max>();
        copy_tile(cb_lane_max, 0, RESCALE);
        load_tiles_from<cb_lane_sum>();
        copy_tile(cb_lane_sum, 0, S);
        aten_softmax_shifted_exp_tile_init();
        aten_softmax_shifted_exp_tile<RESCALE, L, RESCALE, H>();
        mul_binary_tile_init();
        row_scope::mul_binary_tile<H>(S, RESCALE, S);
        load_tiles_from<cb_x>();
        dfb_lane_max.pop_front(1);
        dfb_lane_sum.pop_front(1);
    }

    // 3. Fold exp(x - L_new) into the running sum.
    fold_tiles_elementwise<FoldOp::Sum, cb_x, ShiftedExp<L, WORK, S, H>, H>(
        first, n, S, WORK, /*seed=*/first_chunk, ShiftedExp<L, WORK, S, H>{}, stride);
    tile_regs_commit();

    dfb_lane_max.reserve_back(1);
    dfb_lane_sum.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_lane_max);
    pack_tile(L, cb_lane_max);
    pack_tile(S, cb_lane_sum);
    tile_regs_release();
    dfb_lane_max.push_back(1);
    dfb_lane_sum.push_back(1);
}

// fold_rows_max_as_landed — the lane-wise half of a last-dim row max, folded AS x LANDS (R7): the reader pushes each
// tile row of a resident block in batches of `batch` tiles (its transaction-id-scoped read batches), so for each of
// `extent` tile rows (row r at r * tiles of cb_x) this waits for each batch cumulatively (wait_front: the block stays
// resident for the exp pass) and folds it elementwise into the row's ONE DEST accumulator — the fold of batch k runs
// while batch k + 1 is still on the NoC. Each row's lane max (a full 32x32 tile) is packed to cb_lane_max (reserved for
// `extent` tiles, pushed once); the caller finalizes within the tile (reduce<MAX, REDUCE_ROW> of the lane-max tiles,
// with its post-op). max is exact, so the result equals a whole-block fold.
// Row scope (Perf 1, row_scope_sfpu.hpp): row r with rows_padded(r) folds rows 0..H-1 only.
template <
    uint32_t cb_x,
    uint32_t cb_lane_max,
    uint32_t H = 32,
    class DataflowBufferT,
    class RowsPadded = row_scope::NoPaddedRows>
ALWI void fold_rows_max_as_landed(
    uint32_t extent,
    uint32_t tiles,
    uint32_t batch,
    DataflowBufferT& dfb_x,
    DataflowBufferT& dfb_lane_max,
    RowsPadded rows_padded = {}) {
    constexpr uint32_t ACC = 0, WORK = 1;
    dfb_lane_max.reserve_back(extent);
    pack_reconfig_data_format(cb_lane_max);
    for (uint32_t r = 0; r < extent; ++r) {
        tile_regs_acquire();
        load_tiles_from<cb_x>();
        const bool padded = rows_padded(r);
        for (uint32_t t0 = 0; t0 < tiles; t0 += batch) {
            const uint32_t n = (tiles - t0) < batch ? (tiles - t0) : batch;
            dfb_x.wait_front(r * tiles + t0 + n);
            row_scope::dispatch<H>(padded, [&]<uint32_t HH>() {
                fold_tiles_elementwise<FoldOp::Max, cb_x, NoPreOp, HH>(r * tiles + t0, n, ACC, WORK, /*seed=*/t0 == 0);
            });
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(ACC, cb_lane_max);
        tile_regs_release();
    }
    dfb_lane_max.push_back(extent);
}

// fold_lines_max — line_max_block of dim_kind outer as ONE block operation: for each of `extent` lines (tile t of line
// r at r * line_stride + t * elem_stride of cb_x), the elementwise max over the line's `tiles` tiles in one DEST
// window (no reduction inside a tile: an outer row takes one element from each tile), then `post_op` on it in DEST
// (safe_softmax: clamp to the finite range), packed to tile r of cb_out. The caller has waited for cb_x (and pops it
// later); cb_out is reserved for `extent` tiles and pushed once.
template <uint32_t cb_x, uint32_t cb_out, class PostOp, class DataflowBufferT>
ALWI void fold_lines_max(
    uint32_t extent,
    uint32_t tiles,
    uint32_t line_stride,
    uint32_t elem_stride,
    PostOp post_op,
    DataflowBufferT& dfb_out) {
    constexpr uint32_t ACC = 0, WORK = 1;
    dfb_out.reserve_back(extent);
    pack_reconfig_data_format(cb_out);
    for (uint32_t r = 0; r < extent; ++r) {
        tile_regs_acquire();
        load_tiles_from<cb_x>();
        fold_tiles_elementwise<FoldOp::Max, cb_x>(
            r * line_stride, tiles, ACC, WORK, /*seed=*/true, NoPreOp{}, elem_stride);
        post_op(ACC);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(ACC, cb_out);
        tile_regs_release();
    }
    dfb_out.push_back(extent);
}

}  // namespace aten_softmax
