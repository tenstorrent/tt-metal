// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_softmax compute. The regime is compile-time (regime_id against the host's REGIME_ID table); everything from
// x - max on is float32 in DEST on the vector unit (fp32_dest_acc_en, every float32 CB tagged UnpackToDestFp32 on the
// host, so no float32 operand crosses the 19-bit SrcA/SrcB registers; a bfloat16 x is lossless in SrcA, so its CB
// keeps the Default unpack).
//
// ---- last_resident (one block = block_extent whole tile rows, resident in L1) ----
// Per block, four block operations, each ONE helper call over the whole block (op_design.md → Block Operation
// Realization):
//   row_max_block          R7: a row of >= 2 read batches folds AS x LANDS — fold_rows_max_as_landed (lane-wise
//                          SFPU max per reader batch, cumulative wait) -> cb_lane_max, then reduce<MAX, REDUCE_ROW>
//                          of the one lane-max tile per row; a one-batch row: reduce<MAX, REDUCE_ROW, Accurate> over
//                          the resident row (float32 x: SFPU fold; bfloat16 x: FPU max against the 1.0 scaler)
//                                                               cb_input_tiles (kept)       -> cb_row_max
//                          safe_softmax post-op: clamp the max to [-FLT_MAX, FLT_MAX]
//   shifted_exp_block      aten_softmax::exp_lane_sum_rows (shifted_exp_sfpu.hpp): per DEST window up to
//                          exp_block_lanes x tiles + one col-bcast max, ONE SFPU pass exp(x - max) (the op's own
//                          float32 exp for arguments <= 0) that also folds the window's lane-wise sum, which the
//                          packer L1-accumulates into the row's cb_lane_sum tile
//                                                               cb_input_tiles, cb_row_max  -> cb_exp_tiles
//                                                                                             (not log_softmax),
//                                                                                             cb_lane_sum
//   row_denominator_block  reduce<SUM, REDUCE_ROW, Accurate>    cb_lane_sum (1 tile per row) -> cb_row_norm
//                          post-op: softmax 1/sum; safe_softmax clamp the sum to [1, FLT_MAX], then 1/sum;
//                          log_softmax log(sum)
//   emit_block             aten_softmax::emit_rows (emit_rows_sfpu.hpp), per DEST window up to emit_lanes tiles
//                          + the row's col-bcast stats, one SFPU pass:
//                          softmax / safe_softmax: exp * bcast(1/sum)                cb_exp_tiles, cb_row_norm
//                          log_softmax: (x - bcast(max)) - bcast(log sum)            cb_input_tiles, cb_row_max,
//                                                                                     cb_row_norm
//                          -> cb_output_tiles (x dtype; a bfloat16 output is rounded once, at pack)
// Mode-dependent CB lifetimes: softmax / safe_softmax pop cb_input_tiles and cb_row_max at the end of
// shifted_exp_block (x is dead after the exp pass), so the reader loads block b+1 while this core runs
// row_denominator_block + emit_block of block b; cb_exp_tiles stays for the emit. log_softmax holds
// cb_input_tiles and cb_row_max through emit_block (the emit re-reads x and the max) and never packs exp tiles: its
// exp pass only produces the lane sums.
// An all -inf row under safe_softmax: max clamps to -FLT_MAX, so x - max = -inf and exp = 0 (never -inf - -inf); the
// sum 0 clamps to 1, so the row comes out exactly 0. On every other row both clamps are identities.
//
// ---- last_split_row (G > 1 cores per tile row, this core's segment resident) ----
//   segment_stats  m_j = clamp(max seg x) (row_max_block, clamped in every mode: a segment can be all -inf);
//                  exp(x - m_j) -> cb_exp_tiles and its lane sums (shifted_exp_block, cb_row_max held); m_j and
//                  s_j = sum exp(x - m_j) -> cb_stats_local (writer -> the group root's gather rows).
//   combine (root) M = max_j m_j (reduce<MAX, REDUCE_COL> over the gather rows), S = sum_j s_j exp(m_j - M)
//                  (chain + reduce<SUM, REDUCE_COL>, post-op 1/S or log S) -> cb_stats_global_out (reader -> mcast).
//   emit           softmax / safe: factor f_j = exp(m_j - M) * (1/S) (one-tile chain) -> cb_row_norm, then the
//                  resident emit exp(x - m_j) * bcast(f_j) (identity exp(x - M) = exp(x - m_j) exp(m_j - M)).
//                  log: the resident log emit (x - bcast(M)) - bcast(log S) from cb_global_max / cb_global_norm.
// ---- R6: last_split_row on short rows — the one-row split as above, or the ragged split (split_rows_per_group > 1:
//   a core holds 1-2 pieces, the second in cb_input_tail / cb_row_max_tail). Every piece's segment_stats run first
//   (no exchange wait between pieces), then the root's combine — one-row: REDUCE_COL over the gather rows as above;
//   ragged: split_combine::combine_piece_stats_scoped, elementwise across the gather tiles (piece position p = tile p,
//   the piece's row in its group = tile row k) in one DEST window — then each piece's emit.
// ---- last_streaming (G >= 1; the segment streamed in chunks of block_row_tiles) ----
//   online stats   per chunk: aten_softmax::online_stats_chunk (fold_tiles_elementwise.hpp): lane-wise running max L
//                  and sum S of exp(x - L), in one DEST window; per tile row one finalize: m = reduce<MAX, ROW>(L),
//                  s = reduce<SUM, ROW>(S * exp(L - bcast(m))). G > 1: (m, s) -> exchange as above; G == 1: the
//                  local normalizer (row_denominator_block's post-op) instead.
//   emit           per chunk of the second read: exp(x - bcast M) * bcast(1/S), or (x - bcast M) - bcast(log S).
// A streamed chunk is pushed / popped at its nominal size block_row_tiles; only its valid tiles are read.
//
// ---- column family (R4): second_last_* / outer_* (lines of row_tiles tiles; a block = block_tile_rows lines) ----
// A line is a tile column (second_last: each tile reduced down its rows, REDUCE_COL, stats row-0 valid and broadcast
// down columns) or one tile position across n whole tiles (outer: no reduction inside a tile, stats whole tiles). The
// reader lays a block out row-major [element][line] (tile t of line j at t * extent + j).
//   resident  line_max_block   second_last: reduce<MAX, REDUCE_COL, Accurate> over the block (float32 SFPU fold +
//                              within-tile finalize; bfloat16 FPU max against the 1.0 REDUCE_COL scaler);
//                              outer: fold_lines_max (elementwise SFPU max over the line's tiles)
//                              safe_softmax post-op: clamp to the finite range (whole tile)  -> cb_row_max
//             shifted_exp_block  exp_lane_sum_lines (the last-dim exp pass, ROW broadcast / whole-tile max)
//                                                              -> cb_exp_tiles (not log), cb_lane_sum
//             row_denominator_block  second_last: reduce<SUM, REDUCE_COL> of the lane-sum tile + the normalizer
//                              post-op; outer: the lane sum IS the sum, the normalizer elementwise (eltwise_chain)
//                                                              -> cb_row_norm
//             emit_block       emit_lines (ROW broadcast / whole-tile stats), line by line  -> cb_output_tiles
//   streamed  per chunk of block_row_tiles elements: online_stats_chunk per line (R2's lane-wise running max L and
//             sum S, the lines' states rotating through cb_lane_max / cb_lane_sum); then second_last: m =
//             reduce<MAX, REDUCE_COL>(L), s = reduce<SUM, REDUCE_COL>(S * exp(L - bcast_row m)) + post-op; outer:
//             M = L, normalizer = post-op(S) elementwise. Second read: per chunk, per line, exp(x - M) * norm or
//             (x - M) - log S (eltwise_chain, strided over the row-major chunk).
//
// CT args: cb ids (input, scaler, row_max, exp, row_norm, output), exp_block_lanes, emit_lanes,
//          row_tiles, block_row_tiles, block_tile_rows, group_size, gather_tiles, sem_gather,
//          regime_id + the REGIME_ID table (3), the exchange CB ids (12), mode_id + the MODE_ID table (3).
// RT args: core_tile_rows, seg_tiles, is_root, tail_tiles (R6 ragged: the second piece; 0: none). (Column family:
//          core_lines.)
// Named CT args: the column family's REGIME_ID entries (regime_<name>); R7's read_batch_tiles (the reader's push
// quantum within a resident row) and max_on_arrival (row_max_block folds the row as it lands).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/fold_tiles_elementwise.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/shifted_exp_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/emit_rows_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/col0_post_ops_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/streamed_block_ops.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/split_combine_sfpu.hpp"

namespace ckl = compute_kernel_lib;

namespace {
constexpr uint32_t ONE_BITS = 0x3F800000u;  //  1.0f
using aten_softmax::FLT_MAX_BITS;
using aten_softmax::NEG_FLT_MAX_BITS;
}  // namespace

void kernel_main() {
    namespace ct = aten_softmax::compute_ct;
    // The exchange CB ids follow ct::EXCHANGE_CBS in aten_softmax::EXCHANGE_CB_IDS order.
    constexpr uint32_t xcb = ct::EXCHANGE_CBS;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(ct::CB_INPUT_TILES);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(ct::CB_REDUCE_SCALER);
    constexpr uint32_t cb_row_max = get_compile_time_arg_val(ct::CB_ROW_MAX);
    constexpr uint32_t cb_exp_tiles = get_compile_time_arg_val(ct::CB_EXP_TILES);
    constexpr uint32_t cb_row_norm = get_compile_time_arg_val(ct::CB_ROW_NORM);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(ct::CB_OUTPUT_TILES);
    constexpr uint32_t exp_block_lanes = get_compile_time_arg_val(ct::EXP_BLOCK_LANES);  // x tiles per exp window
    // Emit lanes: last_resident / last_split_row, input tiles per emit_rows DEST window; last_streaming, the emit
    // chain's DEST lanes.
    constexpr uint32_t emit_lanes = get_compile_time_arg_val(ct::EMIT_LANES);
    constexpr uint32_t row_tiles = get_compile_time_arg_val(ct::ROW_TILES);
    constexpr uint32_t block_row_tiles = get_compile_time_arg_val(ct::BLOCK_ROW_TILES);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(ct::BLOCK_TILE_ROWS);
    constexpr uint32_t group_size = get_compile_time_arg_val(ct::GROUP_SIZE);
    constexpr uint32_t gather_tiles = get_compile_time_arg_val(ct::GATHER_TILES);
    constexpr uint32_t regime_id = get_compile_time_arg_val(ct::REGIME_ID);
    constexpr uint32_t regime_resident = get_compile_time_arg_val(ct::REGIME_RESIDENT);
    constexpr uint32_t regime_split_row = get_compile_time_arg_val(ct::REGIME_SPLIT_ROW);
    constexpr uint32_t regime_streaming = get_compile_time_arg_val(ct::REGIME_STREAMING);
    namespace xs = aten_softmax::exchange_cb;
    constexpr uint32_t cb_lane_max = get_compile_time_arg_val(xcb + xs::LANE_MAX);
    constexpr uint32_t cb_lane_sum = get_compile_time_arg_val(xcb + xs::LANE_SUM);
    constexpr uint32_t cb_stats_local = get_compile_time_arg_val(xcb + xs::STATS_LOCAL);
    constexpr uint32_t cb_gather_max = get_compile_time_arg_val(xcb + xs::GATHER_MAX);
    constexpr uint32_t cb_gather_sum = get_compile_time_arg_val(xcb + xs::GATHER_SUM);
    // COMBINE_MAX / COMBINE_TERMS: unallocated since Perf 2 (the combine is one DEST window).
    constexpr uint32_t cb_stats_global_out = get_compile_time_arg_val(xcb + xs::STATS_GLOBAL_OUT);
    constexpr uint32_t cb_global_max = get_compile_time_arg_val(xcb + xs::GLOBAL_MAX);
    constexpr uint32_t cb_global_norm = get_compile_time_arg_val(xcb + xs::GLOBAL_NORM);
    constexpr uint32_t cb_stats_landing = get_compile_time_arg_val(xcb + xs::STATS_LANDING);  // root: arrival order
    constexpr uint32_t mode_id = get_compile_time_arg_val(ct::MODE_ID);
    constexpr uint32_t mode_softmax = get_compile_time_arg_val(ct::MODE_SOFTMAX);
    constexpr uint32_t mode_safe_softmax = get_compile_time_arg_val(ct::MODE_SAFE_SOFTMAX);
    constexpr uint32_t mode_log_softmax = get_compile_time_arg_val(ct::MODE_LOG_SOFTMAX);
    static_assert(
        mode_id == mode_softmax || mode_id == mode_safe_softmax || mode_id == mode_log_softmax,
        "aten_softmax compute: mode_id is not in the host's MODE_ID table");
    constexpr uint32_t regime_sl_resident = get_named_compile_time_arg_val("regime_second_last_resident");
    constexpr uint32_t regime_sl_streaming = get_named_compile_time_arg_val("regime_second_last_streaming");
    constexpr uint32_t regime_outer_resident = get_named_compile_time_arg_val("regime_outer_resident");
    constexpr uint32_t regime_outer_streaming = get_named_compile_time_arg_val("regime_outer_streaming");
    constexpr bool columns = regime_id == regime_sl_resident || regime_id == regime_sl_streaming ||
                             regime_id == regime_outer_resident || regime_id == regime_outer_streaming;
    static_assert(
        regime_id == regime_resident || regime_id == regime_split_row || regime_id == regime_streaming || columns,
        "aten_softmax compute: regime_id is not in the host's REGIME_ID table");
    constexpr bool is_safe = mode_id == mode_safe_softmax;
    constexpr bool is_log = mode_id == mode_log_softmax;
    constexpr bool long_rows = !columns && regime_id != regime_resident;
    constexpr bool streamed = regime_id == regime_streaming;
    constexpr bool exchange = long_rows && group_size > 1;

    // Mode-dependent lifetimes (see the file header): softmax / safe_softmax pop x after the exp pass (and, in
    // last_resident, the max: the split keeps it for the exchange); log_softmax holds both for its emit and packs no
    // exp tiles (only the lane sums).
    constexpr bool pop_x_after_exp = !is_log;
    constexpr bool pop_max_after_exp = !is_log && !long_rows;
    constexpr bool keep_exp = !is_log;

    // row_max_block post-op: clamp the max into the finite range — safe_softmax (an all -inf row), and every mode of
    // a long row (a segment or lane can be all -inf while its row is not). Otherwise the raw max. Column 0 only
    // (col0_post_ops_sfpu.hpp): a REDUCE_ROW statistic.
    auto row_max_post_op = []() {
        if constexpr (is_safe || long_rows) {
            return [](uint32_t dst_idx) {
                aten_softmax_col0_clamp_tile_init();
                aten_softmax_col0_clamp_tile<NEG_FLT_MAX_BITS, FLT_MAX_BITS>(dst_idx);
            };
        } else {
            return ckl::NoOp{};
        }
    }();
    // row_denominator_block post-op: the per-row normalizer the emit broadcasts (a REDUCE_ROW statistic: column 0).
    auto row_norm_post_op = [](uint32_t dst_idx) {
        if constexpr (is_log) {
            aten_softmax_col0_log_tile_init();
            aten_softmax_col0_log_tile(dst_idx);
        } else {
            if constexpr (is_safe) {
                aten_softmax_col0_clamp_tile_init();
                aten_softmax_col0_clamp_tile<ONE_BITS, FLT_MAX_BITS>(dst_idx);
            }
            aten_softmax_col0_recip_tile_init();
            aten_softmax_col0_recip_tile(dst_idx);
        }
    };
    // The same normalizer over a whole tile: the root's combine is a REDUCE_COL (row 0 valid).
    auto col_norm_post_op = [](uint32_t dst_idx) {
        if constexpr (is_log) {
            log_tile_init<false>();
            log_tile<false>(dst_idx);
        } else {
            if constexpr (is_safe) {
                clamp_tile_init();
                clamp_tile(dst_idx, ONE_BITS, FLT_MAX_BITS);
            }
            recip_tile_init();
            recip_tile(dst_idx);
        }
    };

    // compute_rt::CORE_TILE_ROWS == compute_col_rt::CORE_LINES (slot 0 of both layouts).
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(aten_softmax::compute_rt::CORE_TILE_ROWS);

    DataflowBuffer dfb_input_tiles(cb_input_tiles);
    DataflowBuffer dfb_reduce_scaler(cb_reduce_scaler);
    DataflowBuffer dfb_row_max(cb_row_max);
    DataflowBuffer dfb_exp_tiles(cb_exp_tiles);
    DataflowBuffer dfb_row_norm(cb_row_norm);
    DataflowBuffer dfb_output_tiles(cb_output_tiles);
    DataflowBuffer dfb_lane_sum(cb_lane_sum);
    DataflowBuffer dfb_lane_max(cb_lane_max);
    // R7: a resident block / segment lands in reader pushes of this many tiles per row (row_max_block folds each).
    constexpr uint32_t read_batch_tiles = get_named_compile_time_arg_val("read_batch_tiles");
    constexpr bool max_on_arrival = get_named_compile_time_arg_val("max_on_arrival") != 0;
    // Perf 1 (row_padded_sfpu_scope, row_scope_sfpu.hpp): x's last tile row of each image holds rows_valid = H % 32
    // valid rows (32: an aligned x); the SFPU passes of such a tile row (dim last) run on those rows' vectors only.
    // tile_row_padded(tile_row): whether a global tile row is an image's last one (folds to true / false at compile
    // time when every tile row is / none is).
    constexpr uint32_t rows_valid = get_named_compile_time_arg_val("rows_valid");
    constexpr uint32_t image_tile_rows = get_named_compile_time_arg_val("image_tile_rows");
    auto tile_row_padded = [](uint32_t tile_row) -> bool {
        if constexpr (aten_softmax::row_scope::is_full(rows_valid)) {
            return false;
        } else if constexpr (image_tile_rows == 1) {
            return true;
        } else {
            return tile_row % image_tile_rows == image_tile_rows - 1;
        }
    };
    // The block's rows: block-relative row r is global tile row first_tile_row + r.
    auto rows_from = [&](uint32_t first_tile_row) {
        return [=](uint32_t r) -> bool { return tile_row_padded(first_tile_row + r); };
    };

    // The startup's output CB only sets the initial pack format (every block operation reconfigures its own): the
    // Float32 row max, or the Float32 lane sum where the regime has no cb_row_max (outer_streaming).
    constexpr uint32_t cb_startup_out = regime_id == regime_outer_streaming ? cb_lane_sum : cb_row_max;
    compute_kernel_hw_startup(cb_input_tiles, cb_reduce_scaler, cb_startup_out);

    // ---- Block operations shared by the regimes (extent tile rows x tiles row tiles of a resident block) ----

    // row_max_block: m = max over the block's rows, in two steps (R7): the lane-wise fold runs AS x LANDS — the reader
    // pushes each row in batches of read_batch_tiles, and fold_rows_max_as_landed folds each batch elementwise into the
    // row's DEST accumulator while the next is still on the NoC (SFPU max, float32 DEST, exact for either x dtype) —
    // then reduce<MAX, REDUCE_ROW> finalizes within each row's lane-max tile (one tile per row) with the post-op.
    // cb_input_tiles stays resident for the exp pass.
    // (cb_x, cb_max): the block's x and max CBs — cb_input_tiles / cb_row_max, or a ragged split core's second piece's
    // (cb_input_tail / cb_row_max_tail: the first piece's x or max may still be resident at their fronts).
    // Without max_on_arrival (host: a row of one read batch, which has no arrival to overlap) the reduce helper takes
    // the resident row whole: float32 SFPU fold + finalize, bfloat16 FPU max (exact either way).
    auto row_max_block = [&]<uint32_t cb_x, uint32_t cb_max>(uint32_t extent, uint32_t tiles, uint32_t first_tile_row) {
        if constexpr (max_on_arrival) {
            DataflowBuffer dfb_x(cb_x);
            aten_softmax::fold_rows_max_as_landed<cb_x, cb_lane_max, rows_valid>(
                extent, tiles, read_batch_tiles, dfb_x, dfb_lane_max, rows_from(first_tile_row));
        }
        constexpr uint32_t cb_in = max_on_arrival ? cb_lane_max : cb_x;
        ckl::reduce<
            PoolType::MAX,
            ReduceDim::REDUCE_ROW,
            cb_in,
            cb_reduce_scaler,
            cb_max,
            max_on_arrival ? ckl::ReduceInputPolicy::BulkWaitBulkPop : ckl::ReduceInputPolicy::WaitUpfrontNoPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Accurate>(
            ckl::ReduceInputBlockShape::of(extent, max_on_arrival ? 1 : tiles),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            row_max_post_op);
    };

    // shifted_exp_block: exp(x - m), m broadcast along each tile row (col-0 valid -> Col broadcast), plus each tile
    // row's lane-wise sum of the exps -> cb_lane_sum (the row sum's per-tile fold, so row_denominator_block reduces
    // one tile per row). x and the max are resident (row_max_block waited x; the max is waited here).
    auto shifted_exp_block = [&]<uint32_t cb_x, uint32_t cb_max>(
                                 uint32_t extent, uint32_t tiles, uint32_t first_tile_row) {
        DataflowBuffer dfb_x(cb_x);
        DataflowBuffer dfb_max(cb_max);
        dfb_x.wait_front(extent * tiles);
        dfb_max.wait_front(extent);
        aten_softmax::exp_lane_sum_rows<cb_x, cb_max, cb_exp_tiles, cb_lane_sum, exp_block_lanes, keep_exp, rows_valid>(
            extent, tiles, dfb_exp_tiles, dfb_lane_sum, rows_from(first_tile_row));
        if constexpr (pop_x_after_exp) {
            dfb_x.pop_front(extent * tiles);
        }
        if constexpr (pop_max_after_exp) {
            dfb_max.pop_front(extent);
        }
    };

    // row_denominator_block: sum over each row of the block into cb_out, with the given post-op (fused in DEST).
    // `reconfig`: NONE after shifted_exp_block (exp_lane_sum_rows): its last unpack format is cb_row_max's and its
    // last pack format cb_lane_sum's (the split's send_max in between copies cb_row_max into cb_stats_local) —
    // Float32, like cb_lane_sum and every stats CB, for either x dtype.
    auto row_sum_block =
        [&]<uint32_t cb_in,
            uint32_t cb_out,
            ckl::ReduceInputPolicy policy,
            ckl::ReduceDataFormatReconfigMode reconfig = ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            class PostOp>(uint32_t extent, uint32_t tiles, PostOp post_op) {
            ckl::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_ROW,
                cb_in,
                cb_reduce_scaler,
                cb_out,
                policy,
                reconfig,
                ReduceFp32Mode::Accurate>(
                ckl::ReduceInputBlockShape::of(extent, tiles),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                post_op);
        };

    // emit_block (aten_softmax::emit_rows, emit_rows_sfpu.hpp): up to emit_lanes input tiles + the row's broadcast
    // stats per DEST window, one compile-time-addressed SFPU pass, one output push per tile. Pops its inputs.
    // emit_lanes is sized for this mode's flavour; the other flavour is still instantiated (if constexpr in a
    // non-template function), at 1 lane.
    constexpr uint32_t scaled_emit_lanes = is_log ? 1 : emit_lanes;
    constexpr uint32_t log_emit_lanes = is_log ? emit_lanes : 1;
    // softmax / safe_softmax: exp * bcast(norm).
    auto emit_scaled_exp = [&](uint32_t extent, uint32_t tiles, uint32_t first_tile_row) {
        dfb_exp_tiles.wait_front(extent * tiles);
        dfb_row_norm.wait_front(extent);
        aten_softmax::
            emit_rows<cb_exp_tiles, cb_row_max, cb_row_norm, cb_output_tiles, scaled_emit_lanes, false, rows_valid>(
                extent, tiles, dfb_output_tiles, rows_from(first_tile_row));
        dfb_exp_tiles.pop_front(extent * tiles);
        dfb_row_norm.pop_front(extent);
    };

    // log_softmax: (x - bcast(max)) - bcast(log sum) — x - max first (exact for nearby values; the reference's order).
    auto emit_log = [&]<uint32_t cb_x, uint32_t cb_max, uint32_t cb_norm>(
                        uint32_t extent,
                        uint32_t tiles,
                        uint32_t first_tile_row,
                        DataflowBuffer& dfb_max,
                        DataflowBuffer& dfb_norm) {
        DataflowBuffer dfb_x(cb_x);
        dfb_x.wait_front(extent * tiles);
        dfb_max.wait_front(extent);
        dfb_norm.wait_front(extent);
        aten_softmax::emit_rows<cb_x, cb_max, cb_norm, cb_output_tiles, log_emit_lanes, true, rows_valid>(
            extent, tiles, dfb_output_tiles, rows_from(first_tile_row));
        dfb_x.pop_front(extent * tiles);
        dfb_max.pop_front(extent);
        dfb_norm.pop_front(extent);
    };

    // ---- Column family (R4): second_last_* / outer_* (see the file header) ----
    // A generic lambda over the regime id: its body is instantiated only in the column builds (kernel_main is not a
    // template, so an `if constexpr` branch of it would be compiled in every regime's build).
    auto column_schedule = [&]<uint32_t R>() {
        if constexpr (
            R == regime_sl_resident || R == regime_sl_streaming || R == regime_outer_resident ||
            R == regime_outer_streaming) {
            constexpr bool second_last = R == regime_sl_resident || R == regime_sl_streaming;
            constexpr bool col_streamed = R == regime_sl_streaming || R == regime_outer_streaming;
            constexpr BroadcastType stats_bcast = second_last ? BroadcastType::ROW : BroadcastType::NONE;
            constexpr uint32_t line_tiles = row_tiles;

            // The column stats are whole tiles (outer) or row 0 (second_last's REDUCE_COL), so the col0 post-ops do
            // not apply: safe_softmax clamps the max over the whole tile (resident; streamed L is clamped already).
            auto line_max_post_op = []() {
                if constexpr (is_safe) {
                    return [](uint32_t dst_idx) {
                        clamp_tile_init();
                        clamp_tile(dst_idx, NEG_FLT_MAX_BITS, FLT_MAX_BITS);
                    };
                } else {
                    return ckl::NoOp{};
                }
            }();

            // second_last row_denominator_block: the line sum inside each tile of cb_in (row 0), normalizer fused.
            auto second_last_norm = [&]<uint32_t cb_in>(uint32_t extent) {
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_in,
                    cb_reduce_scaler,
                    cb_row_norm,
                    ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Accurate>(
                    ckl::ReduceInputBlockShape::of(1, extent),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    ckl::NoAccumulation{},
                    col_norm_post_op);
            };

            // outer row_denominator_block: the lane sum IS the line's sum; the normalizer elementwise, whole tiles.
            // cb_lane_sum waited (and later popped) by the caller.
            auto outer_norm = [&](uint32_t extent) {
                using LaneSum = ckl::CopyTile<
                    ckl::input(cb_lane_sum, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
                    ckl::Dst::D0>;
                using Norm = ckl::PackTile<
                    ckl::output(cb_row_norm, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd),
                    ckl::Dst::D0>;
                if constexpr (is_log) {
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(extent),
                        LaneSum{dfb_lane_sum},
                        ckl::Log<ckl::Approx::Exact, ckl::Dst::D0>{},
                        Norm{dfb_row_norm});
                } else if constexpr (is_safe) {
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(extent),
                        LaneSum{dfb_lane_sum},
                        ckl::Clamp<ckl::Dst::D0>{ONE_BITS, FLT_MAX_BITS},
                        ckl::Recip<ckl::Dst::D0>{},
                        Norm{dfb_row_norm});
                } else {
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(extent),
                        LaneSum{dfb_lane_sum},
                        ckl::Recip<ckl::Dst::D0>{},
                        Norm{dfb_row_norm});
                }
            };

            // Streamed emit of line j over a chunk's `valid` elements (tile t of line j at j + t * extent of the
            // row-major chunk): exp(x - M) * norm, or (x - M) - log S; M and the normalizer at tile j of their CBs.
            auto streamed_line_emit = [&]<uint32_t cb_m>(
                                          uint32_t valid, uint32_t j, uint32_t extent, DataflowBuffer& dfb_m) {
                using X = ckl::CopyTile<
                    ckl::input(
                        cb_input_tiles,
                        ckl::WaitPolicy::None,
                        ckl::PopPolicy::None,
                        ckl::InputTileMapping::Block,
                        ckl::DataFormatReconfig::Enabled,
                        ckl::TileAddressing::Strided),
                    ckl::Dst::D0>;
                constexpr auto m_in = ckl::input(
                    cb_m,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Offset);
                constexpr auto n_in = ckl::input(
                    cb_row_norm,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Offset);
                using Out = ckl::PackTile<
                    ckl::output(cb_output_tiles, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize),
                    ckl::Dst::D0>;
                const auto shape = ckl::IterationShape::grid(valid, 1).block_size(emit_lanes);
                const ckl::StridedTileRange line{j, extent};
                auto run = [&](auto m_elem, auto n_elem) {
                    if constexpr (is_log) {
                        ckl::eltwise_chain(
                            shape,
                            X{dfb_input_tiles, line},
                            m_elem,
                            n_elem,
                            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0>{},
                            Out{dfb_output_tiles});
                    } else {
                        ckl::eltwise_chain(
                            shape,
                            X{dfb_input_tiles, line},
                            m_elem,
                            n_elem,
                            aten_softmax::ShiftedExpOp<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0>{},
                            Out{dfb_output_tiles});
                    }
                };
                if constexpr (second_last) {
                    run(ckl::UnaryBcast<ckl::BroadcastDim::Row, m_in, ckl::Dst::D1>{dfb_m, j},
                        ckl::UnaryBcast<ckl::BroadcastDim::Row, n_in, ckl::Dst::D2>{dfb_row_norm, j});
                } else {
                    run(ckl::CopyTile<m_in, ckl::Dst::D1>{dfb_m, j},
                        ckl::CopyTile<n_in, ckl::Dst::D2>{dfb_row_norm, j});
                }
            };

            for (uint32_t block_line = 0; block_line < core_tile_rows; block_line += block_tile_rows) {
                // The ragged block (extent < block_tile_rows) is always this core's last.
                const uint32_t extent =
                    (core_tile_rows - block_line) < block_tile_rows ? (core_tile_rows - block_line) : block_tile_rows;
                if constexpr (!col_streamed) {
                    // ---- resident: the block's extent x line_tiles tiles stay in L1 across the four passes.
                    {
                        MaybeDeviceZoneScope("compute_wait_x");
                        dfb_input_tiles.wait_front(extent * line_tiles);
                    }
                    {
                        MaybeDeviceZoneScope("compute_max");
                        if constexpr (second_last) {
                            ckl::reduce<
                                PoolType::MAX,
                                ReduceDim::REDUCE_COL,
                                cb_input_tiles,
                                cb_reduce_scaler,
                                cb_row_max,
                                ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                                ReduceFp32Mode::Accurate>(
                                ckl::ReduceInputBlockShape::of(line_tiles, extent),
                                ckl::ReduceInputMemoryLayout::contiguous(),
                                ckl::NoAccumulation{},
                                line_max_post_op);
                        } else {
                            aten_softmax::fold_lines_max<cb_input_tiles, cb_row_max>(
                                extent, line_tiles, 1, extent, line_max_post_op, dfb_row_max);
                        }
                    }
                    dfb_row_max.wait_front(extent);
                    {
                        MaybeDeviceZoneScope("compute_exp");
                        aten_softmax::exp_lane_sum_lines<
                            cb_input_tiles,
                            cb_row_max,
                            cb_exp_tiles,
                            cb_lane_sum,
                            exp_block_lanes,
                            keep_exp,
                            stats_bcast>(extent, line_tiles, 1, extent, dfb_exp_tiles, dfb_lane_sum);
                    }
                    if constexpr (!is_log) {  // x and the max are dead after the exp pass (see the file header)
                        dfb_input_tiles.pop_front(extent * line_tiles);
                        dfb_row_max.pop_front(extent);
                    }
                    {
                        MaybeDeviceZoneScope("compute_sum");
                        dfb_lane_sum.wait_front(extent);
                        if constexpr (second_last) {
                            second_last_norm.template operator()<cb_lane_sum>(extent);
                        } else {
                            outer_norm(extent);
                        }
                        dfb_lane_sum.pop_front(extent);
                    }
                    dfb_row_norm.wait_front(extent);
                    MaybeDeviceZoneScope("compute_emit");  // to the end of the block: the emit and its pops
                    if constexpr (is_log) {
                        aten_softmax::emit_lines<
                            cb_input_tiles,
                            cb_row_max,
                            cb_row_norm,
                            cb_output_tiles,
                            log_emit_lanes,
                            true,
                            stats_bcast>(extent, line_tiles, 1, extent, dfb_output_tiles);
                        dfb_input_tiles.pop_front(extent * line_tiles);
                        dfb_row_max.pop_front(extent);
                    } else {
                        // cb_exp_tiles holds the exps in line order (line j's tiles at j * line_tiles ..).
                        dfb_exp_tiles.wait_front(extent * line_tiles);
                        aten_softmax::emit_lines<
                            cb_exp_tiles,
                            cb_row_max,
                            cb_row_norm,
                            cb_output_tiles,
                            scaled_emit_lanes,
                            false,
                            stats_bcast>(extent, line_tiles, line_tiles, 1, dfb_output_tiles);
                        dfb_exp_tiles.pop_front(extent * line_tiles);
                    }
                    dfb_row_norm.pop_front(extent);
                } else {
                    // ---- streamed: chunks of block_row_tiles elements, pushed at the nominal chunk_quantum.
                    constexpr uint32_t chunk_quantum = block_row_tiles * block_tile_rows;
                    MaybeDeviceZoneScope("compute_line_block");  // the streamed block: both passes (per-pass zones
                                                                 // would cost 2 markers per chunk per line)
                    // First read: online lane-wise (max, sum) of every line. Each line's (L, S) rotates through
                    // cb_lane_max / cb_lane_sum (block_tile_rows tiles each) in line order; a ragged block turns its
                    // absent lines' slots too, so every chunk rotates the rings by block_tile_rows and line 0's state
                    // is always at a ring-aligned front (the finalize reads the states by index).
                    for (uint32_t e0 = 0; e0 < line_tiles; e0 += block_row_tiles) {
                        const uint32_t valid =
                            (line_tiles - e0) < block_row_tiles ? (line_tiles - e0) : block_row_tiles;
                        const bool first_chunk = e0 == 0;
                        dfb_input_tiles.wait_front(chunk_quantum);
                        for (uint32_t j = 0; j < block_tile_rows; ++j) {
                            if (j < extent) {
                                aten_softmax::online_stats_chunk<cb_input_tiles, cb_lane_max, cb_lane_sum>(
                                    valid, first_chunk, dfb_lane_max, dfb_lane_sum, j, extent);
                            } else {
                                if (!first_chunk) {
                                    dfb_lane_max.wait_front(1);
                                    dfb_lane_sum.wait_front(1);
                                    dfb_lane_max.pop_front(1);
                                    dfb_lane_sum.pop_front(1);
                                }
                                dfb_lane_max.reserve_back(1);
                                dfb_lane_sum.reserve_back(1);
                                dfb_lane_max.push_back(1);
                                dfb_lane_sum.push_back(1);
                            }
                        }
                        dfb_input_tiles.pop_front(chunk_quantum);
                    }
                    // Finalize: the line statistics and the normalizer.
                    dfb_lane_max.wait_front(extent);
                    dfb_lane_sum.wait_front(extent);
                    if constexpr (second_last) {
                        // m = max down each lane-max tile (row 0; L is clamped already), then
                        // s = sum down each S * exp(L - bcast_row m) (exp argument <= 0), the normalizer fused.
                        ckl::reduce<
                            PoolType::MAX,
                            ReduceDim::REDUCE_COL,
                            cb_lane_max,
                            cb_reduce_scaler,
                            cb_row_max,
                            ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                            ReduceFp32Mode::Accurate>(ckl::ReduceInputBlockShape::of(1, extent));
                        ckl::eltwise_chain(
                            ckl::IterationShape::tiles(extent),
                            ckl::CopyTile<
                                ckl::input(
                                    cb_lane_sum,
                                    ckl::WaitPolicy::None,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Block),
                                ckl::Dst::D0>{dfb_lane_sum},
                            ckl::CopyTile<
                                ckl::input(
                                    cb_lane_max,
                                    ckl::WaitPolicy::None,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Block),
                                ckl::Dst::D1>{dfb_lane_max},
                            ckl::UnaryBcast<
                                ckl::BroadcastDim::Row,
                                ckl::input(
                                    cb_row_max,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Block),
                                ckl::Dst::D2>{dfb_row_max},
                            aten_softmax::ShiftedExpOp<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},
                            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                            ckl::PackTile<
                                ckl::output(cb_exp_tiles, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd),
                                ckl::Dst::D0>{dfb_exp_tiles});
                        dfb_lane_max.pop_front(block_tile_rows);
                        dfb_exp_tiles.wait_front(extent);
                        second_last_norm.template operator()<cb_exp_tiles>(extent);
                        dfb_exp_tiles.pop_front(extent);
                    } else {
                        outer_norm(extent);  // M = L stays in cb_lane_max for the emit
                    }
                    dfb_lane_sum.pop_front(block_tile_rows);

                    // Second read: the emit, chunk by chunk, line by line.
                    constexpr uint32_t cb_m = second_last ? cb_row_max : cb_lane_max;
                    DataflowBuffer& dfb_m = second_last ? dfb_row_max : dfb_lane_max;
                    dfb_m.wait_front(extent);
                    dfb_row_norm.wait_front(extent);
                    for (uint32_t e0 = 0; e0 < line_tiles; e0 += block_row_tiles) {
                        const uint32_t valid =
                            (line_tiles - e0) < block_row_tiles ? (line_tiles - e0) : block_row_tiles;
                        dfb_input_tiles.wait_front(chunk_quantum);
                        for (uint32_t j = 0; j < extent; ++j) {
                            streamed_line_emit.template operator()<cb_m>(valid, j, extent, dfb_m);
                        }
                        dfb_input_tiles.pop_front(chunk_quantum);
                    }
                    dfb_m.pop_front(second_last ? extent : block_tile_rows);
                    dfb_row_norm.pop_front(extent);
                }
            }
        }
    };

    if constexpr (columns) {
        column_schedule.template operator()<regime_id>();
    } else if constexpr (!long_rows) {
        // the core's first global tile row (row scope)
        const uint32_t start_tile_row = get_arg_val<uint32_t>(aten_softmax::compute_rt::START_TILE_ROW);
        for (uint32_t block_row = 0; block_row < core_tile_rows; block_row += block_tile_rows) {
            // The ragged block (block_extent < block_tile_rows) is always this core's last.
            const uint32_t block_extent =
                (core_tile_rows - block_row) < block_tile_rows ? (core_tile_rows - block_row) : block_tile_rows;
            const uint32_t block_first_tile_row = start_tile_row + block_row;
            // Stage zones (perf_instrumentation.hpp; permanent). compute_max is occupancy: the max folds x as it
            // lands, so it includes the wait for the reader's batches (the reader's zones time the landing).
            {
                MaybeDeviceZoneScope("compute_max");
                row_max_block.template operator()<cb_input_tiles, cb_row_max>(
                    block_extent, block_row_tiles, block_first_tile_row);
            }
            {
                MaybeDeviceZoneScope("compute_exp");
                shifted_exp_block.template operator()<cb_input_tiles, cb_row_max>(
                    block_extent, block_row_tiles, block_first_tile_row);
            }
            {
                MaybeDeviceZoneScope("compute_sum");
                row_sum_block.template operator()<
                    cb_lane_sum,
                    cb_row_norm,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::NONE>(block_extent, 1, row_norm_post_op);
            }
            {
                // Includes the pack thread's back-pressure on cb_output_tiles (the writer's drain).
                MaybeDeviceZoneScope("compute_emit");
                if constexpr (is_log) {
                    emit_log.template operator()<cb_input_tiles, cb_row_max, cb_row_norm>(
                        block_extent, block_row_tiles, block_first_tile_row, dfb_row_max, dfb_row_norm);
                } else {
                    emit_scaled_exp(block_extent, block_row_tiles, block_first_tile_row);
                }
            }
        }
    } else {
        const uint32_t seg_tiles = get_arg_val<uint32_t>(aten_softmax::compute_rt::SEG_TILES);
        const bool is_root = get_arg_val<uint32_t>(aten_softmax::compute_rt::IS_ROOT) != 0;
        // Ragged split (R6): the core's second piece (0 tiles: none) and the CBs it runs through.
        constexpr bool ragged = get_named_compile_time_arg_val("split_rows_per_group") > 1;
        constexpr uint32_t cb_input_tail = get_named_compile_time_arg_val("cb_input_tail");
        constexpr uint32_t cb_row_max_tail = get_named_compile_time_arg_val("cb_row_max_tail");
        const uint32_t tail_tiles = get_arg_val<uint32_t>(aten_softmax::compute_rt::TAIL_TILES);
        // Global tile rows (row scope): the core's first row (piece 0 / its streamed rows) and its second piece's.
        const uint32_t start_tile_row = get_arg_val<uint32_t>(aten_softmax::compute_rt::START_TILE_ROW);
        const uint32_t tail_tile_row = get_arg_val<uint32_t>(aten_softmax::compute_rt::TAIL_TILE_ROW);

        DataflowBuffer dfb_stats_local(cb_stats_local);
        DataflowBuffer dfb_gather_max(cb_gather_max);
        DataflowBuffer dfb_gather_sum(cb_gather_sum);
        DataflowBuffer dfb_stats_global_out(cb_stats_global_out);
        DataflowBuffer dfb_global_max(cb_global_max);
        DataflowBuffer dfb_global_norm(cb_global_norm);

        // m_j -> cb_stats_local (the first of the two exchanged stats). cb_row_max is popped here unless the emit
        // still needs it (the resident softmax factor).
        auto send_max = [&]<ckl::PopPolicy pop, uint32_t cb_max>() {
            DataflowBuffer dfb_max(cb_max);
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::CopyTile<
                    ckl::input(cb_max, ckl::WaitPolicy::Upfront, pop, ckl::InputTileMapping::Scalar),
                    ckl::Dst::D0>{dfb_max},
                ckl::PackTile<ckl::output(cb_stats_local), ckl::Dst::D0>{dfb_stats_local});
        };

        // Root (Perf 2, split_combine_sfpu.hpp): fold the group's gathered (m_j, s_j) rows into M (row-0 valid) and
        // 1/S or log S, both -> the reader. Online: the reader pushes each gather tile as its members complete and
        // records the arrival order in cb_stats_landing's first words; each tile folds in on arrival (M rescale), so
        // after the last member's stats land only one tile's fold and the finalize remain. One DEST window, scoped to
        // the gather's valid rows (members) and columns (the group's tile row's valid rows).
        constexpr int combine_mode =
            is_log ? aten_softmax::split_combine::LOG
                   : (is_safe ? aten_softmax::split_combine::SAFE : aten_softmax::split_combine::SOFTMAX);
        auto combine_group_stats = [&](uint32_t group_tile_row) {
            aten_softmax::row_scope::dispatch<rows_valid>(tile_row_padded(group_tile_row), [&]<uint32_t HC>() {
                aten_softmax::split_combine::combine_group_stats_online<
                    cb_gather_max,
                    cb_gather_sum,
                    cb_stats_global_out,
                    cb_stats_landing,
                    gather_tiles,
                    group_size,
                    HC,
                    combine_mode>(dfb_gather_max, dfb_gather_sum, dfb_stats_global_out);
            });
        };

        // Ragged split root (R6): the group's pieces' (m_j, s_j) sit as row k (the piece's tile row in the group) of
        // gather tile p (its position among the row's pieces), so the combine is elementwise across the gather tiles
        // (split_combine::combine_piece_stats_scoped, one DEST window, row-scoped to the group's rows) ->
        // cb_stats_global_out (M, normalizer), row k = tile row k's stats, multicast whole by the reader.
        auto combine_piece_stats = [&]() {
            constexpr uint32_t k_rows = get_named_compile_time_arg_val("split_rows_per_group");
            aten_softmax::split_combine::combine_piece_stats_scoped<
                cb_gather_max,
                cb_gather_sum,
                cb_stats_global_out,
                (k_rows > 1 ? k_rows : 32),
                combine_mode>(gather_tiles, dfb_gather_max, dfb_gather_sum, dfb_stats_global_out);
        };

        for (uint32_t row = 0; row < core_tile_rows; ++row) {
            if constexpr (!streamed) {
                // ---- last_split_row: each of the core's pieces is one resident block (G > 1). Every piece's stats
                // go out before any exchange wait (the pieces' groups never wait on each other's emits).
                auto piece_stats = [&]<uint32_t cb_x, uint32_t cb_max>(uint32_t tiles, uint32_t piece_tile_row) {
                    {
                        MaybeDeviceZoneScope("compute_max");  // occupancy: folds x as it lands
                        row_max_block.template operator()<cb_x, cb_max>(1, tiles, piece_tile_row);
                    }
                    {
                        MaybeDeviceZoneScope("compute_exp");
                        shifted_exp_block.template operator()<cb_x, cb_max>(1, tiles, piece_tile_row);
                    }
                    {
                        MaybeDeviceZoneScope("compute_sum");  // m_j and s_j -> cb_stats_local (the writer sends)
                        send_max.template operator()<is_log ? ckl::PopPolicy::AtEnd : ckl::PopPolicy::None, cb_max>();
                        row_sum_block.template operator()<
                            cb_lane_sum,
                            cb_stats_local,
                            ckl::ReduceInputPolicy::BulkWaitBulkPop,
                            ckl::ReduceDataFormatReconfigMode::NONE>(1, 1, ckl::NoOp{});
                    }
                };
                auto piece_emit = [&]<uint32_t cb_x, uint32_t cb_max>(uint32_t tiles, uint32_t piece_tile_row) {
                    {
                        // The exchange's rendezvous on this core: the group's (M, normalizer), expanded by the
                        // reader (the emit's own wait then finds them resident).
                        MaybeDeviceZoneScope("compute_wait_global");
                        dfb_global_max.wait_front(1);
                        dfb_global_norm.wait_front(1);
                    }
                    MaybeDeviceZoneScope("compute_emit");  // includes the pack's back-pressure on cb_output_tiles
                    if constexpr (is_log) {
                        emit_log.template operator()<cb_x, cb_global_max, cb_global_norm>(
                            1, tiles, piece_tile_row, dfb_global_max, dfb_global_norm);
                    } else {
                        // f_j = exp(m_j - M) * (1/S) -> cb_row_norm, then the resident emit. Pops m_j, M and 1/S.
                        DataflowBuffer dfb_max(cb_max);
                        ckl::eltwise_chain(
                            ckl::IterationShape::one_tile(),
                            ckl::CopyTile<
                                ckl::input(
                                    cb_max,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::AtEnd,
                                    ckl::InputTileMapping::Scalar),
                                ckl::Dst::D0>{dfb_max},
                            ckl::CopyTile<
                                ckl::input(
                                    cb_global_max,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::AtEnd,
                                    ckl::InputTileMapping::Scalar),
                                ckl::Dst::D1>{dfb_global_max},
                            ckl::CopyTile<
                                ckl::input(
                                    cb_global_norm,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::AtEnd,
                                    ckl::InputTileMapping::Scalar),
                                ckl::Dst::D2>{dfb_global_norm},
                            aten_softmax::ShiftedExpOp<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0>{},
                            ckl::PackTile<ckl::output(cb_row_norm), ckl::Dst::D0>{dfb_row_norm});
                        emit_scaled_exp(1, tiles, piece_tile_row);
                    }
                };
                piece_stats.template operator()<cb_input_tiles, cb_row_max>(seg_tiles, start_tile_row + row);
                if constexpr (ragged) {
                    if (tail_tiles > 0) {
                        piece_stats.template operator()<cb_input_tail, cb_row_max_tail>(tail_tiles, tail_tile_row);
                    }
                }
                if (is_root) {
                    MaybeDeviceZoneScope("compute_combine");  // occupancy: includes the gather wait
                    if constexpr (ragged) {
                        combine_piece_stats();
                    } else {
                        combine_group_stats(start_tile_row + row);
                    }
                }
                piece_emit.template operator()<cb_input_tiles, cb_row_max>(seg_tiles, start_tile_row + row);
                if constexpr (ragged) {
                    if (tail_tiles > 0) {
                        piece_emit.template operator()<cb_input_tail, cb_row_max_tail>(tail_tiles, tail_tile_row);
                    }
                }
            } else {
                // ---- last_streaming: online stats over the segment's chunks (first read).
                const bool row_padded = tile_row_padded(start_tile_row + row);
                for (uint32_t t0 = 0; t0 < seg_tiles; t0 += block_row_tiles) {
                    const uint32_t valid = (seg_tiles - t0) < block_row_tiles ? (seg_tiles - t0) : block_row_tiles;
                    {
                        MaybeDeviceZoneScope("compute_wait_x");
                        dfb_input_tiles.wait_front(block_row_tiles);
                    }
                    {
                        MaybeDeviceZoneScope("compute_stats_chunk");
                        aten_softmax::row_scope::dispatch<rows_valid>(row_padded, [&]<uint32_t HH>() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
                            // Perf 2: the block-op stats pass (streamed_block_ops.hpp), bitwise equal.
                            aten_softmax::streamed::stats_chunk<cb_input_tiles, cb_lane_max, cb_lane_sum, HH>(
                                valid, t0 == 0, dfb_lane_max, dfb_lane_sum);
#else
                            aten_softmax::online_stats_chunk<cb_input_tiles, cb_lane_max, cb_lane_sum, HH>(
                                valid, t0 == 0, dfb_lane_max, dfb_lane_sum);
#endif
                        });
                    }
                    dfb_input_tiles.pop_front(block_row_tiles);
                }
                {
                    MaybeDeviceZoneScope("compute_finalize");  // root: includes the gather wait (combine)
                    // Finalize within the tile, once per tile row: m = max over the lanes of L (already clamped), then
                    // s = sum over the lanes of S * exp(L - m).
                    ckl::reduce<
                        PoolType::MAX,
                        ReduceDim::REDUCE_ROW,
                        cb_lane_max,
                        cb_reduce_scaler,
                        cb_row_max,
                        ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                        ReduceFp32Mode::Accurate>(ckl::ReduceInputBlockShape::of(1, 1));
                    ckl::eltwise_chain(
                        ckl::IterationShape::one_tile(),
                        ckl::CopyTile<
                            ckl::input(
                                cb_lane_sum,
                                ckl::WaitPolicy::Upfront,
                                ckl::PopPolicy::AtEnd,
                                ckl::InputTileMapping::Scalar),
                            ckl::Dst::D0>{dfb_lane_sum},
                        ckl::CopyTile<
                            ckl::input(
                                cb_lane_max,
                                ckl::WaitPolicy::Upfront,
                                ckl::PopPolicy::AtEnd,
                                ckl::InputTileMapping::Scalar),
                            ckl::Dst::D1>{dfb_lane_max},
                        ckl::UnaryBcast<
                            ckl::BroadcastDim::Col,
                            ckl::input(
                                cb_row_max,
                                ckl::WaitPolicy::Upfront,
                                ckl::PopPolicy::None,
                                ckl::InputTileMapping::Scalar),
                            ckl::Dst::D2>{dfb_row_max},
                        aten_softmax::ShiftedExpOp<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},
                        ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                        ckl::PackTile<ckl::output(cb_exp_tiles), ckl::Dst::D0>{dfb_exp_tiles});
                    if constexpr (exchange) {
                        send_max.template operator()<ckl::PopPolicy::AtEnd, cb_row_max>();
                        row_sum_block
                            .template operator()<cb_exp_tiles, cb_stats_local, ckl::ReduceInputPolicy::BulkWaitBulkPop>(
                                1, 1, ckl::NoOp{});
                        if (is_root) {
                            combine_group_stats(start_tile_row + row);
                        }
                    } else {
                        row_sum_block
                            .template operator()<cb_exp_tiles, cb_row_norm, ckl::ReduceInputPolicy::BulkWaitBulkPop>(
                                1, 1, row_norm_post_op);
                    }
                }

                // ---- emit over the segment's chunks (second read), M and the normalizer broadcast along rows.
                constexpr uint32_t cb_m = exchange ? cb_global_max : cb_row_max;
                constexpr uint32_t cb_n = exchange ? cb_global_norm : cb_row_norm;
                DataflowBuffer& dfb_m = exchange ? dfb_global_max : dfb_row_max;
                DataflowBuffer& dfb_n = exchange ? dfb_global_norm : dfb_row_norm;
                if constexpr (exchange) {
                    MaybeDeviceZoneScope("compute_wait_global");  // the exchange's rendezvous on this core
                    dfb_m.wait_front(1);
                    dfb_n.wait_front(1);
                }
#if defined(ATEN_SOFTMAX_EXP_PAIR)
                // Perf 2 (streamed_block_ops.hpp): the packed stats tile (M | normalizer) once per segment into
                // cb_exp_tiles (idle after the finalize), then the block-op emit: up to 3 x tiles + the packed tile per
                // DEST window, one SFPU pass (row-scoped), 1 + 1/3 unpacks per output tile. Bitwise equal to the chain.
                aten_softmax::streamed::build_packed_stats<cb_m, cb_n, cb_exp_tiles>(dfb_m, dfb_n, dfb_exp_tiles);
                dfb_exp_tiles.wait_front(1);
                pack_reconfig_data_format(cb_output_tiles);
                for (uint32_t t0 = 0; t0 < seg_tiles; t0 += block_row_tiles) {
                    const uint32_t valid = (seg_tiles - t0) < block_row_tiles ? (seg_tiles - t0) : block_row_tiles;
                    {
                        MaybeDeviceZoneScope("compute_wait_x");
                        dfb_input_tiles.wait_front(block_row_tiles);
                    }
                    {
                        MaybeDeviceZoneScope("compute_emit_chunk");  // includes the pack's back-pressure
                        aten_softmax::row_scope::dispatch<rows_valid>(row_padded, [&]<uint32_t HH>() {
                            aten_softmax::streamed::
                                emit_chunk<cb_input_tiles, cb_exp_tiles, cb_output_tiles, is_log, HH>(
                                    valid, dfb_output_tiles);
                        });
                    }
                    dfb_input_tiles.pop_front(block_row_tiles);
                }
                dfb_exp_tiles.pop_front(1);
                dfb_m.pop_front(1);
                dfb_n.pop_front(1);
#else
                for (uint32_t t0 = 0; t0 < seg_tiles; t0 += block_row_tiles) {
                    const uint32_t valid = (seg_tiles - t0) < block_row_tiles ? (seg_tiles - t0) : block_row_tiles;
                    {
                        MaybeDeviceZoneScope("compute_wait_x");
                        dfb_input_tiles.wait_front(block_row_tiles);
                    }
                    MaybeDeviceZoneScope("compute_emit_chunk");  // includes the pack's back-pressure
                    if constexpr (is_log) {
                        ckl::eltwise_chain(
                            ckl::IterationShape::tiles(valid).block_size(emit_lanes),
                            ckl::CopyTile<
                                ckl::input(
                                    cb_input_tiles,
                                    ckl::WaitPolicy::None,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Block),
                                ckl::Dst::D0>{dfb_input_tiles},
                            ckl::UnaryBcast<
                                ckl::BroadcastDim::Col,
                                ckl::input(
                                    cb_m,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Scalar),
                                ckl::Dst::D1>{dfb_m},
                            ckl::UnaryBcast<
                                ckl::BroadcastDim::Col,
                                ckl::input(
                                    cb_n,
                                    ckl::WaitPolicy::Upfront,
                                    ckl::PopPolicy::None,
                                    ckl::InputTileMapping::Scalar),
                                ckl::Dst::D2>{dfb_n},
                            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0>{},
                            ckl::PackTile<
                                ckl::output(
                                    cb_output_tiles, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize),
                                ckl::Dst::D0>{dfb_output_tiles});
                    } else {
                        aten_softmax::row_scope::dispatch<rows_valid>(row_padded, [&]<uint32_t HH>() {
                            ckl::eltwise_chain(
                                ckl::IterationShape::tiles(valid).block_size(emit_lanes),
                                ckl::CopyTile<
                                    ckl::input(
                                        cb_input_tiles,
                                        ckl::WaitPolicy::None,
                                        ckl::PopPolicy::None,
                                        ckl::InputTileMapping::Block),
                                    ckl::Dst::D0>{dfb_input_tiles},
                                ckl::UnaryBcast<
                                    ckl::BroadcastDim::Col,
                                    ckl::input(
                                        cb_m,
                                        ckl::WaitPolicy::Upfront,
                                        ckl::PopPolicy::None,
                                        ckl::InputTileMapping::Scalar),
                                    ckl::Dst::D1>{dfb_m},
                                ckl::UnaryBcast<
                                    ckl::BroadcastDim::Col,
                                    ckl::input(
                                        cb_n,
                                        ckl::WaitPolicy::Upfront,
                                        ckl::PopPolicy::None,
                                        ckl::InputTileMapping::Scalar),
                                    ckl::Dst::D2>{dfb_n},
                                aten_softmax::ShiftedExpOp<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0, HH>{},
                                aten_softmax::MulBinaryOp<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0, HH>{},
                                ckl::PackTile<
                                    ckl::output(
                                        cb_output_tiles,
                                        ckl::ReservePolicy::PerBlockSize,
                                        ckl::PushPolicy::PerBlockSize),
                                    ckl::Dst::D0>{dfb_output_tiles});
                        });
                    }
                    dfb_input_tiles.pop_front(block_row_tiles);
                }
                dfb_m.pop_front(1);
                dfb_n.pop_front(1);
#endif
            }
        }
    }

    // The scaler page was pushed once by the reader and waited (never popped) by every reduce: pop it once.
    dfb_reduce_scaler.pop_front(1);
}
