// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, the transposed-window path (Perf 2; transpose_window_common.hpp), on NCRISC / NoC0. It
// assembles each PRE-transpose tile of a "consecutive source rows" view (a K^T window that starts mid-tile) into
// cb_src_tiles for the transpose compute stage, which reads CB pages at fixed addresses (so no shifted slot).
//
// vs. the op's row_gather reader (general_runs path) it bypasses: the start comes from a per-core table in the common
// args (no work_split / walk_digits / start_levels divisions on a one-tile core), no cur[] walk pass, no band plan and
// no cb_gather_plan handoff (the writer needs nothing from this RISC for these views), one tight segment loop. Same
// mechanism per segment: congruent with its slot mod NOC_DRAM_READ_ALIGNMENT_BYTES -> straight from DRAM into the
// slot (a whole face pair: one read), else staged at a congruent address + one local move per face column.
//
// split_row (compile-time arg 10): 0 = this RISC reads every row and fills the padding; else it reads dst rows
// [0, split_row) of each tile only, and the writer (BRISC / NoC1) reads rows [split_row, 32) + fills the class zero
// runs, then signals the compute stage through cb_sync (both RISCs' bytes land before the transpose).
//
// No kernel_lib helper: what this replaces is the op's own row_gather reader (measured, perf_experiments/
// transpose_window_lean, Blackhole, k_transpose_window bf16 2839 -> 2053 ns with the writer split); the local moves
// have per-segment runtime sizes (the stateful raw noc_async_read_with_state, as the op).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "transpose_window_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::window_reader_ct;
constexpr uint32_t cb_src = get_compile_time_arg_val(ct::CB_SRC);
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
constexpr uint32_t stage_half = get_compile_time_arg_val(ct::STAGE_HALF);  // one face-column staging region
constexpr uint32_t R = get_compile_time_arg_val(ct::MAX_WALK_RANK);
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
constexpr uint32_t split_row = get_compile_time_arg_val(ct::SPLIT_ROW);  // 0: every row; else rows [0, split_row)
constexpr bool split = split_row != 0;
constexpr uint32_t SRC_CT = ct::COUNT;

using G = transpose_window::Geometry<tile_bytes>;
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
using A = transpose_window::Args<R, ClassRuns::WORDS>;
constexpr uint32_t rows_end = split ? split_row : transpose_window::TILE_DIM;  // this RISC's dst rows: [0, rows_end)
}  // namespace

void kernel_main() {
    constexpr auto src_args = TensorAccessorArgs<SRC_CT>();
    transpose_window::Start s;
    transpose_window::Walk<R, ClassRuns::WORDS, ROW_PARTIAL, COL_PARTIAL> walk;
    {
        MaybeDeviceZoneScope("tr_init");  // the core's start: table entry (+ digits on a multi-tile core)
        s = transpose_window::core_start<R, ClassRuns::WORDS>();
        if (s.count != 0) {
            walk.init(s);
        }
    }
    if (s.count == 0) {
        return;  // an idle core of the whole-row core set
    }
    const uint32_t H = walk.H;
    const uint32_t stc = get_common_arg_val<uint32_t>(A::STC);
    const uint32_t stpm = get_common_arg_val<uint32_t>(A::STPM);
    // the partial-tile args only where a partial tile can occur (a one-tile core of a full tile skips 2 L1 loads)
    uint32_t valid_rows = transpose_window::TILE_DIM;
    uint32_t valid_cols = transpose_window::TILE_DIM;
    if (s.count > 1 || walk.cls != 0) {
        valid_rows = get_common_arg_val<uint32_t>(A::VALID_ROWS);
        valid_cols = get_common_arg_val<uint32_t>(A::VALID_COLS);
    }
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(A::SRC_ADDR), tile_bytes);
    const tt_l1_ptr ClassRuns* class_runs = reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(A::CLASS));

    // column-partial tiles (pre-transpose: the last tile column, cols < 32): face column 1 is read only when cols > 16
    // (else it is a class zero run); the padding columns of the valid rows (tails) are zeroed after the read barrier
    const uint32_t col_left_bytes =
        (valid_cols < transpose_window::FACE_DIM ? valid_cols : transpose_window::FACE_DIM) * G::elem_bytes;
    const uint32_t col_right_bytes =
        (valid_cols > transpose_window::FACE_DIM ? valid_cols - transpose_window::FACE_DIM : 0) * G::elem_bytes;
    partial_tile::ColumnTails<tile_bytes> tails;
    tails.init(valid_cols);
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t stage_left = get_write_ptr(cb_stage);  // this RISC's staging: [face column 0 | face column 1]

    auto direct = [](uint32_t dst, uint32_t src_off) {
        return ((dst ^ src_off) & (transpose_window::DRAM_ALIGN - 1)) == 0;
    };

    uint8_t tile_cls[block_tiles];
    const uint32_t num_blocks = (s.count + block_tiles - 1) / block_tiles;
    uint32_t left = s.count;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t extent = left < block_tiles ? left : block_tiles;
        left -= extent;
        cb_reserve_back(cb_src, block_tiles);
        const uint32_t base = get_write_ptr(cb_src);
        const auto walk0 = walk;  // the block's first tile: replayed for the staged moves
        uint32_t staged = 0;
        uint32_t partial = 0;
        {
            MaybeDeviceZoneScope("tr_issue");  // segment walk + direct / staged DRAM reads (issue only)
            uint32_t stage_ptr = stage_left;
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t cls = walk.cls;
                const uint32_t rows = (cls & ROW_PARTIAL) ? valid_rows : transpose_window::TILE_DIM;
                tile_cls[t] = cls;
                partial |= cls;
                const bool read_right = (cls & COL_PARTIAL) == 0 || col_right_bytes != 0;
                const uint32_t slot = base + t * tile_bytes;
                transpose_window::for_each_segment(
                    walk.m,
                    walk.row,
                    walk.col / transpose_window::TILE_DIM,
                    0,
                    rows < rows_end ? rows : rows_end,
                    H,
                    stc,
                    stpm,
                    [&](uint32_t tile, uint32_t srow, uint32_t r, uint32_t n) {
                        const uint32_t src_off = G::row_offset(srow);
                        const uint32_t dst = slot + G::row_offset(r);
                        const uint64_t src_noc = src.get_noc_addr(tile, src_off);
                        const uint32_t n_bytes = n * G::face_row_bytes;
                        if (direct(dst, src_off)) {
                            if (n == transpose_window::FACE_DIM && read_right) {
                                // a whole face pair on both sides: both face columns one contiguous range
                                noc_async_read<G::face_pair_bytes>(src_noc, dst, G::face_pair_bytes);
                            } else {
                                noc_async_read<G::face_bytes>(src_noc, dst, n_bytes);
                                if (read_right) {
                                    noc_async_read<G::face_bytes>(
                                        src_noc + G::face_bytes, dst + G::face_bytes, n_bytes);
                                }
                            }
                        } else {
                            const uint32_t a =
                                transpose_window::place(stage_ptr, src_off & (transpose_window::DRAM_ALIGN - 1));
                            noc_async_read<G::face_bytes>(src_noc, a, n_bytes);
                            noc_async_read<G::face_bytes>(src_noc + G::face_bytes, a + stage_half, n_bytes);
                            stage_ptr = a + n_bytes;
                            ++staged;
                        }
                    });
                if (t + 1 < extent || left != 0) {
                    walk.step();
                }
            }
            // the class zero runs (rows past the valid rows, face column 1 when cols <= 16), disjoint from every read
            // byte: under the same barrier (the writer fills them in split mode)
            if (!split && partial != 0) {
                noc_async_read_set_state(zeros_noc);
                for (uint32_t t = 0; t < extent; ++t) {
                    if (tile_cls[t] != 0) {
                        partial_tile::zero_class_runs(base + t * tile_bytes, class_runs[tile_cls[t] - 1]);
                    }
                }
            }
        }
        {
            MaybeDeviceZoneScope("tr_barrier");
            noc_async_read_barrier();
        }
        const bool any_tails = tails.any && (partial & COL_PARTIAL) != 0;
        if (staged != 0 || any_tails) {
            MaybeDeviceZoneScope("tr_moves");  // staged segments' local moves + column tails, + barrier
            noc_async_read_set_state(zeros_noc);
            auto w = walk0;  // the same walk and placement replayed
            uint32_t stage_ptr = stage_left;
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t cls = tile_cls[t];
                const uint32_t rows = (cls & ROW_PARTIAL) ? valid_rows : transpose_window::TILE_DIM;
                const uint32_t r_end = rows < rows_end ? rows : rows_end;
                const uint32_t slot = base + t * tile_bytes;
                const bool col_partial = (cls & COL_PARTIAL) != 0;
                if (staged != 0) {
                    transpose_window::for_each_segment(
                        w.m,
                        w.row,
                        w.col / transpose_window::TILE_DIM,
                        0,
                        r_end,
                        H,
                        stc,
                        stpm,
                        [&](uint32_t tile, uint32_t srow, uint32_t r, uint32_t n) {
                            const uint32_t src_off = G::row_offset(srow);
                            const uint32_t dst = slot + G::row_offset(r);
                            if (direct(dst, src_off)) {
                                return;
                            }
                            const uint32_t a =
                                transpose_window::place(stage_ptr, src_off & (transpose_window::DRAM_ALIGN - 1));
                            const uint32_t n_bytes = n * G::face_row_bytes;
                            stage_ptr = a + n_bytes;
                            if (!col_partial) {
                                noc_async_read_with_state(a, dst, n_bytes);
                                noc_async_read_with_state(a + stage_half, dst + G::face_bytes, n_bytes);
                                return;
                            }
                            for (uint32_t i = 0; i < n; ++i) {  // valid bytes only
                                const uint32_t off = i * G::face_row_bytes;
                                noc_async_read_with_state(a + off, dst + off, col_left_bytes);
                                if (col_right_bytes != 0) {
                                    noc_async_read_with_state(
                                        a + stage_half + off, dst + G::face_bytes + off, col_right_bytes);
                                }
                            }
                        });
                    if (t + 1 < extent) {
                        w.step();
                    }
                }
                if (any_tails && col_partial) {
                    // the padding columns of this RISC's valid rows (direct reads carried source bytes there)
                    tails.zero(slot, r_end);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_src, block_tiles);
    }
}
