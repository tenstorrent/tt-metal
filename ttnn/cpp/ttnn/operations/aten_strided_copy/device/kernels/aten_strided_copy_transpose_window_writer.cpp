// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy writer, the transposed-window path (Perf 2; transpose_window_common.hpp), on BRISC / NoC1. Stores
// each transposed tile (cb_tile_block, from the transpose compute stage) at its transposed output page.
//
// vs. the op's row_gather writer it bypasses: no cb_gather_plan wait (the op's reader publishes an EMPTY plan for these
// views, and the writer used to wait for it), the first dst page straight from the per-core table in the common args
// (no work_split / walk_digits divisions on a one-tile core), the write addresses computed before it waits.
//
// split_row (compile-time arg 9) != 0: before storing, this RISC also assembles dst rows [split_row, 32) of each
// pre-transpose tile into cb_src_tiles (same segment mechanism as the reader, on NoC1, with its own staging half) and
// fills the class zero runs from MEM_ZEROS; after its read barrier it pushes one page of cb_sync, which the compute
// stage waits on together with the reader's cb_src_tiles push. Its DRAM reads go out first; the dst addressing runs
// under their latency. Only for cores of one block (host-checked): the slot addresses are the CB's first block.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "transpose_window_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::window_writer_ct;
constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
constexpr uint32_t R = get_compile_time_arg_val(ct::MAX_WALK_RANK);
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
constexpr uint32_t cb_src = get_compile_time_arg_val(ct::CB_SRC);
constexpr uint32_t split_row = get_compile_time_arg_val(ct::SPLIT_ROW);  // 0: no gather on this RISC
constexpr bool split = split_row != 0;
constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
constexpr uint32_t stage_half = get_compile_time_arg_val(ct::STAGE_HALF);
constexpr uint32_t cb_sync = get_compile_time_arg_val(ct::CB_SYNC);
constexpr uint32_t DST_CT = ct::COUNT;

using G = transpose_window::Geometry<tile_bytes>;
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
using A = transpose_window::Args<R, ClassRuns::WORDS>;
}  // namespace

void kernel_main() {
    constexpr auto dst_args = TensorAccessorArgs<DST_CT>();
    constexpr auto src_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const transpose_window::Start s = transpose_window::core_start<R, ClassRuns::WORDS>();
    if (s.count == 0) {
        return;  // an idle core of the whole-row core set
    }

    // ===== split: dst rows [split_row, 32) of every pre-transpose tile, issued first =====
    transpose_window::Walk<R, ClassRuns::WORDS, ROW_PARTIAL, COL_PARTIAL> walk;
    uint8_t tile_cls[block_tiles];
    uint32_t staged = 0;
    uint32_t partial = 0;
    uint32_t base = 0;
    uint32_t stage_left = 0;
    auto direct = [](uint32_t d, uint32_t src_off) {
        return ((d ^ src_off) & (transpose_window::DRAM_ALIGN - 1)) == 0;
    };
    if constexpr (split) {
        MaybeDeviceZoneScope("tw_gather_issue");  // the writer's rows: walk + direct / staged DRAM reads (issue only)
        walk.init(s);
        const uint32_t H = walk.H;
        const uint32_t stc = get_common_arg_val<uint32_t>(A::STC);
        const uint32_t stpm = get_common_arg_val<uint32_t>(A::STPM);
        uint32_t valid_rows = transpose_window::TILE_DIM;  // loaded only where a partial tile can occur
        uint32_t valid_cols = transpose_window::TILE_DIM;
        if (s.count > 1 || walk.cls != 0) {
            valid_rows = get_common_arg_val<uint32_t>(A::VALID_ROWS);
            valid_cols = get_common_arg_val<uint32_t>(A::VALID_COLS);
        }
        const uint32_t col_right_bytes =
            (valid_cols > transpose_window::FACE_DIM ? valid_cols - transpose_window::FACE_DIM : 0) * G::elem_bytes;
        const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(A::SRC_ADDR), tile_bytes);
        stage_left = get_write_ptr(cb_stage) + 2 * stage_half;  // after the reader's halves
        base = get_write_ptr(cb_src);                           // one block per core: the CB's first block
        const auto walk0 = walk;
        uint32_t stage_ptr = stage_left;
        for (uint32_t t = 0; t < s.count; ++t) {
            const uint32_t cls = walk.cls;
            const uint32_t rows = (cls & ROW_PARTIAL) ? valid_rows : transpose_window::TILE_DIM;
            tile_cls[t] = cls;
            partial |= cls;
            if (rows > split_row) {
                const bool read_right = (cls & COL_PARTIAL) == 0 || col_right_bytes != 0;
                const uint32_t slot = base + t * tile_bytes;
                uint32_t m = walk.m, row = walk.row;
                transpose_window::advance_rows(m, row, split_row, H);
                transpose_window::for_each_segment(
                    m,
                    row,
                    walk.col / transpose_window::TILE_DIM,
                    split_row,
                    rows,
                    H,
                    stc,
                    stpm,
                    [&](uint32_t tile, uint32_t srow, uint32_t r, uint32_t n) {
                        const uint32_t src_off = G::row_offset(srow);
                        const uint32_t d = slot + G::row_offset(r);
                        const uint64_t src_noc = src.get_noc_addr(tile, src_off);
                        const uint32_t n_bytes = n * G::face_row_bytes;
                        if (direct(d, src_off)) {
                            if (n == transpose_window::FACE_DIM && read_right) {
                                noc_async_read<G::face_pair_bytes>(src_noc, d, G::face_pair_bytes);
                            } else {
                                noc_async_read<G::face_bytes>(src_noc, d, n_bytes);
                                if (read_right) {
                                    noc_async_read<G::face_bytes>(src_noc + G::face_bytes, d + G::face_bytes, n_bytes);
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
            }
            if (t + 1 < s.count) {
                walk.step();
            }
        }
        walk = walk0;  // replayed by the staged moves
    }

    // ===== the store's addressing (under the gather's DRAM latency in split mode) =====
    uint32_t idx[R];
    uint32_t dst_page = s.entry[4];
    if (s.count > 1) {
        const tt_l1_ptr uint32_t* sp = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::SPLIT));
        work_split::walk_digits<R>(
            s.entry[5], reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::EXTENT)), sp[6], idx);
    }
    const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(A::DST_ADDR), tile_bytes);
    const tt_l1_ptr uint32_t* extent_arr = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::EXTENT));
    const tt_l1_ptr uint32_t* stride_arr =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::DST_STRIDE));
    uint64_t dst_noc[block_tiles];
    auto block_addresses = [&](uint32_t extent, bool more) {
        for (uint32_t t = 0; t < extent; ++t) {
            dst_noc[t] = dst.get_noc_addr(dst_page);
            if (t + 1 < extent || more) {
                for (uint32_t d = 0; d < R; ++d) {
                    dst_page += stride_arr[d];
                    if (++idx[d] < extent_arr[d]) {
                        break;
                    }
                    idx[d] = 0;
                    dst_page -= extent_arr[d] * stride_arr[d];
                }
            }
        }
    };
    const uint32_t num_blocks = (s.count + block_tiles - 1) / block_tiles;
    uint32_t left = s.count;
    uint32_t extent = left < block_tiles ? left : block_tiles;
    left -= extent;
    block_addresses(extent, left != 0);

    if constexpr (split) {
        // ===== split, continued: the class zero runs, barrier, staged moves + column tails, cb_sync =====
        MaybeDeviceZoneScope("tw_gather_land");
        const uint32_t H = walk.H;
        const uint32_t stc = get_common_arg_val<uint32_t>(A::STC);
        const uint32_t stpm = get_common_arg_val<uint32_t>(A::STPM);
        const uint32_t valid_rows = get_common_arg_val<uint32_t>(A::VALID_ROWS);
        const uint32_t valid_cols = get_common_arg_val<uint32_t>(A::VALID_COLS);
        const uint32_t col_left_bytes =
            (valid_cols < transpose_window::FACE_DIM ? valid_cols : transpose_window::FACE_DIM) * G::elem_bytes;
        const uint32_t col_right_bytes =
            (valid_cols > transpose_window::FACE_DIM ? valid_cols - transpose_window::FACE_DIM : 0) * G::elem_bytes;
        const tt_l1_ptr ClassRuns* class_runs =
            reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(A::CLASS));
        partial_tile::ColumnTails<tile_bytes> tails;
        tails.init(valid_cols);
        const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
        if (partial != 0) {
            noc_async_read_set_state(zeros_noc);
            for (uint32_t t = 0; t < s.count; ++t) {
                if (tile_cls[t] != 0) {
                    partial_tile::zero_class_runs(base + t * tile_bytes, class_runs[tile_cls[t] - 1]);
                }
            }
        }
        noc_async_read_barrier();
        const bool any_tails = tails.any && (partial & COL_PARTIAL) != 0;
        if (staged != 0 || any_tails) {
            noc_async_read_set_state(zeros_noc);
            uint32_t stage_ptr = stage_left;
            for (uint32_t t = 0; t < s.count; ++t) {
                const uint32_t cls = tile_cls[t];
                const uint32_t rows = (cls & ROW_PARTIAL) ? valid_rows : transpose_window::TILE_DIM;
                const uint32_t slot = base + t * tile_bytes;
                const bool col_partial = (cls & COL_PARTIAL) != 0;
                if (staged != 0 && rows > split_row) {
                    uint32_t m = walk.m, row = walk.row;
                    transpose_window::advance_rows(m, row, split_row, H);
                    transpose_window::for_each_segment(
                        m,
                        row,
                        walk.col / transpose_window::TILE_DIM,
                        split_row,
                        rows,
                        H,
                        stc,
                        stpm,
                        [&](uint32_t tile, uint32_t srow, uint32_t r, uint32_t n) {
                            const uint32_t src_off = G::row_offset(srow);
                            const uint32_t d = slot + G::row_offset(r);
                            if (direct(d, src_off)) {
                                return;
                            }
                            const uint32_t a =
                                transpose_window::place(stage_ptr, src_off & (transpose_window::DRAM_ALIGN - 1));
                            const uint32_t n_bytes = n * G::face_row_bytes;
                            stage_ptr = a + n_bytes;
                            if (!col_partial) {
                                noc_async_read_with_state(a, d, n_bytes);
                                noc_async_read_with_state(a + stage_half, d + G::face_bytes, n_bytes);
                                return;
                            }
                            for (uint32_t i = 0; i < n; ++i) {
                                const uint32_t off = i * G::face_row_bytes;
                                noc_async_read_with_state(a + off, d + off, col_left_bytes);
                                if (col_right_bytes != 0) {
                                    noc_async_read_with_state(
                                        a + stage_half + off, d + G::face_bytes + off, col_right_bytes);
                                }
                            }
                        });
                }
                if (t + 1 < s.count && staged != 0) {
                    walk.step();
                }
                if (any_tails && col_partial) {
                    for (uint32_t r = split_row; r < rows; ++r) {
                        const uint32_t d = slot + tails.in_row_offset + G::row_offset(r);
                        noc_async_read_with_state(
                            MEM_ZEROS_BASE + (d & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), d, tails.bytes);
                    }
                }
            }
            noc_async_read_barrier();
        }
        cb_reserve_back(cb_sync, 1);
        cb_push_back(cb_sync, 1);
    }

    // ===== store: each transposed tile at its page (pre tile (i, j) -> output tile (j, i)) =====
    for (uint32_t b = 0; b < num_blocks; ++b) {
        if (b != 0) {
            extent = left < block_tiles ? left : block_tiles;
            left -= extent;
            block_addresses(extent, left != 0);
        }
        {
            MaybeDeviceZoneScope("tw_wait");  // starved: the transpose has not pushed the block
            cb_wait_front(cb_out, block_tiles);
        }
        const uint32_t block_base = get_read_ptr(cb_out);
        {
            MaybeDeviceZoneScope("tw_issue");
            for (uint32_t t = 0; t < extent; ++t) {
                noc_async_write<tile_bytes>(block_base + t * tile_bytes, dst_noc[t], tile_bytes);
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, block_tiles);
    }
    {
        MaybeDeviceZoneScope("tw_barrier");
        noc_async_write_barrier();
    }
}
