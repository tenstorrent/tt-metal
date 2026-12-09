// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort dense_row reader (Perf 2, short_lines_split): ONE core per line, no exchange. A short last-dim line
// (<= 2048 elements = 64 source tiles) fits one dense slab of 2 tiles, so a core sorts it whole as long_line_sort's
// phase A does and the result IS the output: long_line_sort with a group of 1 minus the sample sort, the splitter /
// count exchange, the bucket pulls and phase C's second sort. The host routes a short line here when the one-core-per-
// unit regime (resident_sort / topk_via_sort) would leave most of the grid idle (aten_sort_program_descriptor.py
// route_short_lines: measured per-round costs). Measured (perf_experiments/short_lines_split, p150b): golden
// sort_one_row (1, 2048) 922 -> 33 us, sort_2048 (64, 2048) 922 -> 38 us, topk_large_k (4, 2048) k 1000 870 -> 31 us.
// Per round (one line, lines first_line + i line_stride): the line's valid row (row r of each of its source tiles),
// packed densely into cb_x_tiles exactly as aten_sort_long_reader.cpp's phase-A load (split reads: half 0 here on NoC
// 0, half 1 by the writer's RISC on NoC 1; bfloat16 widened here), then the writer's geometry page (cb_wctrl, the long
// writer's layout: line, owned ranks [0, round_up(n, 32)), no lead / tail, block tiles T_A). The last round's indices
// rows are written here (NoC 0) while the writer's RISC writes the values rows (NoC 1). Helper bypass: none new — the
// dense valid-row reads are the op's own aten_sort_dataflow_common.h helpers.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"

#include "aten_sort_args.hpp"
#include "aten_sort_common.h"
#include "aten_sort_dataflow_common.h"
#include "aten_sort_perf_zones.h"

namespace {
constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(0);
constexpr uint32_t LINE_N = get_compile_time_arg_val(1);
constexpr uint32_t MATRIX_ROWS = get_compile_time_arg_val(2);
constexpr uint32_t MATRIX_TILE_ROWS = get_compile_time_arg_val(3);
constexpr uint32_t T_A = get_compile_time_arg_val(4);  // dense tiles of the line (one slab)
constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(5);
constexpr uint32_t cb_wctrl = get_compile_time_arg_val(6);
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(7);
constexpr bool SPLIT_READS = get_compile_time_arg_val(8) != 0;
constexpr uint32_t cb_half_go = get_compile_time_arg_val(9);
constexpr uint32_t cb_half_done = get_compile_time_arg_val(10);
// the last round's indices rows written here (NoC 0) while the writer's RISC writes the values rows (NoC 1) — the long
// writer's INDEX_ROWS hand-off (cb_wtask: TASK_INDEX_ROWS; one cb_wtask_done page back). Served after every
// load, so no load waits on it.
constexpr bool INDEX_ROWS = get_compile_time_arg_val(11) != 0;
constexpr uint32_t cb_wtask = get_compile_time_arg_val(12);
constexpr uint32_t cb_wtask_done = get_compile_time_arg_val(13);
constexpr auto x_args = TensorAccessorArgs<aten_sort_args::dense_reader_ct::COUNT>();
constexpr auto indices_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr uint32_t X_ELEM_BYTES = aten_sort::value_bytes(VALUE_KIND);
constexpr uint32_t X_TILE_BYTES = aten_sort::TILE_DIM * aten_sort::TILE_DIM * X_ELEM_BYTES;
static_assert(T_A == 2, "dense_row: the whole line in one slab");

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
inline void stores_landed(uint32_t addr) { (void)ckernel::load_blocking(words(addr)); }
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(aten_sort_args::dense_reader_common::X_ADDR);
    const uint32_t rounds = get_arg_val<uint32_t>(aten_sort_args::dense_reader_rt::ROUNDS);
    const uint32_t first_line = get_arg_val<uint32_t>(aten_sort_args::dense_reader_rt::FIRST_LINE);
    const uint32_t line_stride = get_common_arg_val<uint32_t>(aten_sort_args::dense_reader_common::LINE_STRIDE);
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(aten_sort_args::dense_reader_common::INDICES_ADDR);
    constexpr uint32_t t0 = 0;
    constexpr uint32_t t1 = TENSOR_LINE_TILES;
    const auto x_acc = TensorAccessor(x_args, x_addr, X_TILE_BYTES);

    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t line = first_line + round * line_stride;
        const uint32_t matrix = line / MATRIX_ROWS;
        const uint32_t h = line % MATRIX_ROWS;
        const uint32_t g = matrix * MATRIX_TILE_ROWS + h / aten_sort::TILE_DIM;
        const uint32_t r = h % aten_sort::TILE_DIM;
        const uint32_t row_first_page = g * TENSOR_LINE_TILES;
        const uint32_t src_row_off = aten_sort::tile_byte_offset<X_ELEM_BYTES>(r, 0);
        {
            MaybeDeviceZoneScope("R-load");
            for (uint32_t s = 0; s < T_A / 2; ++s) {
                const uint32_t first = t0 + 2 * aten_sort::TILE_DIM * s;
                if constexpr (SPLIT_READS) {
                    constexpr uint32_t DENSE_TILES = 2;
                    cb_reserve_back(cb_x_tiles, DENSE_TILES);
                    const uint32_t slab_l1 = get_write_ptr(cb_x_tiles);
                    cb_reserve_back(cb_half_go, 1);
                    words(get_write_ptr(cb_half_go))[0] = slab_l1;
                    stores_landed(get_write_ptr(cb_half_go));
                    cb_push_back(cb_half_go, 1);
                    aten_sort::read_half_slab_by_tile<X_ELEM_BYTES>(
                        x_acc, slab_l1, row_first_page, src_row_off, first, t1, 0, [&](uint32_t u) {
                            cb_wait_front(cb_half_done, 1);
                            cb_pop_front(cb_half_done, 1);
                            if constexpr (X_ELEM_BYTES == 2) {
                                aten_sort::widen_dense_rows(slab_l1, src_row_off, first, t1, u, u + 1);
                            }
                            cb_push_back(cb_x_tiles, 1);
                        });
                } else {
                    aten_sort::load_dense_slab<X_ELEM_BYTES>(x_acc, cb_x_tiles, row_first_page, src_row_off, first, t1);
                }
            }
        }
        cb_reserve_back(cb_wctrl, 1);
        volatile tt_l1_ptr uint32_t* info = words(get_write_ptr(cb_wctrl));
        info[0] = line;
        info[1] = 0;                                                                // F_b
        info[2] = (LINE_N + aten_sort::TILE_DIM - 1) & ~(aten_sort::TILE_DIM - 1);  // owned_end
        info[3] = 0;                                                                // lead
        info[4] = 0;                                                                // tail
        info[5] = T_A;                                                              // block tiles
        stores_landed(get_write_ptr(cb_wctrl) + 5 * sizeof(uint32_t));
        cb_push_back(cb_wctrl, 1);
    }
    if (INDEX_ROWS && rounds > 0) {
        const auto indices_acc = TensorAccessor(indices_args, indices_addr, 4096);
        cb_wait_front(cb_wtask, 1);
        volatile tt_l1_ptr uint32_t* task = words(get_read_ptr(cb_wtask));
        aten_sort::write_chunk_rows(indices_acc, task[1], task[2], task[3], task[4], task[5]);
        noc_async_write_barrier();
        cb_pop_front(cb_wtask, 1);
        cb_reserve_back(cb_wtask_done, 1);
        cb_push_back(cb_wtask_done, 1);
    }
}
