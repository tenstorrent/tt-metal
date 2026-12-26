// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes convolution, reader (one q|k|v column tile t per core): the FIR inputs of the lanes' rows.  The lanes'
// three history rows first move on by the last pass's committed rows: lane u's row i becomes row count_u + i of [its
// history | its rows of the last pass's projection].  Then slot i (0 oldest .. 2) row u * rows + j is the lane's window
// row i + j: a history row for i + j < 3, else row u * rows + i + j - 3 of the projection; slot 3 is the projection
// itself. The moved history and this pass's projection tile go back to their persistent pages for the next pass.
// Compile-time args: 0 lanes, 1 rows, 2 column tiles per history lane, then TensorAccessorArgs projection, last
//   projection, history, tap 0..3, counts.  Runtime args: those eight addresses, then t.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

namespace {
constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_HISTORY = 3, CB_LAST = 4, CB_COUNTS = 5, CB_MOVED = 6;
constexpr uint32_t TILE = 2048, HALF = 32, FACE = 512, HISTORY = 3;

constexpr uint32_t half_row(uint32_t r, uint32_t half) { return (((r >> 4) << 1) + half) * FACE + (r & 15) * HALF; }

// Row `from` of the tile at `src` -> row `to` of the tile at `dst`, word stores.
FORCE_INLINE void copy_row(uint32_t dst, uint32_t to, uint32_t src, uint32_t from) {
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t* in = reinterpret_cast<const uint32_t*>(src + half_row(from, half));
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + half_row(to, half));
#pragma GCC unroll 8
        for (uint32_t w = 0; w < HALF / 4; ++w) {
            out[w] = in[w];
        }
    }
}
FORCE_INLINE void local(uint32_t dst, uint32_t src, uint32_t bytes) { noc_async_read(get_noc_addr(src), dst, bytes); }

// Rows shift .. 31 of the tile at `dst` <- rows 0 .. 31 - shift of the tile at `src` (NoC copies; the caller barriers).
FORCE_INLINE void shift_tile(uint32_t dst, uint32_t src, uint32_t shift) {
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t top = half * FACE, bottom = (2 + half) * FACE;
        local(dst + top + shift * HALF, src + top, (16 - shift) * HALF);
        local(dst + bottom, src + top + (16 - shift) * HALF, shift * HALF);
        local(dst + bottom + shift * HALF, src + bottom, (16 - shift) * HALF);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t lane_tiles = get_compile_time_arg_val(2);
    constexpr auto projection_args = TensorAccessorArgs<3>();
    constexpr auto last_args = TensorAccessorArgs<projection_args.next_compile_time_args_offset()>();
    constexpr auto history_args = TensorAccessorArgs<last_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    const auto projection = TensorAccessor(projection_args, get_arg_val<uint32_t>(0));
    const auto last = TensorAccessor(last_args, get_arg_val<uint32_t>(1));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(2));
    const auto tap0 = TensorAccessor(tap0_args, get_arg_val<uint32_t>(3));
    const auto tap1 = TensorAccessor(tap1_args, get_arg_val<uint32_t>(4));
    const auto tap2 = TensorAccessor(tap2_args, get_arg_val<uint32_t>(5));
    const auto tap3 = TensorAccessor(tap3_args, get_arg_val<uint32_t>(6));
    const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(7));
    const uint32_t t = get_arg_val<uint32_t>(8);

    cb_reserve_back(CB_P, 1);
    cb_reserve_back(CB_S, HISTORY);
    cb_reserve_back(CB_T, 4);
    const uint32_t p = get_write_ptr(CB_P), s = get_write_ptr(CB_S), taps = get_write_ptr(CB_T);
    const uint32_t old = get_write_ptr(CB_HISTORY), before = get_write_ptr(CB_LAST), moved = get_write_ptr(CB_MOVED);
    noc_async_read(projection.get_noc_addr(t), p, TILE);
    noc_async_read(last.get_noc_addr(t), before, TILE);
    for (uint32_t u = 0; u < lanes; ++u) {
        noc_async_read(history.get_noc_addr(u * lane_tiles + t), old + u * TILE, TILE);
    }
    noc_async_read(tap0.get_noc_addr(t), taps, TILE);
    noc_async_read(tap1.get_noc_addr(t), taps + TILE, TILE);
    noc_async_read(tap2.get_noc_addr(t), taps + 2 * TILE, TILE);
    noc_async_read(tap3.get_noc_addr(t), taps + 3 * TILE, TILE);
    noc_async_read(counts.get_noc_addr(0), get_write_ptr(CB_COUNTS), 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < HISTORY; ++i) {
        shift_tile(s + i * TILE, p, HISTORY - i);
    }
    // the moved history: row u * 3 + i of one tile
    const uint32_t* committed = reinterpret_cast<const uint32_t*>(get_write_ptr(CB_COUNTS));
    for (uint32_t u = 0; u < lanes; ++u) {
        for (uint32_t i = 0; i < HISTORY; ++i) {
            const uint32_t from = committed[u] + i;
            if (from < HISTORY) {
                copy_row(moved, u * HISTORY + i, old + u * TILE, from);
            } else {
                copy_row(moved, u * HISTORY + i, before, u * rows + from - HISTORY);
            }
        }
    }
    noc_async_read_barrier();  // the shifted tiles: the lanes' first rows overwrite them
    for (uint32_t i = 0; i < HISTORY; ++i) {
        for (uint32_t u = 0; u < lanes; ++u) {
            for (uint32_t j = 0; j < HISTORY - i && j < rows; ++j) {
                copy_row(s + i * TILE, u * rows + j, moved, u * HISTORY + i + j);
            }
        }
    }
    asm volatile("" ::: "memory");
    settle(moved + half_row(lanes * HISTORY - 1, 1) + HALF - 4);
    cb_push_back(CB_P, 1);
    cb_push_back(CB_S, HISTORY);
    cb_push_back(CB_T, 4);
    noc_async_write(p, last.get_noc_addr(t), TILE);
    for (uint32_t u = 0; u < lanes; ++u) {
        if (committed[u] == 0) {
            continue;
        }
        for (uint32_t i = 0; i < HISTORY; ++i) {
            for (uint32_t half = 0; half < 2; ++half) {
                noc_async_write(
                    moved + half_row(u * HISTORY + i, half),
                    history.get_noc_addr(u * lane_tiles + t, half_row(i, half)),
                    HALF);
            }
        }
    }
    noc_async_write_barrier();
}
