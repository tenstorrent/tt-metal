// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk writer, regime "tile_shift" (TILE input, a piece boundary inside a tile) — `store_shifted`.
//
// Walks the same output-tile blocks as g6_chunk_reader_shift.cpp (ShiftCursor + block_end):
//   shift == 0 : the staged source tile is the output tile; written straight from cb_direct.
//   shift != 0 : the staged pair (A = tile i0, B = tile i0 + 1 along the cut axis; already bf16
//                when compute converted it) is merged into a scratch tile by a local L1 copy:
//                output element (r, c) <- A/B element (r + s, c)  [axis H]  or  (r, c + s)  [axis W],
//                taken from B when the shifted index passes 31. The tile is 4 row-major 16x16
//                faces, so every copy is a contiguous run inside one face row (16 elements for H,
//                <= 16 for W). Elements that land past the piece end are tile padding.
// Scratch: a ring of n_scratch tiles, flushed before a slot is reused. One final write barrier.
//
// CT args:  [0] cb_direct [1] cb_src (pair CB, or the converted-pair CB) [2] cb_scratch
//           [3] outer [4] inner [5] A_d [6] S [7] P [8] lt_main [9] lt_last [10] block_tiles
//           [11] es (bytes per element of the shifted tiles) [12] axis (0 = H, 1 = W)
//           [13] n_scratch [14] all_pairs [15] windowed
//           [16..] TensorAccessorArgs of the shift-0 pieces (x dtype), then
//           TensorAccessorArgs of the shifted pieces (bfloat16 when converted; else identical)
// Common RT: [0..P-1] piece base addresses (windowed = 0)
// Per-core RT: [0] g_start [1] g_count; windowed (Refinement 2b, P above the common-arg budget):
//              [2] k0 [3..] addresses of the pieces k0..k1 this core's range touches

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_chunk_copy_util.hpp"
#include "g6_chunk_piece_addr.hpp"
#include "g6_chunk_shift_cursor.hpp"

namespace {

constexpr uint32_t elem_index(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15u) << 4) + (c & 15u);
}

template <uint32_t es, uint32_t axis>
void assemble(uint32_t dst, uint32_t tile_a, uint32_t tile_b, uint32_t s) {
    if constexpr (axis == 0) {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t sr = r + s;
            const uint32_t src = sr < 32 ? tile_a : tile_b;
            const uint32_t srr = sr & 31u;
            for (uint32_t c0 = 0; c0 < 32; c0 += 16) {
                g6_chunk::l1_copy(dst + elem_index(r, c0) * es, src + elem_index(srr, c0) * es, 16 * es);
            }
        }
    } else if constexpr (es == 2) {
        // Word-wise: output word j of row r holds elements (2j, 2j+1) = virtual source elements
        // (s+2j, s+2j+1) of the row [A f_lo | A f_hi | B f_lo | B f_hi] (4 face rows of 8 words).
        // The 17 source words a row needs are loaded first (plain loads, several in flight),
        // then 16 words are stored: as-is for even s, funnel-shifted by 16 bits for odd s.
        const uint32_t w_base = s >> 1;
        const uint32_t odd = s & 1u;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t f = (r >> 4) << 1;
            const uint32_t roff = (r & 15u) << 4;
            const uint32_t lo = (f * 256 + roff) * 2;
            const uint32_t hi = ((f + 1) * 256 + roff) * 2;
            const uint32_t* blk[4] = {
                reinterpret_cast<const uint32_t*>(tile_a + lo),
                reinterpret_cast<const uint32_t*>(tile_a + hi),
                reinterpret_cast<const uint32_t*>(tile_b + lo),
                reinterpret_cast<const uint32_t*>(tile_b + hi)};
            uint32_t v[17];
#pragma GCC unroll 17
            for (uint32_t j = 0; j < 17; ++j) {
                const uint32_t w = w_base + j;
                v[j] = (w < 32) ? blk[w >> 3][w & 7u] : 0;
            }
            auto* d_lo = reinterpret_cast<uint32_t*>(dst + lo);
            auto* d_hi = reinterpret_cast<uint32_t*>(dst + hi);
            if (odd) {
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    d_lo[j] = (v[j] >> 16) | (v[j + 1] << 16);
                    d_hi[j] = (v[j + 8] >> 16) | (v[j + 9] << 16);
                }
            } else {
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    d_lo[j] = v[j];
                    d_hi[j] = v[j + 8];
                }
            }
        }
        g6_chunk::copy_fence();
    } else {
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t c = 0;
            while (c < 32) {
                const uint32_t sc = c + s;
                const uint32_t src = sc < 32 ? tile_a : tile_b;
                const uint32_t scc = sc & 31u;
                const uint32_t n_dst = 16 - (c & 15u);
                const uint32_t n_src = 16 - (scc & 15u);
                const uint32_t n = n_dst < n_src ? n_dst : n_src;
                g6_chunk::l1_copy(dst + elem_index(r, c) * es, src + elem_index(r, scc) * es, n * es);
                c += n;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_direct = get_compile_time_arg_val(0);
    constexpr uint32_t cb_src = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(2);
    constexpr uint32_t outer = get_compile_time_arg_val(3);
    constexpr uint32_t inner = get_compile_time_arg_val(4);
    constexpr uint32_t A_d = get_compile_time_arg_val(5);
    constexpr uint32_t S = get_compile_time_arg_val(6);
    constexpr uint32_t P = get_compile_time_arg_val(7);
    constexpr uint32_t lt_main = get_compile_time_arg_val(8);
    constexpr uint32_t lt_last = get_compile_time_arg_val(9);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t es = get_compile_time_arg_val(11);
    constexpr uint32_t axis = get_compile_time_arg_val(12);
    constexpr uint32_t n_scratch = get_compile_time_arg_val(13);
    constexpr bool all_pairs = get_compile_time_arg_val(14) != 0;
    constexpr bool windowed = get_compile_time_arg_val(15) != 0;
    constexpr auto direct_args = TensorAccessorArgs<16>();
    constexpr auto shift_args = TensorAccessorArgs<direct_args.next_compile_time_args_offset()>();

    const uint32_t g_start = get_arg_val<uint32_t>(0);
    const uint32_t g_count = get_arg_val<uint32_t>(1);
    const g6_chunk::PieceAddr<windowed, 3> piece_addr;

    const uint32_t direct_page = get_tile_size(cb_direct);
    const uint32_t shift_page = get_tile_size(cb_src);
    const uint32_t scratch_base = get_write_ptr(cb_scratch);
    uint32_t scratch_slot = 0;

    g6_chunk::ShiftCursor<outer, inner, A_d, S, P, lt_main, lt_last, all_pairs> cur;
    const uint32_t g_end = g_start + g_count;
    uint32_t g = g_start;
    while (g < g_end) {
        cur.decode(g);
        const uint32_t g1 = cur.block_end(g, g_end, block_tiles);
        if (!cur.pair) {
            cb_wait_front(cb_direct, block_tiles);
            uint32_t l1 = get_read_ptr(cb_direct);
            for (; g < g1; ++g, l1 += direct_page) {
                cur.decode(g);
                const auto acc = TensorAccessor(direct_args, piece_addr(cur.k), direct_page);
                noc_async_write_page(cur.q, acc, l1);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_direct, block_tiles);
        } else {
            cb_wait_front(cb_src, 2 * block_tiles);
            uint32_t l1 = get_read_ptr(cb_src);
            for (; g < g1; ++g, l1 += 2 * shift_page) {
                cur.decode(g);
                if (scratch_slot == n_scratch) {
                    noc_async_writes_flushed();
                    scratch_slot = 0;
                }
                const uint32_t dst = scratch_base + scratch_slot * shift_page;
                ++scratch_slot;
                assemble<es, axis>(dst, l1, l1 + shift_page, cur.shift);
                const auto acc = TensorAccessor(shift_args, piece_addr(cur.k), shift_page);
                noc_async_write_page(cur.q, acc, dst);
            }
            cb_pop_front(cb_src, 2 * block_tiles);
        }
    }
    noc_async_write_barrier();
}
