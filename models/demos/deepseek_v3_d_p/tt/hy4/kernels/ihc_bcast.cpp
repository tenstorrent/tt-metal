// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iHC site's coefficients spread over the columns, once a site (tt/hy4/ihc_fused.py broadcast): from g
// [T, K] fp32 TILE (one tile a tile row; K = 2n columns: pre | post) to G [T, K * 32] fp32 TILE, whose tile (r, q)
// holds g[32 r .. 32 r + 31, q] in every column: the full coefficient tiles the mix and the write-back multiply with.
// This is the software column broadcast ttnn's fp32 multiply and addcmul do on Blackhole in their readers (a tile
// filled from its first column), done once for the site instead of once a program: exact copies of the 32-bit words.
// One data-movement processor a core, no compute kernel, no fabric, no semaphore.
//
// A unit is (tile row r, column q): u = r * K + q; this core takes units [first, end). Per unit: g's tile r is read
// when the tile row changes; 1,024 words are stored; the tile is written to page r * K + q of G.
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page.
//
// compile-time args: [cb_scratch, K];  runtime args (per core): [first unit, end unit];
// common runtime args: [g, G] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t F32_TILE = 4096;
    constexpr uint32_t FACE = 256;  // words of a face of an fp32 tile: faces 0 | 1 over 2 | 3, each 16 x 16 row-major
    static_assert(K <= 16, "the coefficients are in the left faces of g's tile");

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    if (u0 >= u1) {
        return;
    }
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    // L1 scratch, 64-byte aligned: [g's tile of the row][the tile being filled]
    const uint32_t src_l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
    const uint32_t dst_l1 = src_l1 + F32_TILE;
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);

    uint32_t r = u0 / K;
    uint32_t q = u0 - r * K;
    bool new_row = true;
    for (uint32_t u = u0; u < u1; ++u) {
        if (new_row) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(r % BANKS, g_addr + (r / BANKS) * F32_TILE), src_l1, F32_TILE);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t half = 0; half < 2; ++half) {  // rows 0 .. 15: faces 0 | 1; rows 16 .. 31: faces 2 | 3
            volatile tt_l1_ptr uint32_t* s = src + half * 2 * FACE + q;
            volatile tt_l1_ptr uint32_t* left = dst + half * 2 * FACE;
            volatile tt_l1_ptr uint32_t* right = left + FACE;
            for (uint32_t rr = 0; rr < 16; ++rr) {
                const uint32_t v = s[rr * 16];
                for (uint32_t cc = 0; cc < 16; ++cc) {
                    left[rr * 16 + cc] = v;
                    right[rr * 16 + cc] = v;
                }
            }
        }
        const uint32_t p = r * K + q;
        noc_async_write(
            dst_l1, get_noc_addr_from_bank_id<true>(p % BANKS, out_addr + (p / BANKS) * F32_TILE), F32_TILE);
        noc_async_write_barrier();  // (the tile is refilled for the next unit)
        new_row = ++q == K;
        if (new_row) {
            q = 0;
            ++r;
        }
    }
}
