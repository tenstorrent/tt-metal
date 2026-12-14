// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iHC site's coefficients spread over the columns, once a site (tt/hy4/ihc_fused.py broadcast): from g
// [T, K] fp32 TILE (one tile a tile row; K = 2n columns: pre | post) to G [T, K * 32] fp32 TILE, whose tile (r, q)
// holds g[32 r .. 32 r + 31, q] in every column: the full coefficient tiles the mix and the write-back multiply with.
// This is the software column broadcast ttnn's fp32 multiply and addcmul do on Blackhole in their readers (a tile
// filled from its first column), done once for the site instead of once a program: exact copies of the 32-bit words.
// No compute kernel, no fabric, no semaphore.
//
// The kernel runs twice a core, once on each data-movement processor: HALF 0 makes rows 0 .. 15 of every tile
// (faces 0 | 1), HALF 1 rows 16 .. 31 (faces 2 | 3). The two faces of a half are identical (each row holds one
// value), so a half fills ONE 1 KB face in L1 and writes it to both face positions of the DRAM page.
//
// A unit is (tile row r, column q): u = r * K + q; this core takes units [first, end). Per unit: face 2 * HALF of g's
// tile r is read when the tile row changes; 256 words are stored; the face is written twice into page r * K + q of G.
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page.
//
// compile-time args: [cb_scratch, K, HALF];  runtime args (per core): [first unit, end unit];
// common runtime args: [g, G] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t HALF = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t F32_TILE = 4096;
    constexpr uint32_t FACE_BYTES = 1024;  // a 16 x 16 fp32 face; faces 0 | 1 over 2 | 3, each row-major
    constexpr uint32_t HALF_OFFSET = HALF * 2 * FACE_BYTES;  // byte offset of this half's faces in a tile
    static_assert(K <= 16, "the coefficients are in the left faces of g's tile");
    static_assert(HALF < 2);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    if (u0 >= u1) {
        return;
    }
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    // L1 scratch, 64-byte aligned; this half's 2 KB: [g's face of the row][the face being filled]
    const uint32_t src_l1 = ((get_write_ptr(cb_scratch) + 63) & ~63u) + HALF * 2 * FACE_BYTES;
    const uint32_t dst_l1 = src_l1 + FACE_BYTES;
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);

    uint32_t r = u0 / K;
    uint32_t q = u0 - r * K;
    bool new_row = true;
    for (uint32_t u = u0; u < u1; ++u) {
        if (new_row) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(r % BANKS, g_addr + (r / BANKS) * F32_TILE + HALF_OFFSET),
                src_l1,
                FACE_BYTES);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        volatile tt_l1_ptr uint32_t* s = src + q;
        for (uint32_t rr = 0; rr < 16; ++rr) {
            const uint32_t v = s[rr * 16];
            volatile tt_l1_ptr uint32_t* row = dst + rr * 16;
#pragma GCC unroll 16
            for (uint32_t cc = 0; cc < 16; ++cc) {
                row[cc] = v;
            }
        }
        const uint32_t p = r * K + q;
        const uint32_t page = out_addr + (p / BANKS) * F32_TILE + HALF_OFFSET;
        noc_async_write(dst_l1, get_noc_addr_from_bank_id<true>(p % BANKS, page), FACE_BYTES);
        noc_async_write(dst_l1, get_noc_addr_from_bank_id<true>(p % BANKS, page + FACE_BYTES), FACE_BYTES);
        noc_async_write_barrier();  // (the face is refilled for the next unit)
        new_row = ++q == K;
        if (new_row) {
            q = 0;
            ++r;
        }
    }
}
