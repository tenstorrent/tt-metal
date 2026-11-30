// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The two chip-local programs of an iHC site of the prefill stack (tt/hy4/ihc_fused.py mix, post), reader. No
// fabric, no semaphore; one core range, every core a contiguous range of UNITS.
//
// x is the packed streams [T, n * C] fp32 TILE (n * ct tiles a tile row, ct = C / 32); G the site's coefficients
// spread over the columns, [T, K * 32] fp32 TILE (K = 2n tiles a tile row: tile q holds coefficient q of the 32
// rows in every column; kernels/ihc_bcast.cpp wrote it). A unit u is (tile row r = u / ct, tile column c = u % ct)
// of a stream; per unit this kernel pushes the n stream tiles (r, i, c), i < n, into cb_x and, for the write-back
// (HAS_H), the tile (r, c) of the sublayer's output h [T, C] bf16 into cb_h. At the first unit of a tile row it
// pushes the row's n coefficient tiles (r, col0 + i) into cb_coef. Reads only: this processor touches no word.
//
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page.
//
// compile-time args: [cb_x, cb_coef, cb_h, n, ct, col0, K, HAS_H]
// runtime args (per core): [first unit, end unit];  common runtime args: [x, G, h (0 without HAS_H)] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(2);
    constexpr uint32_t n = get_compile_time_arg_val(3);
    constexpr uint32_t ct = get_compile_time_arg_val(4);
    constexpr uint32_t col0 = get_compile_time_arg_val(5);
    constexpr uint32_t K = get_compile_time_arg_val(6);
    constexpr bool has_h = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t F32_TILE = 4096;
    constexpr uint32_t BF16_TILE = 2048;
    static_assert(col0 + n <= K);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    if (u0 >= u1) {
        return;  // (the compute kernel and the writer of this core take the same two arguments and return too)
    }
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(2);

    uint32_t r = u0 / ct;
    uint32_t c = u0 - r * ct;
    bool new_row = true;
    for (uint32_t u = u0; u < u1; ++u) {
        if (new_row) {
            cb_reserve_back(cb_coef, n);
            const uint32_t l1 = get_write_ptr(cb_coef);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t p = r * K + col0 + i;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(p % BANKS, g_addr + (p / BANKS) * F32_TILE),
                    l1 + i * F32_TILE,
                    F32_TILE);
            }
            noc_async_read_barrier();
            cb_push_back(cb_coef, n);
        }
        if constexpr (has_h) {
            cb_reserve_back(cb_h, 1);
            const uint32_t p = r * ct + c;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % BANKS, h_addr + (p / BANKS) * BF16_TILE),
                get_write_ptr(cb_h),
                BF16_TILE);
        }
        cb_reserve_back(cb_x, n);
        const uint32_t l1 = get_write_ptr(cb_x);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t p = (r * n + i) * ct + c;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % BANKS, x_addr + (p / BANKS) * F32_TILE),
                l1 + i * F32_TILE,
                F32_TILE);
        }
        noc_async_read_barrier();
        if constexpr (has_h) {
            cb_push_back(cb_h, 1);
        }
        cb_push_back(cb_x, n);
        new_row = ++c == ct;
        if (new_row) {
            c = 0;
            ++r;
        }
    }
}
