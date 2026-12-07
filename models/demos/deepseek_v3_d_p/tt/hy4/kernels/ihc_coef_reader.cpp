// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iHC site's coefficients behind the hidden-axis all-gather as ONE program (tt/hy4/ihc_fused.py coefficients),
// reader. No fabric, no semaphore; one tile row of the site a unit, at most a few units a core.
//
// gathered is [1, tp, T, 2n + 1] fp32 TILE: per hidden-axis chip i the tile (i, r) at page i * R + r (R = T / 32)
// holds that chip's partial mixes in columns [0, 2n) and its partial sum of squares in column 2n. Per unit r this
// kernel pushes the tp tiles (i, r) into cb_parts and tp tiles into cb_ss that hold the same tiles' column 2n in
// their column 0 (32 words each copied by this processor): the sum of squares where the compute kernel's column
// broadcast takes it from. Before the first unit it pushes the site's constant tiles (cb_const, one read).
//
// compile-time args: [cb_parts, cb_ss, cb_const, tp, R, ss column, constant tiles]
// runtime args (per core): [first tile row, end tile row];  common runtime args: [gathered, constants] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_parts = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ss = get_compile_time_arg_val(1);
    constexpr uint32_t cb_const = get_compile_time_arg_val(2);
    constexpr uint32_t tp = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);
    constexpr uint32_t ss_col = get_compile_time_arg_val(5);
    constexpr uint32_t n_const = get_compile_time_arg_val(6);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t F32_TILE = 4096;
    constexpr uint32_t FACE = 256;  // words of a face of an fp32 tile: faces 0 | 1 over 2 | 3, each 16 x 16 row-major
    static_assert(ss_col < 16, "the sum of squares is in the left faces of a gathered tile");

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t r1 = get_arg_val<uint32_t>(1);
    if (r0 >= r1) {
        return;  // (the compute kernel and the writer of this core take the same two arguments and return too)
    }
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);

    cb_reserve_back(cb_const, n_const);
    {
        const uint32_t l1 = get_write_ptr(cb_const);
        for (uint32_t q = 0; q < n_const; ++q) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(q % BANKS, c_addr + (q / BANKS) * F32_TILE),
                l1 + q * F32_TILE,
                F32_TILE);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_const, n_const);

    for (uint32_t r = r0; r < r1; ++r) {
        cb_reserve_back(cb_parts, tp);
        const uint32_t l1 = get_write_ptr(cb_parts);
        for (uint32_t i = 0; i < tp; ++i) {
            const uint32_t p = i * R + r;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % BANKS, g_addr + (p / BANKS) * F32_TILE),
                l1 + i * F32_TILE,
                F32_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(cb_ss, tp);
        volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ss));
        for (uint32_t i = 0; i < tp; ++i) {
            volatile tt_l1_ptr uint32_t* s = in + i * 4 * FACE;
            volatile tt_l1_ptr uint32_t* t = out + i * 4 * FACE;
            for (uint32_t rr = 0; rr < 16; ++rr) {
                t[rr * 16] = s[rr * 16 + ss_col];                        // rows 0 .. 15: face 0
                t[2 * FACE + rr * 16] = s[2 * FACE + rr * 16 + ss_col];  // rows 16 .. 31: face 2
            }
        }
        cb_push_back(cb_parts, tp);
        cb_push_back(cb_ss, tp);
    }
}
