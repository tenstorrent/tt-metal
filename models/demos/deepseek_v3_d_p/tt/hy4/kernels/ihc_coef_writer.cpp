// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iHC site's coefficients behind the hidden-axis all-gather as ONE program (tt/hy4/ihc_fused.py coefficients),
// writer. Per tile row r of this core's range, in this order:
//   1. the compute kernel's r = rsqrt(..) tile arrives in cb_rsq (its values are in column 0); this processor fills
//      a tile with that column in every column (1,024 words stored: the software column broadcast of the stock
//      multiply's reader on Blackhole) and pushes it into cb_bc, which the compute kernel then multiplies with;
//   2. the tile of g arrives in cb_out and goes to page r of the output [T, 2n] fp32 TILE.
// cb_rsq: the compute kernel's pack -> this kernel; cb_bc: this kernel -> the compute kernel's unpack; cb_out: pack
// -> this kernel. A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page.
//
// compile-time args: [cb_rsq, cb_bc, cb_out];  runtime args (per core): [first tile row, end tile row];
// common runtime arg: [output address]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rsq = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t F32_TILE = 4096;
    constexpr uint32_t FACE = 256;  // words of a face of an fp32 tile: faces 0 | 1 over 2 | 3, each 16 x 16 row-major

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t r1 = get_arg_val<uint32_t>(1);
    if (r0 >= r1) {
        return;
    }
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    for (uint32_t r = r0; r < r1; ++r) {
        cb_wait_front(cb_rsq, 1);
        cb_reserve_back(cb_bc, 1);
        invalidate_l1_cache();  // (the packer wrote the tile; this processor read the same L1 a tile row ago)
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_rsq));
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_bc));
        for (uint32_t half = 0; half < 2; ++half) {  // rows 0 .. 15: face 0; rows 16 .. 31: face 2
            volatile tt_l1_ptr uint32_t* s = src + half * 2 * FACE;
            volatile tt_l1_ptr uint32_t* left = dst + half * 2 * FACE;
            for (uint32_t rr = 0; rr < 16; ++rr) {
                const uint32_t v = s[rr * 16];
                volatile tt_l1_ptr uint32_t* row = left + rr * 16;
#pragma GCC unroll 16
                for (uint32_t cc = 0; cc < 16; ++cc) {
                    row[cc] = v;
                }
            }
        }
        {
            // the right faces equal the left ones (every row holds one value): faces 1 and 3 as local L1 copies
            const uint32_t bc_l1 = get_write_ptr(cb_bc);
            constexpr uint32_t FACE_BYTES = FACE * 4;
            noc_async_write(bc_l1, get_noc_addr(bc_l1 + FACE_BYTES), FACE_BYTES);
            noc_async_write(bc_l1 + 2 * FACE_BYTES, get_noc_addr(bc_l1 + 3 * FACE_BYTES), FACE_BYTES);
            noc_async_write_barrier();  // (landed before the compute kernel may unpack the tile)
        }
        cb_push_back(cb_bc, 1);
        cb_pop_front(cb_rsq, 1);

        cb_wait_front(cb_out, 1);
        noc_async_write(
            get_read_ptr(cb_out),
            get_noc_addr_from_bank_id<true>(r % BANKS, out_addr + (r / BANKS) * F32_TILE),
            F32_TILE);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
