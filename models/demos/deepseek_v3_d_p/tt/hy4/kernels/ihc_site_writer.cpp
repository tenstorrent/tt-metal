// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The two chip-local programs of an iHC site of the prefill stack (tt/hy4/ihc_fused.py), writer: per unit (tile row
// r = u / ct, tile column c = u % ct) the `m` tiles the compute kernel packed, to the tiles (r, j, c), j < m, of the
// output [T, m * C] TILE (page (r * m + j) * ct + c: bank page % 8 at (page / 8) * tile). m = 1: the mix's bf16
// output [T, C]; m = n: the new streams [T, n * C] fp32.
//
// compile-time args: [cb_out, tile_bytes, m, ct];  runtime args (per core): [first unit, end unit];
// common runtime arg: [output address]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t m = get_compile_time_arg_val(2);
    constexpr uint32_t ct = get_compile_time_arg_val(3);
    constexpr uint32_t BANKS = 8;
    static_assert(tile_bytes % 64 == 0);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    if (u0 >= u1) {
        return;
    }
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    uint32_t r = u0 / ct;
    uint32_t c = u0 - r * ct;
    for (uint32_t u = u0; u < u1; ++u) {
        cb_wait_front(cb_out, m);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t p = (r * m + j) * ct + c;
            noc_async_write(
                l1 + j * tile_bytes,
                get_noc_addr_from_bank_id<true>(p % BANKS, out_addr + (p / BANKS) * tile_bytes),
                tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, m);
        if (++c == ct) {
            c = 0;
            ++r;
        }
    }
}
