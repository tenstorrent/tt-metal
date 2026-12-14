// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_B1_LOOK16) The 16-row drafter context capture (dflash/verify.py _capture16, BRISC): n [16, 32] BF16 row
// tiles from this core's L1 (face f, row r at f 512 + r 32) -> two runs of [8, 32] tiles (face f, row r at f 256 + r 32),
// rows 0-7 to dst_a and rows 8-15 to dst_b, in this core's L1 (dst_dram = 0) or in DRAM bank 0 (dst_dram = 1).
//
// runtime args: [src_addr, dst_a_addr, dst_b_addr, n]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst_a = get_arg_val<uint32_t>(1);
    const uint32_t dst_b = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    constexpr uint32_t dst_dram = get_compile_time_arg_val(0);
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t base = (h ? dst_b : dst_a) + t * 512;
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t dst = base + f * 256;
                const uint64_t d = dst_dram ? get_noc_addr_from_bank_id<true>(0, dst) : get_noc_addr(dst);
                noc_async_write(src + t * 1024 + f * 512 + h * 256, d, 256);
            }
        }
    }
    noc_async_write_barrier();
}
