// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows shared core j, reader (NCRISC): the shared expert's gate column j, up column 5 + j and scalar column 10
// (80 BF8 K tiles each), then K tile j of its 80 down columns in the compute's down order. Common runtime args: 0
// shared gate/up/scalar, 1 shared down addresses.
#include "expert_rows.h"

void kernel_main() {
    const uint32_t j = get_absolute_logical_x();
    if constexpr (!staged) {
        noc_semaphore_wait_min(flag(SEM_SHARED), 1);  // the router's weights are in: DRAM is free until the record
    }
    cb_reserve_back(CB_WS, 3 * K_TILES);
    const uint32_t ws = get_write_ptr(CB_WS);
    constexpr uint32_t run_bytes = RUN_TILES * TILE_BF8;
    for (uint32_t r = 0; r < 3 * K_QUARTERS; ++r) {
        const uint32_t part = r / K_QUARTERS, column = part == 2 ? 2 * INTER_TILES : part * INTER_TILES + j;
        const uint32_t q = K_QUARTERS * column + r % K_QUARTERS;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(q % BANKS, get_common_arg_val<uint32_t>(0) + q / BANKS * run_bytes),
            ws + r * run_bytes,
            run_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(CB_WS, 3 * K_TILES);
    cb_reserve_back(CB_WDS, OUT_TILES);
    for (uint32_t t = 0; t < OUT_TILES; ++t) {
        const uint32_t m = down_column(t);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(
                m % BANKS, get_common_arg_val<uint32_t>(1) + (m / BANKS * INTER_TILES + j) * TILE_BF8),
            get_write_ptr(CB_WDS) + t * TILE_BF8,
            TILE_BF8);
    }
    noc_async_read_barrier();
    cb_push_back(CB_WDS, OUT_TILES);
}
