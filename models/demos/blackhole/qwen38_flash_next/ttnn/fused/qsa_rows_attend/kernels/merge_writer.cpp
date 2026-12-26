// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend merge writer, columns 32 j ..: tells the hub this core runs the program, then sends each head's gated
// rows to the hub's stage as short tile head x DIM_TILES + j.
// Runtime args: 0 j, 1-2 hub NoC, 3 the hub's started count, 4 stage.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "attend.h"

using namespace attend;

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0), hub_x = get_arg_val<uint32_t>(1), hub_y = get_arg_val<uint32_t>(2);
    const uint32_t stage = get_arg_val<uint32_t>(4);
    fused_started::Started{get_arg_val<uint32_t>(3), 0}.raise(hub_x, hub_y);
    cb_wait_front(CB_GATED, 1);
    const uint32_t from = get_read_ptr(CB_GATED);
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t to = stage + (h * DIM_TILES + j) * S16 + f * (S16 / 2);
            noc_async_write(from + element(h * MAX_ROWS, f * 16) * 2, get_noc_addr(hub_x, hub_y, to), MAX_ROWS * 32);
        }
    }
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(SEM_GATED)), 1);
    noc_async_full_barrier();
    cb_pop_front(CB_GATED, 1);
}
