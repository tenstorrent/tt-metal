// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows, a core without a part in it: reads the next program's weight ahead (expert_rows.h EXPERT_AHEAD).
// Common runtime args: 0 started (rectangle) count, 1-2 the leader's NoC (x, y).  Runtime args: 0-2 the region, bank
// and address in the bank.
#include "expert_rows.h"

void kernel_main() {
    noc_semaphore_inc(core_addr(1, 0, get_common_arg_val<uint32_t>(0)), 1);  // this core runs the program
    start_ahead(0);
    read_ahead(0);
    noc_async_atomic_barrier();
}
