// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// One worker per rank. Adjacent records with no model program between
// them measure the additional dispatch and write cost in this trace.
void kernel_main() {
    const auto cycles = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const InterleavedAddrGen<true> records = {.bank_base_address = get_arg_val<uint32_t>(0), .page_size = 128};
    const auto ptr = get_write_ptr(0);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr)[0] = cycles;
    noc_async_write_page(get_arg_val<uint32_t>(1), records, ptr);
    noc_async_write_barrier();
}
