// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t flag_addr = get_arg(args::flag_addr);
#ifdef ARCH_QUASAR
    // The sender's NoC write does not update this core's L1 cache, so poll the flag uncached.
    constexpr uint32_t flag_read_addr = flag_addr + MEM_L1_UNCACHED_BASE;
#else
    constexpr uint32_t flag_read_addr = flag_addr;
#endif
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_read_addr), 1);
}
