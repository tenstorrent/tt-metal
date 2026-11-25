// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dev_mem_map.h"

// Waits until the L1 word at the first runtime arg is nonzero, to keep a core busy until the host writes that word.
// The kernel leaves the word as it is: the host clears it to hold later launches.
void kernel_main() {
    uint32_t release_addr = get_arg_val<uint32_t>(0);
#ifdef ARCH_QUASAR
    volatile tt_l1_ptr uint32_t* release =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_addr + MEM_L1_UNCACHED_BASE);
#else
    volatile tt_l1_ptr uint32_t* release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_addr);
#endif
    noc_semaphore_wait_min(release, 1);
}
