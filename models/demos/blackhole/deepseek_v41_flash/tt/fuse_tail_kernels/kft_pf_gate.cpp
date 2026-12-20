// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_FZTAIL_PFGATE: the weight prefetch of the fused-tail call_post starts only once every expand reader has its own
// x rows. Without the gate the prefetch reads of the first cores fill the DRAM queues ahead of the x reads of the
// others (6.5 MB of prefetch against ~0.7 MB of x): their x lands up to ~20 us late and so does their expand. This core
// waits until all N expand readers have added 1 to GATE_SEM (after their x read barrier), then releases every
// prefetching core (expand readers and prefetch-only cores) through its REL_SEM. CT: N, GATE_SEM, REL_SEM, NREL. RT:
// NREL x (x, y) NOC coordinates.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t GATE_SEM = get_compile_time_arg_val(1);
    constexpr uint32_t REL_SEM = get_compile_time_arg_val(2);
    constexpr uint32_t NREL = get_compile_time_arg_val(3);
    DeviceZoneScopedN("PF_GATE");
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(GATE_SEM));
    noc_semaphore_wait_min(g, N);
    noc_semaphore_set(g, 0);
    const uint32_t rel = get_semaphore(REL_SEM);
    for (uint32_t i = 0; i < NREL; ++i) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(2 * i), get_arg_val<uint32_t>(2 * i + 1), rel), 1);
    }
    noc_async_atomic_barrier();
}
