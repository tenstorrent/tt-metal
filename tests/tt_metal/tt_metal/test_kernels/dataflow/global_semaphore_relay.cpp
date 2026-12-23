// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A ring of credits over GlobalSemaphores on one Quasar node. The same source is the data-movement kernel and the
// compute kernel. Each stage takes a credit from its input and posts it to its output, `iterations` times:
//   data-movement kernel:  global_sem::from -> global_sem::to
//   compute UNPACK thread: global_sem::from -> global_sem::mid
//   compute PACK thread:   global_sem::mid  -> global_sem::to
// The data-movement kernel (runtime args {report_addr, iterations}) first writes `iterations` to L1 at report_addr
// and posts global_sem::ready. Every compute thread (runtime arg {report_addr}) waits for `ready`, then reads the
// count from there.

#include <cstdint>

#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

// Compute has up() and down() on the UNPACK and PACK threads only.
#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_UNPACK) || defined(TRISC_PACK)
inline void relay(GlobalSemaphoreBindingToken from_token, GlobalSemaphoreBindingToken to_token, uint32_t iterations) {
    GlobalSemaphore from(from_token);
    GlobalSemaphore to(to_token);
    for (uint32_t i = 0; i < iterations; i++) {
        from.down(1);
        to.up(1);
    }
}
#endif

void kernel_main() {
    GlobalSemaphore ready(global_sem::ready);
    const uintptr_t report_addr = get_arg(args::report_addr);
#if defined(COMPILE_FOR_TRISC)
    ready.wait_min(1);
    [[maybe_unused]] const uint32_t iterations = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(report_addr);
#if defined(TRISC_UNPACK)
    relay(global_sem::from, global_sem::mid, iterations);
#elif defined(TRISC_PACK)
    relay(global_sem::mid, global_sem::to, iterations);
#endif
#else
    const uint32_t iterations = get_arg(args::iterations);
    // Past the data-movement cache, so the count is in L1 before the post.
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(report_addr + MEM_L1_UNCACHED_BASE) = iterations;
    ready.up(1);
    relay(global_sem::from, global_sem::to, iterations);
#endif
}
