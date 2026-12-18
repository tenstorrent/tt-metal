// SPDX-License-Identifier: Apache-2.0
// SEND stage (data-movement RISC): optionally wait a semaphore, then copy a local L1 region to destinations
// (fused_common.hpp Dest) and signal them.  Used by feeders, the hub's activation multicast and test harnesses.
// Runtime args at the cursor: wait semaphore (resolve_sem, NO_SEM = none), wait count, source L1 address, number of
// row tiles RT, bytes per row tile, num_dests, DEST_WORDS per destination (first/count ignored: whole buffer).
#pragma once
#include "fused_common.hpp"

namespace ncf {
#if NC_DM
FORCE_INLINE void send_stage(ArgCursor& c, Tracer& tr, uint32_t ev) {
    const uint32_t wsem = c.next();
    const uint32_t wcount = c.next();
    const uint32_t src = resolve_addr(c.next());
    const uint32_t rows = c.next();
    const uint32_t row_bytes = c.next();
    const uint32_t ndest = c.next();
    if (wsem != NO_SEM) {
        noc_semaphore_wait_min(sem_ptr(resolve_sem(wsem)), wcount);
    }
    tr.mark(ev);
    for (uint32_t d = 0; d < ndest; ++d) {
        Dest e;
        e.load(c);
        for (uint32_t r = 0; r < rows; ++r) {
            e.write(src + r * row_bytes, r * e.row_stride, row_bytes);
        }
        e.signal();
    }
    tr.mark(ev + 1);
}

// WAIT stage: wait until a semaphore reaches a count (a consumer with nothing else to do; keeps the program alive
// until its inputs landed). Args: semaphore, count.
FORCE_INLINE void wait_stage(ArgCursor& c, Tracer& tr, uint32_t ev) {
    const uint32_t wsem = c.next();
    const uint32_t wcount = c.next();
    noc_semaphore_wait_min(sem_ptr(resolve_sem(wsem)), wcount);
    tr.mark(ev);
}
#endif
}  // namespace ncf
