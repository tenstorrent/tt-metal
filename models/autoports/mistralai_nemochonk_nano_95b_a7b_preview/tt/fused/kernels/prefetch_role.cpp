// SPDX-License-Identifier: Apache-2.0
// PREFETCH role (tt/fused/streamer.py PrefetchRole): on cores this program does not otherwise use, NCRISC loads the
// first blocks of the NEXT program's streamer stream from DRAM into that program's resident ring in this core's L1
// (the next program starts with them pushed: Streamers.pre). BRISC / TRISC: nothing.
// NCRISC per-core: delay (wall-clock cycles after start), gate_sem (NO_SEM: none), gate_count, nseg, then per
// segment: addr, bank, blocks, block_bytes, dst (as the streamer reader's prefetch section).
#include "fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
    ncf::ArgCursor a{0, false};
    const uint32_t delay = a.next();
    const uint32_t gate_sem = a.next();
    const uint32_t gate_count = a.next();
    tr.mark(0x1F0);
    if (delay) {
        const uint32_t t0 = ncf::wall_clock_lo();
        while (ncf::wall_clock_lo() - t0 < delay) {
        }
    }
    if (gate_sem != ncf::NO_SEM) {
        noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(gate_sem)), gate_count);
    }
    tr.mark(0x1F1);
    const uint32_t nseg = a.next();
    for (uint32_t s = 0; s < nseg; ++s) {
        uint32_t addr = a.next();
        const uint32_t bank = a.next();
        const uint32_t blocks = a.next();
        const uint32_t bbytes = a.next();
        uint32_t dst = a.next();
        const uint64_t base = get_noc_addr_from_bank_id<true>(bank, 0);
        noc_async_read_one_packet_set_state<true>(base, bbytes, 0);
        for (uint32_t b = 0; b < blocks; ++b) {
            noc_async_read_one_packet_with_state<true>(addr, dst);
            addr += bbytes;
            dst += bbytes;
        }
    }
    noc_async_read_barrier();
    tr.mark(0x1F2);
#endif
}
