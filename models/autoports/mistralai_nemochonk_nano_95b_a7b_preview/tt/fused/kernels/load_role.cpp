// SPDX-License-Identifier: Apache-2.0
// LOAD role (resident.load_l1): copies DRAM interleaved pages into a raw L1 address of each core (residents placed
// in a resident.Shadow range, which no tensor upload reaches). Runs once at build time, not per step.
//
// NCRISC per-core args: n items, then per item: DRAM address, page bytes, pages, destination L1 address.
#include "fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t n = a.next();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t dram = a.next();
        const uint32_t page = a.next();
        const uint32_t pages = a.next();
        const uint32_t dst = a.next();
        const InterleavedAddrGen<true> gen = {.bank_base_address = dram, .page_size = page};
        for (uint32_t p = 0; p < pages; ++p) {
            noc_async_read(get_noc_addr(p, gen), dst + p * page, page);
        }
    }
    noc_async_read_barrier();
#endif
}
