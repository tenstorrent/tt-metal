// SPDX-License-Identifier: Apache-2.0
// DRAM rate probe (tests/probe_dram.py): each core streams NB bursts of BURST bytes between L1 (CB 0 or 1, INFL
// bursts) and its own DRAM bank k, region [base + off, + NB * BURST). write = 1: L1 -> DRAM (non-posted or posted),
// flushed every INFL bursts (then the L1 slots are reused, as a producer's buffer would be); write = 0: reads,
// barrier every INFL bursts. Common args: base (bank-local address of the DRAM buffer). Per-core args: k, off.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t BURST = get_named_compile_time_arg_val("burst");
    constexpr uint32_t NB = get_named_compile_time_arg_val("nbursts");
    constexpr uint32_t INFL = get_named_compile_time_arg_val("inflight");
    constexpr bool WR = get_named_compile_time_arg_val("write") == 1;
    constexpr bool POSTED = get_named_compile_time_arg_val("posted") == 1;
    constexpr uint32_t CB = get_named_compile_time_arg_val("cb");
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t off = get_arg_val<uint32_t>(1);
    const uint32_t l1 = get_write_ptr(CB);
    for (uint32_t i = 0; i < NB; ++i) {
        const uint64_t a = get_noc_addr_from_bank_id<true>(k, base + off + i * BURST);
        const uint32_t src = l1 + (i % INFL) * BURST;
        if constexpr (WR) {
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, POSTED>(src, a, BURST);
            if ((i + 1) % INFL == 0) {
                if constexpr (POSTED) {
                    noc_async_posted_writes_flushed();
                } else {
                    noc_async_writes_flushed();
                }
            }
        } else {
            noc_async_read(a, src, BURST);
            if ((i + 1) % INFL == 0) {
                noc_async_read_barrier();
            }
        }
    }
    if constexpr (WR) {
        if constexpr (POSTED) {
            noc_async_posted_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
    } else {
        noc_async_read_barrier();
    }
}
