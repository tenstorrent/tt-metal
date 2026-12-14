// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// DRAM read bandwidth microbench (the fold's routed-row reads): reader `me` of NREADERS reads pages me, me + NREADERS,
// ... of PB bytes from an interleaved DRAM buffer into one L1 buffer, at most INFLIGHT pages outstanding (transaction
// ids 1 .. INFLIGHT, one a page; 0: unbounded). BANK: reader `me` reads only bank me % NB's pages (NREADERS / NB
// readers a bank). Stamps at ST: [0] start, [1] end (wall clock).
// CT: 0 NPAGES, 1 PB, 2 dst (L1), 3 DRAM base, 4 NREADERS, 5 INFLIGHT, 6 ST (L1), 7 BANK, 8 NB
// RT: 0 reader index
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NPAGES = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr uint32_t dst = get_compile_time_arg_val(2);
    constexpr uint32_t dram_base = get_compile_time_arg_val(3);
    constexpr uint32_t NREADERS = get_compile_time_arg_val(4);
    constexpr uint32_t INFLIGHT = get_compile_time_arg_val(5);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_compile_time_arg_val(6));
    constexpr bool BANK = get_compile_time_arg_val(7) == 1;
    constexpr uint32_t NB = get_compile_time_arg_val(8);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> dram{.bank_base_address = dram_base, .page_size = PB};
    const uint32_t t0 = wall();
    for (uint32_t i = 0; i < NPAGES; ++i) {
        const uint32_t page = BANK ? me % NB + NB * (me / NB + (NREADERS / NB) * i) : me + i * NREADERS;
        const uint64_t a = get_noc_addr(page, dram);
        if constexpr (INFLIGHT > 0) {
            const uint32_t trid = 1 + i % INFLIGHT;
            if (i >= INFLIGHT) {
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                }
            }
            noc_async_read_set_trid(trid);
        }
        noc_async_read(a, dst, PB);
    }
    if constexpr (INFLIGHT > 0) {
        noc_async_read_set_trid(0);
    }
    noc_async_read_barrier();
    const uint32_t t1 = wall();
    st[0] = t0;
    st[1] = t1;
}
