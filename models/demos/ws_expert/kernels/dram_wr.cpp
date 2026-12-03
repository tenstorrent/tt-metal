// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// DRAM write bandwidth microbench: each core writes NPAGES pages of PB bytes from one L1 buffer into an interleaved
// DRAM buffer (page = PB), pages core, core + NCORES, ... (the banks round-robin), at most INFLIGHT writes
// outstanding (posted with POSTED). READ: read the pages instead. Stamps: [0] start, [1] end (wall clock).
// CT: 0 NPAGES, 1 PB, 2 src (L1), 3 DRAM base, 4 NCORES, 5 POSTED, 6 READ, 7 stamps (L1)
// RT: 0 core index
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NPAGES = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr uint32_t src = get_compile_time_arg_val(2);
    constexpr uint32_t dram_base = get_compile_time_arg_val(3);
    constexpr uint32_t NCORES = get_compile_time_arg_val(4);
    constexpr bool POSTED = get_compile_time_arg_val(5);
    constexpr bool READ = get_compile_time_arg_val(6);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_compile_time_arg_val(7));
    const uint32_t me = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> dram{.bank_base_address = dram_base, .page_size = PB};
    const uint32_t t0 = wall();
    for (uint32_t i = 0; i < NPAGES; ++i) {
        const uint64_t a = get_noc_addr(me + i * NCORES, dram);
        if constexpr (READ) {
            noc_async_read(a, src, PB);
        } else {
            noc_async_write<PB, true, POSTED>(src, a, PB);
        }
    }
    if constexpr (READ) {
        noc_async_read_barrier();
    } else if constexpr (POSTED) {
        noc_async_posted_writes_flushed();
    } else {
        noc_async_write_barrier();
    }
    const uint32_t t1 = wall();
    st[0] = t0;
    st[1] = t1;
}
