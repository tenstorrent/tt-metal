// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// AIHWE-8776: the TRISC instruction cache can store a stale bundle after a dropped write; CSR_CFG bit 18 turns it off.
// Each TRISC reports its CSR_CFG (CSR 0x7c0) to L1 word NUM_TRISC_CORES * neo + trisc of `scratch`, so a test can
// check that bit. With LOAD_REPLAY_AT_RUNTIME it first loads a replay buffer through the runtime-length
// load_replay_buf, which turns the cache off and used to turn it back on.

#include <cstdint>
#include "api/compute/common.h"
#include "ckernel.h"
#include "dev_mem_map.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t thread_idx =
        NUM_TRISC_CORES * ckernel::csr_read<ckernel::CSR::NEO_ID>() + ckernel::csr_read<ckernel::CSR::TRISC_ID>();
#ifdef LOAD_REPLAY_AT_RUNTIME
    volatile uint32_t replay_len = 4;
    ckernel::load_replay_buf(0, replay_len, false, 0, 0, [] {
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    });
#endif
    uint32_t csr_cfg;
    asm volatile("csrr %0, 0x7c0" : "=r"(csr_cfg));
    *reinterpret_cast<volatile uint32_t*>(
        get_arg(args::scratch) + MEM_L1_UNCACHED_BASE + thread_idx * sizeof(uint32_t)) = csr_cfg;
}
