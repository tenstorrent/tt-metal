// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul ICACHE (DESIGN.md 2.58): a kernel-scoped instruction-cache prefetcher, for an experiment only. Off by
// default: nothing here compiles unless AMM_IC_PREFETCH is defined (the value to write, e.g. 0x9F; it is never set by the
// host; an A / B arm defines it in its own kernel dir). It is a device configuration change: run it only with the user's
// approval.
// RISC_PREFETCH_CTRL (Tensix backend config word 208: Enable_Trisc bits 0-2, Enable_Brisc 3, Enable_NocRisc 4,
// Max_Req_Count 5-12) is one register per core for its five RISCs; it resets to 0 and Blackhole's firmware never writes
// it (tt-metal enables it on Wormhole only, at BRISC boot). RISCV B writes it at its kernel's entry and writes 0 back at
// its exit (the scope's destructor, early returns included); RISCV NC cannot reach the backend configuration. Prefetches
// only read L1 and change timing (tt-isa-documentation InstructionCache.md); the firmware invalidates every I$ after
// the next launch's kernels are loaded.
#pragma once
#if defined(AMM_IC_PREFETCH) && defined(COMPILE_FOR_BRISC)
#include <stdint.h>
#include "tensix.h"
struct AmmIcPrefetchScope {
    AmmIcPrefetchScope() {
        reinterpret_cast<volatile uint32_t*>(TENSIX_CFG_BASE)[RISC_PREFETCH_CTRL_Enable_Trisc_ADDR32] = AMM_IC_PREFETCH;
    }
    ~AmmIcPrefetchScope() { reinterpret_cast<volatile uint32_t*>(TENSIX_CFG_BASE)[RISC_PREFETCH_CTRL_Enable_Trisc_ADDR32] = 0; }
};
#define AMM_IC_PREFETCH_SCOPE AmmIcPrefetchScope amm_icpf_scope_
#else
#define AMM_IC_PREFETCH_SCOPE
#endif
