// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/tt-2xx/quasar/noc_nonblocking_api.h"

#if defined(COMPILE_FOR_DM) && !defined(NOC_API_V1)
// Claims a zeroed word with a NoC CAS to this node's L1, where TRISC atomics on the same word also land, and returns
// whether this hart won.
inline bool watcher_assert_claim_at_l1(uint32_t claim_l1_addr) {
#if defined(NOC_ATT_ENABLED)
    const uint64_t claim_noc_addr = noc_v3_local_operand(claim_l1_addr);
#else
    const uint64_t claim_noc_addr = (static_cast<uint64_t>(noc_local_xy()) << NOC_ADDR_LOCAL_BITS) | claim_l1_addr;
#endif
    uint64_t hart;
    asm volatile("csrr %0, mhartid" : "=r"(hart));
    const uint32_t ret_slot = MEM_WATCHER_CAS_RET_BASE + static_cast<uint32_t>(hart) * 4;
    volatile uint32_t* ret = reinterpret_cast<volatile uint32_t*>(MEM_L1_UNCACHED_BASE + ret_slot);
    // Waits for this CAS's response rather than the outstanding count, which a stuck earlier transaction holds up.
    // The claim word never holds no_response.
    constexpr uint32_t no_response = 0xFFFFFFFF;
    *ret = no_response;
    // Reading the slot back makes the store land before the CAS's response can.
    (void)*ret;
    asm volatile("fence" ::: "memory");
    noc_fast_atomic_cas4(/*noc=*/0, claim_noc_addr, NOC_OVERLAY_WR_REQ_VC, /*cmp4=*/0, /*swap4=*/1, ret_slot);
    uint32_t old;
    while ((old = *ret) == no_response);
    noc_restore_default_atomic_ret_addr(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    return old == 0;
}
#endif
