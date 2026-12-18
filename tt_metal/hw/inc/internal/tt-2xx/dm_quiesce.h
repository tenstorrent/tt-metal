// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)

#include <cstdint>

#include "api/debug/waypoint.h"
#include "dev_mem_map.h"
#include "hostdev/dev_msgs.h"
#include "internal/firmware_common.h"
#include "internal/quiesce_common.h"
#include "internal/risc_attribs.h"
#include "internal/tt-2xx/quasar/noc_quiesce.h"

inline void init_quiesce_slot() {
    invalidate_l2_cache_range(MEM_QUIESCE_BASE, MEM_QUIESCE_SIZE);
    volatile tt_l1_ptr quiesce_msg_t* slot = quiesce_slot();
    slot->control = QUIESCE_CTRL_NONE;
    slot->status = QUIESCE_STATUS_RUNNING;
    asm volatile("fence" ::: "memory");
}

inline void signal_subordinate_dms_park(tt_l1_ptr subordinate_map_t* sub_sync) {
    for (int i = 1; i < NUM_DM_CORES; i++) {
        *((volatile uint8_t*)&(sub_sync->dm1) + i - 1) = RUN_SYNC_MSG_PARK;
    }
}

[[noreturn]] FORCE_INLINE void finish_quiesce_and_park_dm0() {
    noc_quiesce_hart_barrier();
    noc_quiesce_router_drain_delay();
    WAYPOINT("QD");
    asm volatile("fence" ::: "memory");
    quiesce_slot()->status = QUIESCE_STATUS_QUIESCED;
    asm volatile("fence" ::: "memory");
    while (true) {
        asm volatile("nop");
    }
}

[[noreturn]] FORCE_INLINE void quiesce_and_park_subordinate_dm(tt_l1_ptr subordinate_map_t* sub_sync, uint32_t hartid) {
    noc_quiesce_hart_barrier();
    *((volatile uint8_t*)&(sub_sync->dm1) + hartid - 1) = RUN_SYNC_MSG_DONE;
    asm volatile("fence" ::: "memory");
    while (true) {
        asm volatile("nop");
    }
}

#endif  // ARCH_QUASAR && COMPILE_FOR_DM
