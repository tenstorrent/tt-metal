// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl's exchange between four devices on a line or a ring: BRISC sends forward, NCRISC backward. The rows of a
// tile are its first 1 KB (faces 0 and 1), so a packet is a run of whole half tiles.
//
// Landing without a barrier: a core's persistent landing buffer has two halves of four slots (one per rank), each half
// with its own arrival count. Call n of either collective (counted per core, never reset) lands in half n & 1 and waits
// until that half's count is packets x (n / 2 + 1): both bring one packet per peer. A device sends call n + 2 only
// after its call n + 1 ended, which needed this device's call n + 1 packets, which leave after call n ended here: a
// half is free when it is written again.
#pragma once

#include "../../gr_fold/kernels/transport_phase.h"
#include "groups.h"

constexpr uint32_t sem_ready = 0, sem_done = 1;
constexpr uint32_t half_bytes = 1024;
constexpr uint32_t slot_bytes = LANE_SLOT_BYTES;  // a group's tiles, or a packet of another program's (qsa_lanes)

// Rank `rank`'s slot of call `call` on a landing core (one address on every core and device).
FORCE_INLINE uint32_t landing_slot(uint32_t landing, uint32_t call, uint32_t rank) {
    return landing + ((call & 1) * devices + rank) * slot_bytes;
}

struct Counters {
    uint32_t arrivals[2];
    uint32_t calls;

    FORCE_INLINE void load(uint32_t first_arg) {
        arrivals[0] = get_arg_val<uint32_t>(first_arg);
        arrivals[1] = get_arg_val<uint32_t>(first_arg + 1);
        calls = get_arg_val<uint32_t>(first_arg + 2);
    }
    FORCE_INLINE uint32_t call() const {
        invalidate_l1_cache();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(calls);
    }
    FORCE_INLINE void step(uint32_t call) const { *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(calls) = call + 1; }
    FORCE_INLINE void wait(uint32_t call, uint32_t packets) const {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrivals[call & 1]), packets * (call / 2 + 1));
    }
};
