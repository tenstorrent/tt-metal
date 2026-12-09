// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — stash + global barrier for a relayout whose L1-interleaved source may be overwritten
// by the new storage. Every L1 bank core copies its own bank's source region into `stash_addr`
// (the same L1 address on every core), reports `arrive` to the coordinator, and — if `wait` —
// waits for `release`, which the coordinator multicasts once every core arrived. After the
// release the source is read from the stashes (an accessor based at `stash_addr`), so writes may
// overwrite the original source freely.
//
// RT args from `rt_base`: is_coord, num_cores, mcast rectangle x0, y0, x1, y1 (noc0 coords).
// Raw NoC semaphores (not the mcast helper): one 4-byte release flag per call, one multicast.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_zone.hpp"

namespace gen_move {

template <uint32_t sem_arrive, uint32_t sem_release>
FORCE_INLINE void stash_and_sync(
    uint32_t src_addr,
    uint32_t stash_addr,
    uint32_t stash_bytes,
    uint32_t coord_x,
    uint32_t coord_y,
    uint32_t rt_base,
    bool wait) {
    G6_ZONE("G6_MOVE_STASH");
    noc_async_read(get_noc_addr(src_addr), stash_addr, stash_bytes);
    noc_async_read_barrier();
    noc_semaphore_inc(get_noc_addr(coord_x, coord_y, get_semaphore(sem_arrive)), 1);
    noc_async_atomic_barrier();
    const uint32_t release_addr = get_semaphore(sem_release);
    volatile tt_l1_ptr uint32_t* release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_addr);
    if (get_arg_val<uint32_t>(rt_base)) {
        const uint32_t num_cores = get_arg_val<uint32_t>(rt_base + 1);
        volatile tt_l1_ptr uint32_t* arrive = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_arrive));
        noc_semaphore_wait(arrive, num_cores);
        noc_semaphore_set(release, 1);
        const uint64_t mcast = get_noc_multicast_addr(
            get_arg_val<uint32_t>(rt_base + 2),
            get_arg_val<uint32_t>(rt_base + 3),
            get_arg_val<uint32_t>(rt_base + 4),
            get_arg_val<uint32_t>(rt_base + 5),
            release_addr);
        noc_semaphore_set_multicast(release_addr, mcast, num_cores - 1);
        noc_async_write_barrier();
    }
    if (wait) {
        noc_semaphore_wait(release, 1);
    }
}

}  // namespace gen_move
