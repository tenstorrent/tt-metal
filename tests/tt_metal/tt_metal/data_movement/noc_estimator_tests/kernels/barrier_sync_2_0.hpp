// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"

// Metal 2.0 version of barrier_sync() (barrier_sync.hpp), on bound semaphores: each core increments `barrier` on the
// coordinator, which then relays the count into `barrier_done` on every core of the grid (start_x, start_y) to
// (end_x, end_y), given in NOC0 coordinates.
FORCE_INLINE void barrier_sync(
    Noc& noc,
    Semaphore<>& barrier,
    Semaphore<>& barrier_done,
    uint32_t barrier_coord_x,
    uint32_t barrier_coord_y,
    uint32_t num_cores,
    uint32_t start_x,
    uint32_t start_y,
    uint32_t end_x,
    uint32_t end_y) {
    if (num_cores <= 1) {
        return;
    }

    barrier.up(noc, barrier_coord_x, barrier_coord_y, 1);
    noc.async_atomic_barrier();

    if (my_x[noc_index] == barrier_coord_x && my_y[noc_index] == barrier_coord_y) {
        barrier.wait_min(num_cores);
        if (noc_index == 0) {
            barrier.relay_multicast<NocOptions::MCAST_INCL_SRC>(
                noc, barrier_done, start_x, start_y, end_x, end_y, num_cores);
        } else {
            barrier.relay_multicast<NocOptions::MCAST_INCL_SRC>(
                noc, barrier_done, end_x, end_y, start_x, start_y, num_cores);
        }
        noc.async_write_barrier();
        barrier.set(0);
    }

    barrier_done.wait(num_cores);
    barrier_done.set(0);
}
