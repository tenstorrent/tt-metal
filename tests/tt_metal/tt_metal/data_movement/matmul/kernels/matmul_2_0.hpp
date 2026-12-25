// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"

// Metal 2.0 versions of barrier_sync() and of the K-step multicast in the legacy matmul kernels, on bound semaphores.

// A multicast rectangle, from start to end on NOC0 and from end to start on NOC1 (opposite routing).
struct McastRect {
    uint32_t start_x;
    uint32_t start_y;
    uint32_t end_x;
    uint32_t end_y;
};

FORCE_INLINE McastRect mcast_rect(uint32_t start_x, uint32_t start_y, uint32_t end_x, uint32_t end_y) {
    return noc_index == 0 ? McastRect{start_x, start_y, end_x, end_y} : McastRect{end_x, end_y, start_x, start_y};
}

// Each core increments `barrier` on the coordinator, which then relays the count into `barrier_done` on every core.
FORCE_INLINE void barrier_sync(
    Noc& noc,
    Semaphore<>& barrier,
    Semaphore<>& barrier_done,
    uint32_t barrier_coord_x,
    uint32_t barrier_coord_y,
    uint32_t num_cores,
    const McastRect& grid) {
    if (num_cores <= 1) {
        return;
    }

    barrier.up(noc, barrier_coord_x, barrier_coord_y, 1);
    noc.async_atomic_barrier();

    if (my_x[noc_index] == barrier_coord_x && my_y[noc_index] == barrier_coord_y) {
        barrier.wait_min(num_cores);
        barrier.relay_multicast<NocOptions::MCAST_INCL_SRC>(
            noc, barrier_done, grid.start_x, grid.start_y, grid.end_x, grid.end_y, num_cores);
        noc.async_write_barrier();
        barrier.set(0);
    }

    barrier_done.wait(num_cores);
    barrier_done.set(0);
}

// One K step: the num_dests - 1 receivers increment `sender` on the sender core; the sender then multicasts num_bytes
// from src_addr to dst_addr on all num_dests cores of `dests` (itself included) and relays `sender_valid` (1) into
// `receiver` on each of them.
template <uint32_t num_dests>
FORCE_INLINE void mcast_k_subblock(
    Noc& noc,
    Semaphore<>& sender,
    Semaphore<>& sender_valid,
    Semaphore<>& receiver,
    bool is_sender,
    uint32_t sender_x,
    uint32_t sender_y,
    const McastRect& dests,
    uint32_t src_addr,
    uint32_t dst_addr,
    uint32_t num_bytes) {
    if (is_sender) {
        sender.wait(num_dests - 1);
        sender.set(0);

        if constexpr (num_dests > 1) {
            uint64_t dst_data_mcast_addr =
                get_noc_multicast_addr(dests.start_x, dests.start_y, dests.end_x, dests.end_y, dst_addr);
            noc_async_write_multicast_loopback_src(src_addr, dst_data_mcast_addr, num_bytes, num_dests, true);
            sender_valid.relay_multicast<NocOptions::MCAST_INCL_SRC>(
                noc, receiver, dests.start_x, dests.start_y, dests.end_x, dests.end_y, num_dests);
        } else {
            // One core: unicast self-write (HW limit on single-core multicast loopback).
            noc_async_write(src_addr, get_noc_addr(my_x[noc_index], my_y[noc_index], dst_addr), num_bytes);
            noc_async_write_barrier();
            receiver.set(1);
        }
    } else {
        sender.up(noc, sender_x, sender_y, 1);
    }

    receiver.wait(1);
    receiver.set(0);
}
