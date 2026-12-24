// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prep core x sender (BRISC / NoC1), raw-NoC counterpart of xs_recv_raw.cpp (bypasses ttnn.Mcast SenderPipe::send,
// see there). Per owned round t (k-th own round):
//   wait acks >= NACK * (k + 1)                        (compute cores only; prep cores never ack nor receive)
//   CHAIN: wait the token of round t-1's sender        (serializes payloads even when acks arrive early)
//   DUAL:  hand the second half to this core's reader (NoC0) via SEM_HALF_GO
//   multicast [first half | whole block] to slot t % X_DEPTH of the rectangle (source excluded), then the
//   per-slot data-ready value (same NoC / VC / destinations -> lands after the payload)
//   flush (source read out), DUAL: wait the reader's SEM_HALF_DONE, CHAIN: pass the token to round t+1's sender.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "xs_common.hpp"
#include "xs_raw_common.hpp"

using namespace xs;
using namespace xsr;

void kernel_main() {
    Table table;
    table.load();
    const uint32_t q = get_arg_val<uint32_t>(0);
    const uint32_t rx0 = get_arg_val<uint32_t>(1), ry0 = get_arg_val<uint32_t>(2);
    const uint32_t rx1 = get_arg_val<uint32_t>(3), ry1 = get_arg_val<uint32_t>(4);
    const uint32_t sx = noc_index == 0 ? rx0 : rx1, sy = noc_index == 0 ? ry0 : ry1;
    const uint32_t ex = noc_index == 0 ? rx1 : rx0, ey = noc_index == 0 ? ry1 : ry0;
    const uint32_t nq = (q + 1) % N_PREP;
    const uint32_t nx = get_common_arg_val<uint32_t>(2 + 2 * N_EXPERTS + 2 * nq);
    const uint32_t ny = get_common_arg_val<uint32_t>(3 + 2 * N_EXPERTS + 2 * nq);
    CircularBuffer cb_x_tilized(cb_x_tilized_id);
    CircularBuffer cb_x(cb_x_id);
    const uint32_t x_landing_base = cb_x.get_write_ptr();
    const uint32_t xblk_bytes = XBLK * get_tile_size(cb_x_id);
    const uint32_t my_bytes = DUAL ? xblk_bytes / 2 : xblk_bytes;
    volatile tt_l1_ptr uint32_t* ack = sem_ptr(SEM_ACK);
    volatile tt_l1_ptr uint32_t* go = sem_ptr(SEM_GO);
    volatile tt_l1_ptr uint32_t* half_go = sem_ptr(SEM_HALF_GO);
    volatile tt_l1_ptr uint32_t* half_done = sem_ptr(SEM_HALF_DONE);
    const uint32_t src_l1 = get_semaphore(SEM_SRC_W);
    volatile tt_l1_ptr uint32_t* src = sem_ptr(SEM_SRC_W);
    const uint32_t n_rounds = table.rounds();
    uint32_t k = 0, tokens = 0;
    for (uint32_t t = q; t < n_rounds; t += N_PREP, ++k) {
        cb_x_tilized.wait_front(XBLK);
        noc_semaphore_wait_min(ack, NACK * (k + 1));
        if constexpr (CHAIN) {
            if (t > 0) {
                noc_semaphore_wait_min(go, ++tokens);
            }
        }
        if constexpr (DUAL) {
            *sem_ptr(SEM_HALF_SRC) = cb_x_tilized.get_read_ptr();
            *half_go = k + 1;
        }
        const uint32_t slot = t % X_DEPTH;
        noc_async_write_multicast(
            cb_x_tilized.get_read_ptr(),
            get_noc_multicast_addr(sx, sy, ex, ey, x_landing_base + slot * xblk_bytes),
            my_bytes,
            NDEST,
            /*linked=*/true);  // path held until the flag multicast below (as the helper's Flag mode)
        *src = t / X_DEPTH + 1;
        noc_semaphore_set_multicast(
            src_l1, get_noc_multicast_addr(sx, sy, ex, ey, get_semaphore(SEM_RDY1 + slot)), NDEST, false);
        noc_async_writes_flushed();
        if constexpr (DUAL) {
            noc_semaphore_wait_min(half_done, k + 1);
        }
        if constexpr (CHAIN) {
            if (t + 1 < n_rounds) {
                noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM_GO)), 1);
            }
        }
        cb_x_tilized.pop_front(XBLK);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
