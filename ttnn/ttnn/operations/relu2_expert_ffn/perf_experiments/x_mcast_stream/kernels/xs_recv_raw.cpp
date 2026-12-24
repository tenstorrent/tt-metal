// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute-core x receiver (NCRISC / NoC0), raw-NoC variants.
//
// Bypasses ttnn.Mcast ReceiverPipe::receive(round): that call fuses "ack round t" with "wait data t", so a receiver
// can never ack round t+1 before round t's data has landed (every round pays ack-gather + payload + flag in
// series), and its single Flag/Counter cell cannot carry two NoCs' halves of one round. Here:
//   PREACK=1: the ack for round a goes out as soon as cb_x slot a % X_DEPTH is free (non-blocking
//             pages_reservable_at_back), up to X_DEPTH-1 rounds ahead of the data wait.
//   DUAL=1:   wait both the NoC1 and the NoC0 half's per-slot data-ready values.
// Data-ready is one monotonic value per slot (round t -> t / X_DEPTH + 1 on slot t % X_DEPTH).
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
    CircularBuffer cb_x(cb_x_id);
    const uint32_t ack_l1 = get_semaphore(SEM_ACK);
    const uint32_t n_rounds = table.rounds();
    auto ack = [&](uint32_t a) {
        const uint32_t q = a % N_PREP;
        const uint32_t sx = get_common_arg_val<uint32_t>(2 + 2 * N_EXPERTS + 2 * q);
        const uint32_t sy = get_common_arg_val<uint32_t>(3 + 2 * N_EXPERTS + 2 * q);
        noc_semaphore_inc(get_noc_addr(sx, sy, ack_l1), 1);
    };
    uint32_t acked = 0;
    for (uint32_t t = 0; t < n_rounds; ++t) {
        cb_x.reserve_back(XBLK);
        if (acked <= t) {
            ack(t);
            acked = t + 1;
        }
        if constexpr (PREACK) {
            while (acked < n_rounds && acked - t < X_DEPTH && cb_x.pages_reservable_at_back((acked - t + 1) * XBLK)) {
                ack(acked);
                ++acked;
            }
        }
        const uint32_t want = t / X_DEPTH + 1;
        volatile tt_l1_ptr uint32_t* rdy1 = sem_ptr(SEM_RDY1 + (t % X_DEPTH));
        while (*rdy1 < want) {
        }
        if constexpr (DUAL) {
            volatile tt_l1_ptr uint32_t* rdy0 = sem_ptr(SEM_RDY0 + (t % X_DEPTH));
            while (*rdy0 < want) {
            }
        }
        cb_x.push_back(XBLK);
    }
    noc_async_atomic_barrier();
}
