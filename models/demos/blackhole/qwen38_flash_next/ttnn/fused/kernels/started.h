// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// "Started" handshake for fused programs whose cores write into other cores' L1 (CBs, landing buffers, counters).
//
// A core can run ahead into the next program while a peer is still in the previous one, and both programs' buffers
// share L1 addresses, so a write must wait until the receiver has started this program.  The receiver says so by
// raising a count on each of its writers.  That count cannot be a program semaphore: a raise can arrive before the
// writer's launch writes the semaphore's initial value and be lost.  It lives in a global semaphore (persistent L1 that
// no launch re-initialises), together with the writer's own call count, both monotonic: call n waits until the count
// reaches n x raisers.
//
// Rules (host side: ttnn/fused/started.py):
// - One pair of global semaphores (started count, call count) per (mesh, key); every program using a key has the same
//   raisers per waiter on every call.  A core whose raisers differ uses another key.
// - On each core, one RISC waits (begin + wait) and does so once per program invocation; raisers raise once per
//   invocation.  Cores that only raise never touch the call count.
// - Raise before the first wait, so two cores that both raise and wait cannot deadlock.
// Data-movement kernels only.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace fused_started {

struct Started {
    uint32_t started_addr;  // global semaphore: raises received
    uint32_t calls_addr;    // global semaphore: this core's waits so far

    // +1 on the started count of core (x, y) (NoC virtual coordinates): "this core runs this program".
    FORCE_INLINE void raise(uint32_t x, uint32_t y) const { noc_semaphore_inc(get_noc_addr(x, y, started_addr), 1); }

    // This invocation's call number on this core (1, 2, ...); once per invocation, by the waiting RISC only.
    FORCE_INLINE uint32_t begin() const {
        volatile tt_l1_ptr uint32_t* calls = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(calls_addr);
        const uint32_t call = *calls + 1;
        *calls = call;
        return call;
    }

    // Wait until every one of `raisers` peers has raised this core's count for call `call`.
    FORCE_INLINE void wait(uint32_t call, uint32_t raisers) const {
        if (raisers != 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(started_addr), call * raisers);
        }
    }

    FORCE_INLINE void begin_and_wait(uint32_t raisers) const { wait(begin(), raisers); }
};

}  // namespace fused_started
