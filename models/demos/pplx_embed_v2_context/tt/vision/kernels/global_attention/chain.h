// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Passes chunks of a circular buffer from core to core. All cores of a chain push the same number of equally large
// chunks, so a chunk has the same address on all of them.
// Runtime args at `arg`: has a sender, its x, y; has a receiver, its x, y.
// Semaphores: `ready` counts the slots the receiver has freed, `valid` the chunks that have arrived here.

#pragma once

#include "api/dataflow/dataflow_api.h"

struct Chain {
    bool from, to;
    uint64_t sender_ready, receiver_valid, receiver;
    uint32_t valid_addr;
    volatile tt_l1_ptr uint32_t *ready, *valid;

    Chain(uint32_t arg, uint32_t ready_id, uint32_t valid_id) {
        const uint32_t ready_addr = get_semaphore(ready_id);
        valid_addr = get_semaphore(valid_id);
        ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
        from = get_arg_val<uint32_t>(arg) != 0;
        to = get_arg_val<uint32_t>(arg + 3) != 0;
        sender_ready = get_noc_addr(get_arg_val<uint32_t>(arg + 1), get_arg_val<uint32_t>(arg + 2), ready_addr);
        receiver_valid = get_noc_addr(get_arg_val<uint32_t>(arg + 4), get_arg_val<uint32_t>(arg + 5), valid_addr);
        receiver = get_noc_addr(get_arg_val<uint32_t>(arg + 4), get_arg_val<uint32_t>(arg + 5), 0);
    }

    // Chunk number `count` (from 1) lands in the slot this core has just reserved.
    void receive(uint32_t count) {
        noc_semaphore_inc(sender_ready, 1);
        noc_semaphore_wait_min(valid, count);
    }

    // The slot stays valid meanwhile: this kernel is the only one that refills it.
    void forward(uint32_t count, uint32_t addr, uint32_t bytes) {
        noc_semaphore_wait_min(ready, count);
        noc_async_write(addr, receiver | addr, bytes);
        if (!from) {
            *valid = count;
        }
        noc_semaphore_set_remote(valid_addr, receiver_valid);
        noc_async_writes_flushed();
    }
};
