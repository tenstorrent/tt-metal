// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One core of a rectangle fills a CB slot and multicasts it to the same slot of the others. The slots stay in step
// because all cores have the same CBs and push and pop in the same units.

#pragma once

struct Share {
    uint32_t ready_addr, valid_addr, cores;
    uint64_t sender_ready;
    uint32_t x0, y0, x1, y1;

    // args: first and last core of the rectangle, sender, cores in the rectangle
    Share(uint32_t sem, uint32_t arg) :
        ready_addr(get_semaphore(sem)),
        valid_addr(get_semaphore(sem + 1)),
        cores(get_arg_val<uint32_t>(arg + 6)),
        sender_ready(get_noc_addr(get_arg_val<uint32_t>(arg + 4), get_arg_val<uint32_t>(arg + 5), ready_addr)) {
        const uint32_t a = noc_index == 0 ? 0 : 2;  // NOC 1 runs from the last core to the first
        x0 = get_arg_val<uint32_t>(arg + a);
        y0 = get_arg_val<uint32_t>(arg + a + 1);
        x1 = get_arg_val<uint32_t>(arg + 2 - a);
        y1 = get_arg_val<uint32_t>(arg + 3 - a);
    }
    void send(uint32_t addr, uint32_t bytes) const {
        if (cores == 1) {
            return;
        }
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait(ready, cores - 1);
        noc_semaphore_set(ready, 0);
        noc_async_write_multicast(addr, get_noc_multicast_addr(x0, y0, x1, y1, addr), bytes, cores - 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr) = 1;
        noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y0, x1, y1, valid_addr), cores - 1);
        noc_async_writes_flushed();
    }
    void receive() const {
        auto* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
        noc_semaphore_set(valid, 0);
        noc_semaphore_inc(sender_ready, 1);
        noc_semaphore_wait(valid, 1);
    }
};
