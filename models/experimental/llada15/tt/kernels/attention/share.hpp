// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exchange of k or v between the cores of a head: a leader collects every core's share and multicasts the whole.
//
// Only one core per head multicasts, and it is the corner where this NoC enters the head's rectangle. From any other
// core a multicast goes around the chip first, and those of all heads then block each other (measured: 100k cycles
// instead of a few thousand).
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace attention {

// Runtime args from ``arg``: the noc x, y of the rectangle's first corner, which is the leader, and of its last corner,
// in the order of this kernel's NoC; then whether this core is the leader.
class Head {
public:
    Head(uint32_t arg, uint32_t cores, uint32_t arrived_id, uint32_t ready_id) :
        x0_(get_arg_val<uint32_t>(arg)),
        y0_(get_arg_val<uint32_t>(arg + 1)),
        x1_(get_arg_val<uint32_t>(arg + 2)),
        y1_(get_arg_val<uint32_t>(arg + 3)),
        leader_(get_arg_val<uint32_t>(arg + 4) != 0),
        others_(cores - 1),
        arrived_(get_semaphore(arrived_id)),
        ready_(get_semaphore(ready_id)) {}

    // Part of this core's share, to the leader. Buffers are at the same address on every core.
    void give(uint32_t l1, uint32_t bytes) const {
        if (!leader_) {
            noc_async_write(l1, get_noc_addr(x0_, y0_, l1), bytes);
        }
    }

    // After the last give(). On the leader, waits for the shares of the others.
    void collect() const {
        if (leader_) {
            noc_semaphore_wait(sem(arrived_), others_);
        } else {
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(x0_, y0_, arrived_), 1);
            noc_async_atomic_barrier();
        }
    }

    // Part number ``part`` of the whole, from the leader to all. Returns when it is here. Parts go in order.
    void spread(uint32_t part, uint32_t l1, uint32_t bytes) const {
        if (leader_) {
            noc_async_write_multicast(l1, get_noc_multicast_addr(x0_, y0_, x1_, y1_, l1), bytes, others_);
            noc_async_writes_flushed();  // the last part's semaphore value has left too
            *sem(ready_) = part + 1;
            // Read it back: only then is the store sure to land before the NoC takes the word. The others would wait
            // forever for an old value.
            while (*sem(ready_) != part + 1) {
            }
            noc_semaphore_set_multicast(ready_, get_noc_multicast_addr(x0_, y0_, x1_, y1_, ready_), others_);
        } else {
            noc_semaphore_wait_min(sem(ready_), part + 1);
        }
    }

private:
    static volatile tt_l1_ptr uint32_t* sem(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }

    const uint32_t x0_, y0_, x1_, y1_;
    const bool leader_;
    const uint32_t others_, arrived_, ready_;
};

}  // namespace attention
