// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "api/alignment.h"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"

// FIFO byte ring over the bounce region. Allocations are freed in allocation order, so free space is always
// size - used and no head pointer is needed. Each allocation is DRAM_ALIGNMENT aligned (NOC address congruence). One
// that would cross the end of the region starts at the base instead, and the skipped tail bytes are charged to it, so
// free() needs only the alloc_bytes that try_alloc returned.
class BounceArena {
public:
    BounceArena(uint32_t base, uint32_t size) : base_(base), size_(size) {}

    struct Allocation {
        uint32_t addr;
        uint32_t alloc_bytes;  // ring bytes charged: the alignment round-up plus any skipped tail
    };

    // Returns true if `bytes` would fit right now without mutating the ring.
    bool can_fit(uint32_t bytes) const {
        const uint32_t aligned = align_power_of_2(bytes, DRAM_ALIGNMENT);
        const uint32_t pad = (tail_ + aligned > size_) ? (size_ - tail_) : 0;
        return used_ + pad + aligned <= size_;
    }

    // Returns false, changing nothing, when the ring cannot fit `bytes` now.
    bool try_alloc(uint32_t bytes, Allocation& out) {
        const uint32_t aligned = align_power_of_2(bytes, DRAM_ALIGNMENT);
        const bool wrap = tail_ + aligned > size_;
        const uint32_t pad = wrap ? size_ - tail_ : 0;
        if (used_ + pad + aligned > size_) {
            return false;
        }
        if (wrap) {
            tail_ = 0;
        }
        out = {base_ + tail_, pad + aligned};
        tail_ += aligned;
        used_ += out.alloc_bytes;
        return true;
    }

    // `alloc_bytes` must come from the oldest live allocation. The kernel frees only at retire, which goes in ring
    // order.
    void free(uint32_t alloc_bytes) { used_ -= alloc_bytes; }
    uint32_t free_bytes() const { return size_ - used_; }

private:
    uint32_t base_;
    uint32_t size_;
    uint32_t tail_ = 0;
    uint32_t used_ = 0;
};
