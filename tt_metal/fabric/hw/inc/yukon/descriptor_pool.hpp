// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Preallocated DMA descriptors for the Yukon fabric router. These are the only descriptor addresses handed to the DMA
// engine. Each DMA queue owns kDmaQueueDepth slots; one shared pool of kCommonQueueDepth slots serves spillover when
// the common queue is enabled (so storage is 8 * 8 + 200 descriptors, not 8 * 208). Static fields (cmd_idx,
// dma_types, target = queue, completion_sw) are programmed once by init(); per send only the dynamic fields
// (source, destination, size, end_data_in_desc) are written. A common-pool slot's target is the queue it is lent to,
// so acquire() re-stamps target when it hands one out.
//
// Slot ids per queue: 0 .. kDmaQueueDepth-1 are the queue's own slots, kDmaQueueDepth + i is common slot i.
// Slots are released in FIFO order per queue, matching SWQ completion order. The pool takes a queue's own slot when
// one is free and a common slot otherwise.
//
// Storage is caller provided (device: router L1; host: an array in the test). <cstdint> only, no heap.

#include <array>
#include <cstdint>

#include "fabric/hw/inc/yukon/router_types.hpp"

namespace tt::tt_fabric::yukon {

constexpr uint8_t kCmdIdxStatic = 0;  // cmd_idx the router programs; the request expander leaves it 0 as well

struct DescriptorPoolStorage {
    FWWriteDMADescriptor queue[kNumDmaQueues][kDmaQueueDepth];
    FWWriteDMADescriptor common[kCommonQueueDepth];
};

class DescriptorPool {
public:
    DescriptorPool(DescriptorPoolStorage& storage, bool common_queue_enabled) :
        storage_(storage), common_enabled_(common_queue_enabled) {
        for (uint32_t i = 0; i < kCommonQueueDepth; i++) {
            free_common_[i] = static_cast<uint16_t>(kDmaQueueDepth + i);
        }
        free_common_count_ = common_enabled_ ? kCommonQueueDepth : 0;
        for (uint8_t q = 0; q < kNumDmaQueues; q++) {
            init(q);
        }
    }

    // Programs the static fields of every own slot of `queue`.
    void init(uint8_t queue) {
        for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
            program_static(storage_.queue[queue][i], queue);
        }
    }

    // True when acquire(queue) would succeed.
    bool can_acquire(uint8_t queue) const {
        if (queue >= kNumDmaQueues) {
            return false;
        }
        return own_in_use_[queue] < kDmaQueueDepth || free_common_count_ > 0;
    }

    bool acquire(uint8_t queue, uint16_t& slot) {
        if (!can_acquire(queue)) {
            return false;
        }
        if (own_in_use_[queue] < kDmaQueueDepth) {
            // Lowest free own slot (own_mask_ marks the taken ones).
            for (uint16_t i = 0; i < kDmaQueueDepth; i++) {
                if (!((own_mask_[queue] >> i) & 1u)) {
                    own_mask_[queue] = static_cast<uint8_t>(own_mask_[queue] | (1u << i));
                    own_in_use_[queue]++;
                    slot = i;
                    break;
                }
            }
        } else {
            slot = free_common_[--free_common_count_];
            program_static(storage_.common[slot - kDmaQueueDepth], queue);
        }
        auto& r = rings_[queue];
        r.slots[(r.head + r.count) % kRingSize] = slot;
        r.count++;
        return true;
    }

    void write_dynamic(uint8_t queue, uint16_t slot, uint64_t src, uint64_t dest, uint32_t size, bool data_in_desc) {
        FWWriteDMADescriptor& d = slot_ref(queue, slot);
        d.src_addr = src;
        d.dest_addr = dest;
        d.transfer_size = size;
        d.end_data_in_desc = data_in_desc ? 1 : 0;
    }

    // Oldest unreleased slot of `queue` (the one its next completion frees). Only valid when outstanding(queue) > 0.
    uint16_t oldest(uint8_t queue) const { return rings_[queue].slots[rings_[queue].head]; }

    // Frees the oldest slot of `queue`. `slot` must be that slot (FIFO release); anything else is a caller bug and
    // is ignored.
    void release(uint8_t queue, uint16_t slot) {
        if (queue >= kNumDmaQueues || rings_[queue].count == 0 || oldest(queue) != slot) {
            return;
        }
        auto& r = rings_[queue];
        r.head = (r.head + 1) % kRingSize;
        r.count--;
        if (slot >= kDmaQueueDepth) {
            free_common_[free_common_count_++] = slot;
        } else {
            own_mask_[queue] = static_cast<uint8_t>(own_mask_[queue] & ~(1u << slot));
            own_in_use_[queue]--;
        }
    }

    FWWriteDMADescriptor& slot_ref(uint8_t queue, uint16_t slot) {
        return slot < kDmaQueueDepth ? storage_.queue[queue][slot] : storage_.common[slot - kDmaQueueDepth];
    }

    uint32_t outstanding(uint8_t queue) const { return queue < kNumDmaQueues ? rings_[queue].count : 0; }
    uint32_t common_in_use() const { return (common_enabled_ ? kCommonQueueDepth : 0) - free_common_count_; }

    // True when `d` carries the static fields this pool programs for `queue`. The expander's descriptors must agree.
    static bool static_fields_match(uint8_t queue, const FWWriteDMADescriptor& d) {
        return d.cmd_idx == kCmdIdxStatic && d.dma_types == kDmaTypesValue && d.target == queue &&
               d.completion_sw == kCompletionSwRouter;
    }

private:
    static constexpr uint32_t kRingSize = kDmaQueueDepth + kCommonQueueDepth;
    static_assert(kDmaQueueDepth <= 8, "own_mask_ is one byte per queue");

    struct Ring {
        std::array<uint16_t, kRingSize> slots{};  // slot ids in acquire order
        uint32_t head = 0;
        uint32_t count = 0;
    };

    static void program_static(FWWriteDMADescriptor& d, uint8_t queue) {
        d.cmd_idx = kCmdIdxStatic;
        d.dma_types = kDmaTypesValue;
        d.target = queue;
        d.completion_sw = kCompletionSwRouter;
    }

    DescriptorPoolStorage& storage_;
    bool common_enabled_;
    std::array<Ring, kNumDmaQueues> rings_{};
    std::array<uint8_t, kNumDmaQueues> own_mask_{};
    std::array<uint32_t, kNumDmaQueues> own_in_use_{};
    std::array<uint16_t, kCommonQueueDepth> free_common_{};
    uint32_t free_common_count_ = 0;
};

}  // namespace tt::tt_fabric::yukon
