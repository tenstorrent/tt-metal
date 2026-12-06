// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-queue in-flight tracker for the Yukon fabric router. The router submits DMA descriptors to one of
// kNumDmaQueues queues; the software queue (SWQ) returns one completion per descriptor, in submit order per queue.
// The tracker remembers which worker/transaction each in-flight descriptor belongs to and, as completions arrive,
// says when a worker credit is due: once per destination (on its last chunk) and only for ops that consumed a
// transaction id. A completion means the data left the source, not that it landed.
//
// Common queue: a single kCommonQueueDepth-slot pool shared by all queues holds spillover. Use is a runtime knob
// (constructor argument), off by default. The engine keeps per-queue order by sending every later descriptor of a
// queue to the common queue while an earlier one for that queue still waits there, even when the queue's own ring
// has room again, and the common queue drains head first, so one slow queue can hold it. The tracker therefore
// counts a push as spilled (occupying a common slot) when the queue already has kDmaQueueDepth in flight OR still has
// a spilled record outstanding, and frees that slot only when that same record completes. This over-approximates the
// engine's common-queue occupancy (a spilled entry may already have moved to the ring), never under-approximates it,
// so a push the tracker admits never stalls the engine.
//
// Compiled for both the device kernel and host gtests: <cstdint>/<array> only, no heap, no device intrinsics.

#include <array>
#include <cstdint>

#include "fabric/hw/inc/yukon/router_types.hpp"

namespace tt::tt_fabric::yukon {

struct InflightRecord {
    uint8_t worker;
    uint8_t txn_id;
    bool last_for_dest;
    bool counted;  // false for header-only ops that consume no transaction id
    bool spilled;  // set by the tracker: this record holds a common-queue slot until it completes
};

class InflightTracker {
public:
    explicit InflightTracker(bool common_queue_enabled = false) : common_enabled_(common_queue_enabled) {}

    bool can_push(uint8_t queue) const {
        if (queue >= kNumDmaQueues) {
            return false;
        }
        if (!would_spill(queue)) {
            return true;
        }
        return common_enabled_ && spilled_ < kCommonQueueDepth;
    }

    // Pushing onto a queue that cannot accept is a caller bug; it is ignored (check can_push first). The record's
    // `spilled` field is set here.
    void push(uint8_t queue, const InflightRecord& rec) {
        if (!can_push(queue)) {
            return;
        }
        InflightRecord r = rec;
        r.spilled = would_spill(queue);
        if (r.spilled) {
            spilled_++;
            spilled_of_[queue]++;
        }
        auto& q = rings_[queue];
        q.records[(q.head + count_[queue]) % kRingSize] = r;
        count_[queue]++;
    }

    // Pops the oldest record of `queue` for one SWQ completion. Returns false with err = SpuriousCompletion when the
    // queue is empty (or out of range), leaving popped/credit_due untouched. With error == true the record is still
    // popped (so the caller can report the worker/txn) and credit_due is false.
    bool on_completion(uint8_t queue, bool error, InflightRecord& popped, bool& credit_due, RouterStatus& err) {
        if (queue >= kNumDmaQueues || count_[queue] == 0) {
            err = RouterStatus::SpuriousCompletion;
            return false;
        }
        auto& q = rings_[queue];
        popped = q.records[q.head];
        q.head = (q.head + 1) % kRingSize;
        if (popped.spilled) {
            spilled_--;
            spilled_of_[queue]--;
        }
        count_[queue]--;
        credit_due = !error && popped.counted && popped.last_for_dest;
        return true;
    }

    uint32_t outstanding(uint8_t queue) const { return queue < kNumDmaQueues ? count_[queue] : 0; }

private:
    // Worst case one queue holds its own entries plus the whole common pool.
    static constexpr uint32_t kRingSize = kDmaQueueDepth + kCommonQueueDepth;

    struct Ring {
        std::array<InflightRecord, kRingSize> records{};
        uint32_t head = 0;
    };

    std::array<Ring, kNumDmaQueues> rings_{};
    // A push may land in the common queue: the queue's own depth is used up, or an earlier spilled entry of the queue
    // may still wait in the common queue (the engine then queues behind it to keep order).
    bool would_spill(uint8_t queue) const { return count_[queue] >= kDmaQueueDepth || spilled_of_[queue] != 0; }

    std::array<uint32_t, kNumDmaQueues> count_{};
    std::array<uint32_t, kNumDmaQueues> spilled_of_{};  // outstanding spilled records per queue
    uint32_t spilled_ = 0;  // outstanding spilled records across all queues (common-queue slots held)
    bool common_enabled_;
};

}  // namespace tt::tt_fabric::yukon
