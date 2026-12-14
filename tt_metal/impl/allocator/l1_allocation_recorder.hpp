// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>

// Process-wide store behind experimental::per_core_allocation's L1 allocation recording.
//
// An allocator records while it holds the lock that orders its own state changes, so each allocator's records are in
// the order its state changed. record() then takes the recorder's mutex, which guards only the store and calls out to
// nothing, so it is safe to take under any allocator lock; sequence numbers it assigns order records across allocators.
namespace tt::tt_metal::l1_allocation_recorder {

// One event as an allocator records it; get_l1_allocation_events adds the device it is read for.
struct Record {
    uint64_t sequence = 0;
    uint64_t allocator_id = 0;
    std::optional<CoreCoord> core;
    DeviceAddr address = 0;
    DeviceAddr size = 0;
    experimental::per_core_allocation::L1AllocationEventKind kind{};
    BufferType buffer_type = BufferType::L1;
    experimental::per_core_allocation::L1AllocationPlacement placement{};
    std::optional<bool> bottom_up;
};

namespace detail {
inline std::atomic<bool> enabled{false};
}  // namespace detail

// The only work the allocation paths do while not recording. Relaxed: record() checks again under the mutex, so a
// record racing stop() is dropped rather than stored after it.
inline bool enabled() { return detail::enabled.load(std::memory_order_relaxed); }

void record(Record record);

void start();
void stop();

// Every record since start(), in sequence order.
std::vector<Record> records();

// A process-unique id for a new allocator to tag its records with.
uint64_t next_allocator_id();

}  // namespace tt::tt_metal::l1_allocation_recorder
