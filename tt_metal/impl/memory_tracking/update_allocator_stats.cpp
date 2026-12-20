// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/device/device_impl.hpp"
#include "impl/memory_tracking/memory_stats_shm.hpp"
#include <tt-logger/tt-logger.hpp>
#include <chrono>
#include <mutex>
#include <unordered_map>

namespace tt::tt_metal {

// Implementation of SharedMemoryStatsProvider::update_from_allocator()
// Query ONLY locally-allocated CBs (device->get_total_cb_allocated() only counts local CBs)
// Globally-allocated CBs create L1 Buffers and are already tracked in L1 column
void SharedMemoryStatsProvider::update_from_allocator(const Device* device, pid_t pid) {
    if (!region_ || !device || pid != owner_pid_) {
        return;
    }

    // Rate limiting: max 10 updates/sec per device to reduce overhead
    static std::unordered_map<uint32_t, std::chrono::steady_clock::time_point> last_updates;
    static std::mutex rate_limit_mutex;

    // Held until the change is published, so that two updates cannot start from the same old value.
    std::lock_guard<std::mutex> lock(rate_limit_mutex);
    const auto chip_id = static_cast<uint32_t>(device->id());
    auto now = std::chrono::steady_clock::now();
    auto& last = last_updates[chip_id];
    if (now - last < std::chrono::milliseconds(100)) {
        return;  // Skip update - too soon since last update
    }
    last = now;

    try {
        // Query actual LOCALLY-allocated CB usage (globally-allocated CBs are in L1 already)
        const uint64_t cb_allocated = device->get_total_cb_allocated();
        const uint64_t old = allocations_for(find_or_create_chip_entry(chip_id))[static_cast<size_t>(ShmBufferType::CB)]
                                 .load(std::memory_order_relaxed);
        // Publish only this provider's change, so that usage reported by other processes is kept.
        if (cb_allocated > old) {
            record_allocation(pid, cb_allocated - old, ShmBufferType::CB, chip_id);
        } else if (cb_allocated < old) {
            record_deallocation(pid, old - cb_allocated, ShmBufferType::CB, chip_id);
        }
    } catch (const std::exception& e) {
        log_warning(LogMetal, "Failed to query locally-allocated CB stats: {}", e.what());
    }
}

}  // namespace tt::tt_metal
