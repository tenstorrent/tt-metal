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
    if (!region_ || !device) {
        return;
    }

    // Rate limiting: max 10 updates/sec per device to reduce overhead
    static std::unordered_map<uint32_t, std::chrono::steady_clock::time_point> last_updates;
    static std::mutex rate_limit_mutex;

    {
        std::lock_guard<std::mutex> lock(rate_limit_mutex);
        auto now = std::chrono::steady_clock::now();
        auto& last = last_updates[static_cast<uint32_t>(device->id())];

        if (now - last < std::chrono::milliseconds(100)) {
            return;  // Skip update - too soon since last update
        }
        last = now;
    }

    try {
        // Query actual LOCALLY-allocated CB usage (globally-allocated CBs are in L1 already)
        uint64_t cb_allocated = device->get_total_cb_allocated();

        const auto chip_id = static_cast<uint32_t>(device->id());
        if (per_pid_tracking_enabled_ && pid == owner_pid_ && find_or_create_pid_entry(pid)) {
            if (auto* chip = find_or_create_chip_entry(chip_id)) {
                const auto& allocations = process_chip_allocations_[chip - region_->chip_stats];
                const auto old = allocations[static_cast<size_t>(ShmBufferType::CB)].load(std::memory_order_relaxed);
                // Publish the change in this process's CB usage.
                if (cb_allocated >= old) {
                    record_allocation(pid, cb_allocated - old, ShmBufferType::CB, chip_id);
                } else {
                    record_deallocation(pid, old - cb_allocated, ShmBufferType::CB, chip_id);
                }
                return;
            }
        }

        // Update device-wide CB total (query-based, accurate, no accumulation)
        region_->total_cb_allocated.store(cb_allocated, std::memory_order_relaxed);

        // Update timestamp
        region_->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);

        // Update per-chip CB stats for this device
        for (auto & chip_stat : region_->chip_stats) {
            uint32_t slot_id = chip_stat.chip_id.load(std::memory_order_relaxed);
            if (slot_id == chip_id || slot_id == CHIP_STATS_UNUSED) {
                chip_stat.chip_id.store(chip_id, std::memory_order_relaxed);
                chip_stat.cb_allocated.store(cb_allocated, std::memory_order_relaxed);
                break;
            }
        }

        // Update per-process CB stats for this PID
        for (auto& processe : region_->processes) {
            if (processe.pid == pid) {
                // Update only locally-allocated CBs (query-based, accurate even with caching)
                processe.cb_allocated = cb_allocated;
                processe.last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);
                break;
            }
        }
    } catch (const std::exception& e) {
        log_warning(LogMetal, "Failed to query locally-allocated CB stats: {}", e.what());
    }
}

}  // namespace tt::tt_metal
