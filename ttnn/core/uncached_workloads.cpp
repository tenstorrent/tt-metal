// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/uncached_workloads.hpp"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace ttnn::device_operation::detail {

namespace {

using tt::tt_metal::distributed::EventQuery;
using tt::tt_metal::distributed::EventSynchronize;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshEvent;
using tt::tt_metal::program_cache::detail::CachedProgramFactory;

// Beyond this many held workloads per MeshDevice, retiring another waits for the oldest.
constexpr std::size_t kMaxPendingUncachedWorkloads = 256;

struct PendingWorkload {
    MeshEvent completion;
    CachedProgramFactory workload;
};

struct DeviceWorkloads {
    std::weak_ptr<const MeshDevice> owner;
    std::vector<PendingWorkload> pending;  // in enqueue order
};

class UncachedWorkloads {
public:
    void retire(MeshDevice& mesh_device, MeshEvent completion, CachedProgramFactory&& workload) {
        std::weak_ptr<const MeshDevice> owner = mesh_device.weak_from_this();
        if (owner.expired()) {
            // Without a shared owner there is no way to tell later whether this MeshDevice still exists.
            EventSynchronize(completion);
            return;
        }
        std::vector<PendingWorkload> released;
        std::optional<PendingWorkload> oldest;
        {
            std::lock_guard lock(mutex_);
            forget_closed_devices();
            auto& device_workloads = devices_[&mesh_device];
            device_workloads.owner = std::move(owner);
            released = take_completed(device_workloads);
            device_workloads.pending.push_back(
                PendingWorkload{.completion = std::move(completion), .workload = std::move(workload)});
            if (device_workloads.pending.size() > kMaxPendingUncachedWorkloads) {
                oldest.emplace(std::move(device_workloads.pending.front()));
                device_workloads.pending.erase(device_workloads.pending.begin());
            }
            update_count();
        }
        if (oldest.has_value()) {
            EventSynchronize(oldest->completion);
        }
    }

    void release_completed(const MeshDevice& mesh_device) {
        if (num_pending_.load(std::memory_order_relaxed) == 0) {
            return;
        }
        std::vector<PendingWorkload> released;
        std::lock_guard lock(mutex_);
        forget_closed_devices();
        if (auto it = devices_.find(&mesh_device); it != devices_.end()) {
            released = take_completed(it->second);
        }
        update_count();
    }

    void drain(const MeshDevice& mesh_device) {
        std::vector<PendingWorkload> drained;
        {
            std::lock_guard lock(mutex_);
            forget_closed_devices();
            if (auto it = devices_.find(&mesh_device); it != devices_.end()) {
                drained = std::move(it->second.pending);
                devices_.erase(it);
            }
            update_count();
        }
        for (const auto& pending : drained) {
            EventSynchronize(pending.completion);
        }
    }

    std::size_t num_pending(const MeshDevice& mesh_device) {
        std::lock_guard lock(mutex_);
        forget_closed_devices();
        auto it = devices_.find(&mesh_device);
        return it == devices_.end() ? 0 : it->second.pending.size();
    }

private:
    // Removes the completed workloads of `device_workloads`; the caller releases them.
    static std::vector<PendingWorkload> take_completed(DeviceWorkloads& device_workloads) {
        std::vector<PendingWorkload> completed;
        auto& pending = device_workloads.pending;
        auto still_pending = std::stable_partition(
            pending.begin(), pending.end(), [](const PendingWorkload& p) { return !EventQuery(p.completion); });
        std::move(still_pending, pending.end(), std::back_inserter(completed));
        pending.erase(still_pending, pending.end());
        return completed;
    }

    // A closed MeshDevice's events can no longer be queried. Its workloads are released without waiting, as the program
    // cache's entries are when it outlives close(). Those of a destroyed MeshDevice are kept forever instead: their
    // destructors would free memory on devices that no longer exist, and its address may now key another MeshDevice.
    void forget_closed_devices() {
        for (auto it = devices_.begin(); it != devices_.end();) {
            auto owner = it->second.owner.lock();
            if (owner == nullptr) {
                for (auto& pending : it->second.pending) {
                    destroyed_devices_workloads_.push_back(std::move(pending));
                }
                it = devices_.erase(it);
            } else if (!owner->is_initialized()) {
                it = devices_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void update_count() {
        std::size_t count = 0;
        for (const auto& [_, device_workloads] : devices_) {
            count += device_workloads.pending.size();
        }
        num_pending_.store(count, std::memory_order_relaxed);
    }

    std::mutex mutex_;
    std::unordered_map<const MeshDevice*, DeviceWorkloads> devices_;
    std::vector<PendingWorkload> destroyed_devices_workloads_;
    std::atomic<std::size_t> num_pending_ = 0;
};

// Never destroyed: held workloads must not be released during static destruction, after Metal may have torn down.
UncachedWorkloads& uncached_workloads() {
    static auto* instance = new UncachedWorkloads();
    return *instance;
}

}  // namespace

void retire_uncached_workload(MeshDevice& mesh_device, MeshEvent completion, CachedProgramFactory&& workload) {
    uncached_workloads().retire(mesh_device, std::move(completion), std::move(workload));
}

void release_completed_uncached_workloads(MeshDevice& mesh_device) {
    uncached_workloads().release_completed(mesh_device);
}

void drain_uncached_workloads(MeshDevice& mesh_device) { uncached_workloads().drain(mesh_device); }

std::size_t num_pending_uncached_workloads(const MeshDevice& mesh_device) {
    return uncached_workloads().num_pending(mesh_device);
}

}  // namespace ttnn::device_operation::detail
