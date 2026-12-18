// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/compiled_program.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace ttnn::device_operation::detail {

namespace {

using tt::tt_metal::program_cache::detail::CachedProgramFactory;
using tt::tt_metal::program_cache::detail::ProgramCacheKey;
using tt::tt_metal::program_cache::detail::ProgramCacheKeyHasher;

class CompiledWorkloads {
public:
    static CompiledWorkloads& instance() {
        static CompiledWorkloads compiled_workloads;
        return compiled_workloads;
    }

    std::shared_ptr<CachedProgramFactory> find(int mesh_device_id, const ProgramCacheKey& key) {
        std::lock_guard lock(mutex_);
        auto device_it = by_device_.find(mesh_device_id);
        if (device_it == by_device_.end()) {
            return nullptr;
        }
        auto it = device_it->second.find(key);
        return it == device_it->second.end() ? nullptr : it->second;
    }

    std::shared_ptr<CachedProgramFactory> insert(
        int mesh_device_id, const ProgramCacheKey& key, std::shared_ptr<CachedProgramFactory> workload) {
        std::lock_guard lock(mutex_);
        auto [it, _] = by_device_[mesh_device_id].try_emplace(key, std::move(workload));
        return it->second;
    }

    void clear(int mesh_device_id) {
        DeviceWorkloads evicted;
        {
            std::lock_guard lock(mutex_);
            auto device_it = by_device_.find(mesh_device_id);
            if (device_it == by_device_.end()) {
                return;
            }
            evicted = std::move(device_it->second);
            by_device_.erase(device_it);
        }
        // Destroy evicted workloads outside the lock.
    }

private:
    using DeviceWorkloads =
        std::unordered_map<ProgramCacheKey, std::shared_ptr<CachedProgramFactory>, ProgramCacheKeyHasher>;

    std::mutex mutex_;
    std::unordered_map<int, DeviceWorkloads> by_device_;
};

}  // namespace

std::shared_ptr<CachedProgramFactory> find_compiled_workload(int mesh_device_id, const ProgramCacheKey& key) {
    return CompiledWorkloads::instance().find(mesh_device_id, key);
}

std::shared_ptr<CachedProgramFactory> register_compiled_workload(
    int mesh_device_id, const ProgramCacheKey& key, std::shared_ptr<CachedProgramFactory> workload) {
    return CompiledWorkloads::instance().insert(mesh_device_id, key, std::move(workload));
}

void clear_compiled_workloads(int mesh_device_id) { CompiledWorkloads::instance().clear(mesh_device_id); }

}  // namespace ttnn::device_operation::detail
