// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/compiled_program.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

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
        int mesh_device_id, const ProgramCacheKey& key, const std::shared_ptr<CachedProgramFactory>& workload) {
        std::lock_guard lock(mutex_);
        auto [it, _] = by_device_[mesh_device_id].try_emplace(key, workload);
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

using SubmeshRefs = std::vector<std::pair<int, std::weak_ptr<tt::tt_metal::distributed::MeshDevice>>>;

void collect_submesh_tree(tt::tt_metal::distributed::MeshDevice& mesh_device, SubmeshRefs& submeshes) {
    for (const auto& submesh : mesh_device.get_submeshes()) {
        submeshes.emplace_back(submesh->id(), submesh);
        collect_submesh_tree(*submesh, submeshes);
    }
}

}  // namespace

std::shared_ptr<CachedProgramFactory> find_compiled_workload(int mesh_device_id, const ProgramCacheKey& key) {
    return CompiledWorkloads::instance().find(mesh_device_id, key);
}

std::shared_ptr<CachedProgramFactory> register_compiled_workload(
    int mesh_device_id, const ProgramCacheKey& key, const std::shared_ptr<CachedProgramFactory>& workload) {
    return CompiledWorkloads::instance().insert(mesh_device_id, key, workload);
}

void clear_compiled_workloads(int mesh_device_id) { CompiledWorkloads::instance().clear(mesh_device_id); }

void close_and_clear_compiled_workloads(tt::tt_metal::distributed::MeshDevice& mesh_device) {
    // A mesh that owns its MetalContext closes its submeshes along with itself; otherwise they stay open and keep
    // their compiled workloads.
    SubmeshRefs submeshes;
    collect_submesh_tree(mesh_device, submeshes);
    mesh_device.close();
    clear_compiled_workloads(mesh_device.id());
    for (const auto& [submesh_id, submesh] : submeshes) {
        const auto open_submesh = submesh.lock();
        if (open_submesh == nullptr || !open_submesh->is_initialized()) {
            clear_compiled_workloads(submesh_id);
        }
    }
}

}  // namespace ttnn::device_operation::detail
