// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/compiled_program.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>

namespace ttnn::device_operation::detail {

using tt::tt_metal::program_cache::detail::CachedProgramFactory;
using tt::tt_metal::program_cache::detail::ProgramCacheKey;
using tt::tt_metal::program_cache::detail::ProgramCacheKeyHasher;

CompiledWorkloads& CompiledWorkloads::instance() {
    static CompiledWorkloads compiled_workloads;
    return compiled_workloads;
}

std::size_t CompiledWorkloads::KeyHasher::operator()(const Key& key) const {
    const std::size_t hash = ProgramCacheKeyHasher{}(key.key);
    return hash ^ (std::hash<int>{}(key.mesh_device_id) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2));
}

std::shared_ptr<CachedProgramFactory> CompiledWorkloads::find(int mesh_device_id, const ProgramCacheKey& key) {
    std::lock_guard lock(mutex_);
    auto it = workloads_.find(Key{mesh_device_id, key});
    return it == workloads_.end() ? nullptr : it->second.lock();
}

void CompiledWorkloads::insert(
    int mesh_device_id, const ProgramCacheKey& key, const std::shared_ptr<CachedProgramFactory>& workload) {
    std::lock_guard lock(mutex_);
    std::erase_if(workloads_, [](const auto& entry) { return entry.second.expired(); });
    // Keeps a live workload recorded by a compile that finished first.
    workloads_.try_emplace(Key{mesh_device_id, key}, workload);
}

}  // namespace ttnn::device_operation::detail
