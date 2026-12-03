// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "pinned_limit.hpp"

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

// tt_metal internals (this file gets tt_metal's include directories: ../CMakeLists.txt)
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/context/metal_env_impl.hpp"
#include "tt_metal/llrt/rtoptions.hpp"

namespace ttnn::operations::bringup::ds41::moe_block {

size_t pinned_memory_limit(tt::tt_metal::distributed::MeshDevice* mesh) {
    TT_FATAL(mesh != nullptr, "pinned_memory_limit: no mesh device");
    return mesh->impl().metal_env().get_rtoptions().get_pinned_memory_cache_limit_bytes();
}

size_t set_pinned_memory_limit(tt::tt_metal::distributed::MeshDevice* mesh, size_t limit_bytes) {
    TT_FATAL(mesh != nullptr, "set_pinned_memory_limit: no mesh device");
    auto& rt = mesh->impl().metal_env().get_rtoptions();
    const size_t prev = rt.get_pinned_memory_cache_limit_bytes();
    rt.set_pinned_memory_cache_limit_bytes(limit_bytes);
    return prev;
}

}  // namespace ttnn::operations::bringup::ds41::moe_block
