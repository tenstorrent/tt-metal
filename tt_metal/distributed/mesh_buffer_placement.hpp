// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::distributed {

// The ranks that drive a mesh's devices between them (MeshDeviceImpl::coowner_ranks and coowner_context).
struct MeshCoOwners {
    const std::vector<int>& ranks;
    const multihost::DistributedContext& context;
};

// The backing buffer of a MeshBuffer that allocates one lockstep address on its devices, placed by the mesh's
// allocator clear of what its devices hold and, with `coowners`, what the other co-owning ranks' devices hold.
// MeshBuffer::create calls it with the mesh's own co-owners.
std::shared_ptr<Buffer> allocate_lockstep_backing_buffer(
    MeshDevice& mesh_device, const DeviceLocalBufferConfig& config, DeviceAddr size, const MeshCoOwners* coowners);

// The Buffers of the per-core MeshBuffer `mesh_buffer_id`, one on each device this rank drives, each placed by its own
// device's allocator. At caller-given addresses with `coowners`, they are kept only if every co-owner placed the same
// request; otherwise each of them throws. First fit asks no other rank. MeshBuffer::create calls it
// with the mesh's own co-owners when the request has addresses.
std::vector<std::pair<MeshCoordinate, std::shared_ptr<Buffer>>> allocate_per_core_device_buffers(
    MeshDevice& mesh_device,
    const DeviceLocalBufferConfig& config,
    DeviceAddr size,
    size_t mesh_buffer_id,
    const MeshCoOwners* coowners);

}  // namespace tt::tt_metal::distributed
