// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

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

}  // namespace tt::tt_metal::distributed
