// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The cache of freed tensor buffers of a MeshDevice (TT_METAL_MESH_BUFFER_CACHE_MB > 0; off by default): DRAM
// interleaved tensor buffers whose last reference went are kept allocated and handed to the next tensor of the same
// size and page size, skipping the allocator and the MeshBuffer / Buffer construction for eager code that allocates
// an output per operation. An allocation of a tensor buffer that runs out of memory empties it by itself; a caller
// recovering from an out-of-memory error elsewhere (another kind of buffer) empties it with this.

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

// Frees every buffer the cache of `mesh_device` holds (a no-op when the cache is off).
void ClearMeshBufferCache(distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal::experimental
