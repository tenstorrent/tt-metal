// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal {

// The process-wide lock a CrossAllocatorPlacement holds. A chip's list of the meshes over it (Device::meshes()), and
// whether a listed mesh has an allocator and a sub-device manager loaded, change only under it.
// Lock order: a MeshDevice's API lock, this one, an allocator's, its persistent L1 arena's. Under it, no MeshDevice may
// be destroyed, as its close takes the lock, and nothing may wait for another host.
std::mutex& cross_allocator_placement_mutex();

// A placement by `own`, the allocator of `device` (a chip, or a MeshDevice and its chips), that has to stay clear of
// what the other allocators over that memory hold. No allocator's lock covers another's memory, so this holds a
// process-wide one: it has to live from before the others are read until `own` holds the range. Otherwise two threads
// placing through a mesh and its submesh could both find a range free and both take it.
class CrossAllocatorPlacement {
public:
    // Throws when a mesh over one of the chips has a sub-device manager loaded, whose allocators own L1 that none of
    // the others reports.
    CrossAllocatorPlacement(IDevice& device, const AllocatorImpl* own);

    // The chips' own allocators and those of every mesh over a chip that has one, without `own`. A mesh's allocator
    // holds the mesh's persistent L1 (e.g. PrefetcherPipe) and the buffers created directly on the mesh.
    const std::vector<AllocatorImpl::OtherAllocator>& others() const { return others_; }

private:
    // Every mesh over the chips, which keeps the allocators alive. Declared before the lock so that it is released
    // after it: dropping the last reference to a mesh closes it, which takes the lock.
    std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes_;
    std::lock_guard<std::mutex> lock_;
    std::vector<AllocatorImpl::OtherAllocator> others_;
};

}  // namespace tt::tt_metal
