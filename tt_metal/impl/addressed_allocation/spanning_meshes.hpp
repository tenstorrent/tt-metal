// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal {

// The MeshDevices over a chip's L1 besides the chip itself: every initialized mesh in `mesh`'s tree (its root and the
// root's submeshes, recursively) that spans `device`. Each has its own allocator, which holds that mesh's persistent L1
// (e.g. PrefetcherPipe) and the buffers created directly on it. Given `what`, throws, naming it, when one has a
// sub-device manager loaded, whose allocators own L1 none of these allocators reports.
std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes_spanning_device(
    const distributed::MeshDevice& mesh, const IDevice* device, std::optional<std::string_view> what);

// The allocators over the memory of the chip at `device_coord` of `mesh_device`: the chip's own first, then those of
// meshes_spanning_device, which `meshes` keeps alive while a query reads them. Throws, naming `query`, for a coordinate
// with another number of dimensions than the mesh or of a device this rank does not drive.
struct AllocatorsOverChip {
    std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes;
    std::vector<const AllocatorImpl*> allocators;
};
AllocatorsOverChip allocators_over_chip(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    std::string_view query);

// A placement by `own`, the allocator of `device` (a chip, or a MeshDevice and its chips), that has to stay clear of
// what the other allocators over that memory hold. No allocator's lock covers another's memory, so this holds a
// process-wide one: it has to live from before the others are read until `own` holds the range. Otherwise two threads
// placing through a mesh and its submesh could both find a range free and both take it.
//
// Its lock comes before the allocators' and their persistent L1 arenas': make one with none of those held. Every such
// placement in the process waits for it, so nothing done while it lives may wait for another host or take a
// MeshDevice's API lock.
class CrossAllocatorPlacement {
public:
    // `what` as for meshes_spanning_device.
    CrossAllocatorPlacement(IDevice& device, const AllocatorImpl* own, std::optional<std::string_view> what);

    // The chips' own allocators and those of the meshes spanning each chip, without `own`.
    const std::vector<AllocatorImpl::OtherAllocator>& others() const { return others_; }

private:
    // Every mesh of the tree, which keeps the allocators alive. Declared before the lock so that it is released after
    // it: dropping the last reference to a mesh closes it, which waits for the other hosts of a multi-host one.
    std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes_;
    std::lock_guard<std::mutex> lock_;
    std::vector<AllocatorImpl::OtherAllocator> others_;
};

}  // namespace tt::tt_metal
