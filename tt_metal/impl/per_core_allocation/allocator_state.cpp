// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>
#include <tt_stl/assert.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "impl/addressed_allocation/spanning_meshes.hpp"
#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal::experimental::per_core_allocation {

namespace {

// L1 on a chip is tracked by the chip's own allocator and by the allocator of every MeshDevice spanning
// it (the root mesh and its submeshes), which holds mesh-level persistent L1 (e.g. PrefetcherPipe) and
// buffers created directly on that MeshDevice. The chip's own allocator comes first in `allocators`;
// `meshes` keeps the MeshDevices, and so their allocators, alive while a query reads them.
struct HybridAllocators {
    std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes;
    std::vector<const AllocatorImpl*> allocators;
};

HybridAllocators hybrid_allocators(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    std::string_view query) {
    // is_local bounds-checks through a noexcept contains(), which terminates rather than throws on a rank mismatch.
    TT_FATAL(
        device_coord.dims() == mesh_device.shape().dims(),
        "{}: device {} has {} dimensions, but mesh shape {} has {}",
        query,
        device_coord,
        device_coord.dims(),
        mesh_device.shape(),
        mesh_device.shape().dims());
    TT_FATAL(mesh_device.impl().is_local(device_coord), "{}: device {} is not local", query, device_coord);
    IDevice* device = mesh_device.impl().get_device(device_coord);
    HybridAllocators spanning{.allocators = {device->allocator_impl().get()}};
    TT_FATAL(
        spanning.allocators.front()->get_config().allocator_mode == AllocatorMode::HYBRID,
        "{} requires AllocatorMode::HYBRID when opening the device",
        query);

    spanning.meshes = meshes_spanning_device(mesh_device, device, query);
    for (const auto& mesh : spanning.meshes) {
        spanning.allocators.push_back(mesh->allocator_impl().get());
    }
    return spanning;
}

void check_has_l1_bank(const AllocatorImpl& device_allocator, const CoreCoord& core, std::string_view query) {
    TT_FATAL(
        device_allocator.find_bank_ids(BufferType::L1, core) != nullptr,
        "{}: core {} has no L1 bank",
        query,
        core.str());
}

// The lockstep ranges of each of `allocators`, read once for every core a query covers.
std::vector<AddressRanges> lockstep_ranges(const std::vector<const AllocatorImpl*>& allocators) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    std::vector<AddressRanges> ranges;
    ranges.reserve(allocators.size());
    for (const AllocatorImpl* allocator : allocators) {
        ranges.push_back(allocator->get_l1_allocated_ranges(AllocatorID{0}));
    }
    return ranges;
}

AddressRanges occupied_ranges(
    const std::vector<const AllocatorImpl*>& allocators,
    const std::vector<AddressRanges>& lockstep,
    const CoreCoord& core) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    check_has_l1_bank(*allocators.front(), core, "get_l1_occupied_ranges");

    AddressRanges ranges;
    auto append = [&ranges](const AddressRanges& more) { ranges.insert(ranges.end(), more.begin(), more.end()); };
    for (size_t index = 0; index < allocators.size(); index++) {
        const AllocatorImpl* allocator = allocators[index];
        append(allocator->persistent_l1().occupied_ranges(core));
        const auto* bank_ids = allocator->find_bank_ids(BufferType::L1, core);
        if (bank_ids == nullptr) {
            continue;
        }
        append(lockstep[index]);
        // Same bank the per-core allocation path uses for this core.
        append(allocator->get_l1_allocated_ranges(AllocatorID{bank_ids->front() + 1}));
    }
    std::sort(ranges.begin(), ranges.end());

    AddressRanges merged;
    for (const auto& [start, end] : ranges) {
        if (!merged.empty() && start <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, end);
        } else {
            merged.emplace_back(start, end);
        }
    }
    return merged;
}

L1Allocation to_allocation(const AllocatorImpl::Occupant& occupant) {
    using Kind = AllocatorImpl::Occupant::Kind;
    L1Allocation allocation{
        .start = occupant.begin,
        .end = occupant.end,
        .allocator_id = occupant.allocator_id,
        .buffer_id = occupant.buffer_id};
    switch (occupant.kind) {
        case Kind::Lockstep: allocation.kind = L1AllocationKind::Lockstep; break;
        case Kind::Mirrored: allocation.kind = L1AllocationKind::MeshBufferMirror; break;
        case Kind::PerCore: allocation.kind = L1AllocationKind::PerCore; break;
        case Kind::Persistent: allocation.kind = L1AllocationKind::Persistent; break;
    }
    return allocation;
}

constexpr DeviceAddr kEverywhere = std::numeric_limits<DeviceAddr>::max();

// The lockstep allocations of each of `allocators`, read once for every core a query covers.
std::vector<std::vector<AllocatorImpl::Occupant>> lockstep_occupants(
    const std::vector<const AllocatorImpl*>& allocators) {
    std::vector<std::vector<AllocatorImpl::Occupant>> occupants;
    occupants.reserve(allocators.size());
    for (const AllocatorImpl* allocator : allocators) {
        occupants.push_back(allocator->get_lockstep_l1_occupants(0, kEverywhere));
    }
    return occupants;
}

std::vector<L1Allocation> allocations(
    const std::vector<const AllocatorImpl*>& allocators,
    const std::vector<std::vector<AllocatorImpl::Occupant>>& lockstep,
    const CoreCoord& core) {
    using Kind = AllocatorImpl::Occupant::Kind;
    check_has_l1_bank(*allocators.front(), core, "get_l1_allocations");

    std::vector<L1Allocation> found;
    // The device allocator's mirrors by MeshBuffer, so the mesh allocator's record of each is not reported again. A
    // range a mesh allocator holds without a buffer (as synchronize_allocator_state restores them) matches none.
    std::unordered_map<size_t, size_t> mirrors;
    for (const auto& occupant : lockstep.front()) {
        if (occupant.kind == Kind::Mirrored) {
            mirrors.emplace(occupant.buffer_id.value(), found.size());
        }
        found.push_back(to_allocation(occupant));
    }
    for (const auto& occupant : allocators.front()->get_core_l1_occupants(0, kEverywhere, core)) {
        found.push_back(to_allocation(occupant));
    }
    for (size_t index = 1; index < allocators.size(); index++) {
        const AllocatorImpl& mesh_allocator = *allocators[index];
        // Its bank allocators reach this core only if the core has a bank there; persistent L1 does regardless.
        if (mesh_allocator.has_bank(BufferType::L1, core)) {
            for (const auto& occupant : lockstep[index]) {
                if (occupant.buffer_id.has_value()) {
                    const auto mirror = mirrors.find(*occupant.buffer_id);
                    if (mirror != mirrors.end() && found[mirror->second].start == occupant.begin &&
                        found[mirror->second].end == occupant.end) {
                        continue;
                    }
                }
                found.push_back(to_allocation(occupant));
            }
        }
        for (const auto& occupant : mesh_allocator.get_core_l1_occupants(0, kEverywhere, core)) {
            found.push_back(to_allocation(occupant));
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const L1Allocation& lhs, const L1Allocation& rhs) {
        return lhs.start < rhs.start;
    });
    return found;
}

}  // namespace

AddressRanges get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const CoreCoord& core) {
    const HybridAllocators spanning = hybrid_allocators(mesh_device, device_coord, "get_l1_occupied_ranges");
    return occupied_ranges(spanning.allocators, lockstep_ranges(spanning.allocators), core);
}

std::unordered_map<CoreCoord, AddressRanges> get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const HybridAllocators spanning = hybrid_allocators(mesh_device, device_coord, "get_l1_occupied_ranges");
    const auto& allocators = spanning.allocators;
    const std::vector<AddressRanges> lockstep = lockstep_ranges(allocators);
    const AllocatorImpl& device_allocator = *allocators.front();
    std::unordered_map<CoreCoord, AddressRanges> ranges_by_core;
    for (uint32_t bank_id = 0; bank_id < device_allocator.get_num_banks(BufferType::L1); bank_id++) {
        const CoreCoord core = device_allocator.get_logical_core_from_bank_id(bank_id);
        if (!ranges_by_core.contains(core)) {
            ranges_by_core.emplace(core, occupied_ranges(allocators, lockstep, core));
        }
    }
    return ranges_by_core;
}

std::vector<L1Allocation> get_l1_allocations(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const CoreCoord& core) {
    const HybridAllocators spanning = hybrid_allocators(mesh_device, device_coord, "get_l1_allocations");
    return allocations(spanning.allocators, lockstep_occupants(spanning.allocators), core);
}

std::unordered_map<CoreCoord, std::vector<L1Allocation>> get_l1_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const HybridAllocators spanning = hybrid_allocators(mesh_device, device_coord, "get_l1_allocations");
    const auto& allocators = spanning.allocators;
    const auto lockstep = lockstep_occupants(allocators);
    const AllocatorImpl& device_allocator = *allocators.front();
    std::unordered_map<CoreCoord, std::vector<L1Allocation>> allocations_by_core;
    for (uint32_t bank_id = 0; bank_id < device_allocator.get_num_banks(BufferType::L1); bank_id++) {
        const CoreCoord core = device_allocator.get_logical_core_from_bank_id(bank_id);
        if (!allocations_by_core.contains(core)) {
            allocations_by_core.emplace(core, allocations(allocators, lockstep, core));
        }
    }
    return allocations_by_core;
}

}  // namespace tt::tt_metal::experimental::per_core_allocation
