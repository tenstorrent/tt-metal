// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>

#include <algorithm>
#include <limits>
#include <string_view>
#include <tt_stl/assert.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal::experimental::per_core_allocation {

namespace {

// L1 on a chip is tracked by the chip's own allocator and by the allocator of every MeshDevice spanning
// it (the root mesh and its submeshes), which holds mesh-level persistent L1 (e.g. PrefetcherPipe) and
// buffers created directly on that MeshDevice. The chip's own allocator comes first.
std::vector<const AllocatorImpl*> hybrid_allocators(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    std::string_view query) {
    TT_FATAL(mesh_device.impl().is_local(device_coord), "{}: device {} is not local", query, device_coord);
    IDevice* device = mesh_device.impl().get_device(device_coord);
    std::vector<const AllocatorImpl*> allocators{device->allocator_impl().get()};
    TT_FATAL(
        allocators.front()->get_config().allocator_mode == AllocatorMode::HYBRID,
        "{} requires AllocatorMode::HYBRID when opening the device",
        query);

    const distributed::MeshDevice* root = &mesh_device;
    while (root->get_parent_mesh()) {
        root = root->get_parent_mesh().get();
    }
    auto visit = [&](const distributed::MeshDevice& mesh, auto& self) -> void {
        const auto devices = mesh.get_devices();
        // An uninitialized mesh (e.g. the parent from create_unit_meshes) has no allocator.
        if (mesh.is_initialized() && std::find(devices.begin(), devices.end(), device) != devices.end()) {
            // Sub-device allocators own L1 that none of these allocators reports.
            TT_FATAL(
                mesh.get_active_sub_device_manager_id() == mesh.get_default_sub_device_manager_id(),
                "{} does not support a loaded sub-device manager",
                query);
            allocators.push_back(mesh.allocator_impl().get());
        }
        for (const auto& submesh : mesh.get_submeshes()) {
            self(*submesh, self);
        }
    };
    visit(*root, visit);
    return allocators;
}

void check_has_l1_bank(const AllocatorImpl& device_allocator, const CoreCoord& core, std::string_view query) {
    TT_FATAL(
        device_allocator.find_bank_ids(BufferType::L1, core) != nullptr,
        "{}: core {} has no L1 bank",
        query,
        core.str());
}

AddressRanges occupied_ranges(const std::vector<const AllocatorImpl*>& allocators, const CoreCoord& core) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    check_has_l1_bank(*allocators.front(), core, "get_l1_occupied_ranges");

    AddressRanges ranges;
    auto append = [&ranges](const AddressRanges& more) { ranges.insert(ranges.end(), more.begin(), more.end()); };
    for (const AllocatorImpl* allocator : allocators) {
        append(allocator->persistent_l1().occupied_ranges(core));
        const auto* bank_ids = allocator->find_bank_ids(BufferType::L1, core);
        if (bank_ids == nullptr) {
            continue;
        }
        append(allocator->get_l1_allocated_ranges(AllocatorID{0}));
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

L1Allocation to_allocation(const AllocatorImpl::L1Occupant& occupant) {
    using Kind = AllocatorImpl::L1Occupant::Kind;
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
        case Kind::CoOwnerPerCore: TT_THROW("An allocator's own L1 holds no co-owning rank's allocation");
    }
    return allocation;
}

std::vector<L1Allocation> allocations(const std::vector<const AllocatorImpl*>& allocators, const CoreCoord& core) {
    using Kind = AllocatorImpl::L1Occupant::Kind;
    check_has_l1_bank(*allocators.front(), core, "get_l1_allocations");
    const std::vector<CoreCoord> cores{core};
    constexpr DeviceAddr kEverywhere = std::numeric_limits<DeviceAddr>::max();

    std::vector<L1Allocation> found;
    // The device allocator's mirrors by address, so the MeshBuffer allocation each mirrors names it instead of being
    // reported again.
    std::unordered_map<DeviceAddr, size_t> mirrors;
    for (const auto& occupant : allocators.front()->get_l1_occupants(0, kEverywhere, cores)) {
        if (occupant.kind == Kind::Mirrored) {
            mirrors.emplace(occupant.begin, found.size());
        }
        found.push_back(to_allocation(occupant));
    }
    for (size_t index = 1; index < allocators.size(); index++) {
        const AllocatorImpl& mesh_allocator = *allocators[index];
        // Its bank allocators reach this core only if the core has a bank there; persistent L1 does regardless.
        const bool has_bank = mesh_allocator.find_bank_ids(BufferType::L1, core) != nullptr;
        for (const auto& occupant : mesh_allocator.get_l1_occupants(0, kEverywhere, cores)) {
            if (occupant.kind == Kind::Lockstep) {
                const auto mirror = mirrors.find(occupant.begin);
                if (mirror != mirrors.end()) {
                    found[mirror->second].buffer_id = occupant.buffer_id;
                    continue;
                }
            }
            if (!has_bank && occupant.kind != Kind::Persistent) {
                continue;
            }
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
    return occupied_ranges(hybrid_allocators(mesh_device, device_coord, "get_l1_occupied_ranges"), core);
}

std::unordered_map<CoreCoord, AddressRanges> get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const auto allocators = hybrid_allocators(mesh_device, device_coord, "get_l1_occupied_ranges");
    const AllocatorImpl& device_allocator = *allocators.front();
    std::unordered_map<CoreCoord, AddressRanges> ranges_by_core;
    for (uint32_t bank_id = 0; bank_id < device_allocator.get_num_banks(BufferType::L1); bank_id++) {
        const CoreCoord core = device_allocator.get_logical_core_from_bank_id(bank_id);
        if (!ranges_by_core.contains(core)) {
            ranges_by_core.emplace(core, occupied_ranges(allocators, core));
        }
    }
    return ranges_by_core;
}

std::vector<L1Allocation> get_l1_allocations(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const CoreCoord& core) {
    return allocations(hybrid_allocators(mesh_device, device_coord, "get_l1_allocations"), core);
}

std::unordered_map<CoreCoord, std::vector<L1Allocation>> get_l1_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const auto allocators = hybrid_allocators(mesh_device, device_coord, "get_l1_allocations");
    const AllocatorImpl& device_allocator = *allocators.front();
    std::unordered_map<CoreCoord, std::vector<L1Allocation>> allocations_by_core;
    for (uint32_t bank_id = 0; bank_id < device_allocator.get_num_banks(BufferType::L1); bank_id++) {
        const CoreCoord core = device_allocator.get_logical_core_from_bank_id(bank_id);
        if (!allocations_by_core.contains(core)) {
            allocations_by_core.emplace(core, allocations(allocators, core));
        }
    }
    return allocations_by_core;
}

}  // namespace tt::tt_metal::experimental::per_core_allocation
