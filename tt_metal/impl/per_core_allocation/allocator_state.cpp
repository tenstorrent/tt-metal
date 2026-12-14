// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>

#include <algorithm>
#include <string_view>
#include <unordered_set>
#include <tt_stl/assert.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/allocator/l1_allocation_recorder.hpp"

namespace tt::tt_metal::experimental::per_core_allocation {

namespace {

// L1 on a chip is tracked by the chip's own allocator, which comes first, and by the allocator of every
// MeshDevice spanning it (the root mesh and its submeshes), which holds mesh-level persistent L1 (e.g.
// PrefetcherPipe) and buffers created directly on that MeshDevice.
std::vector<const AllocatorImpl*> l1_allocators(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    std::string_view caller,
    bool require_hybrid) {
    TT_FATAL(mesh_device.impl().is_local(device_coord), "{}: device {} is not local", caller, device_coord);
    IDevice* device = mesh_device.impl().get_device(device_coord);
    std::vector<const AllocatorImpl*> allocators{device->allocator_impl().get()};
    TT_FATAL(
        !require_hybrid || allocators.front()->get_config().allocator_mode == AllocatorMode::HYBRID,
        "{} requires AllocatorMode::HYBRID when opening the device",
        caller);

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
                caller);
            allocators.push_back(mesh.allocator_impl().get());
        }
        for (const auto& submesh : mesh.get_submeshes()) {
            self(*submesh, self);
        }
    };
    visit(*root, visit);
    return allocators;
}

AddressRanges occupied_ranges(const std::vector<const AllocatorImpl*>& allocators, const CoreCoord& core) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    TT_FATAL(
        allocators.front()->find_bank_ids(BufferType::L1, core) != nullptr,
        "get_l1_occupied_ranges: core {} has no L1 bank",
        core.str());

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

}  // namespace

AddressRanges get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const CoreCoord& core) {
    return occupied_ranges(l1_allocators(mesh_device, device_coord, "get_l1_occupied_ranges", true), core);
}

std::unordered_map<CoreCoord, AddressRanges> get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const auto allocators = l1_allocators(mesh_device, device_coord, "get_l1_occupied_ranges", true);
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

void start_l1_allocation_recording() { l1_allocation_recorder::start(); }

void stop_l1_allocation_recording() { l1_allocation_recorder::stop(); }

std::vector<L1AllocationEvent> get_l1_allocation_events(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const auto allocators = l1_allocators(mesh_device, device_coord, "get_l1_allocation_events", false);
    const uint64_t device_allocator_id = allocators.front()->l1_recorder_id();
    std::unordered_set<uint64_t> allocator_ids;
    for (const AllocatorImpl* allocator : allocators) {
        allocator_ids.insert(allocator->l1_recorder_id());
    }

    std::vector<L1AllocationEvent> events;
    for (const auto& record : l1_allocation_recorder::records()) {
        if (!allocator_ids.contains(record.allocator_id)) {
            continue;
        }
        events.push_back(L1AllocationEvent{
            .sequence = record.sequence,
            .allocator_id = record.allocator_id,
            .from_mesh_allocator = record.allocator_id != device_allocator_id,
            .device_coord = device_coord,
            .core = record.core,
            .address = record.address,
            .size = record.size,
            .kind = record.kind,
            .buffer_type = record.buffer_type,
            .placement = record.placement,
            .bottom_up = record.bottom_up,
        });
    }
    return events;
}

}  // namespace tt::tt_metal::experimental::per_core_allocation
