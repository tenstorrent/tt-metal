// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>

#include <algorithm>
#include <mutex>
#include <utility>

#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/addressed_allocation/cross_allocator_placement.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_sharding_args_impl.hpp"
#include "impl/device/device_impl.hpp"

namespace tt::tt_metal::experimental::addressed_allocation {

BufferShardingArgs& set_allocation_address(BufferShardingArgs& args, DeviceAddr address) {
    TT_FATAL(
        args.impl().per_core_allocation_addresses_.empty(),
        "A buffer takes one address on every bank or one per core, not both");
    args.impl().allocation_address_ = address;
    return args;
}

std::optional<DeviceAddr> get_allocation_address(const BufferShardingArgs& args) {
    return args.impl().allocation_address_;
}

BufferShardingArgs& set_per_core_allocation_addresses(
    BufferShardingArgs& args, std::unordered_map<CoreCoord, DeviceAddr> addresses) {
    TT_FATAL(
        !args.impl().allocation_address_.has_value(),
        "A buffer takes one address on every bank or one per core, not both");
    TT_FATAL(
        !addresses.empty(),
        "An empty map gives no core an address. Set none for first fit, or one for each core of the shard grid");
    args.impl().per_core_allocation_addresses_ = std::move(addresses);
    return args;
}

const std::unordered_map<CoreCoord, DeviceAddr>& get_per_core_allocation_addresses(const BufferShardingArgs& args) {
    return args.impl().per_core_allocation_addresses_;
}

}  // namespace tt::tt_metal::experimental::addressed_allocation

namespace tt::tt_metal {

std::mutex& cross_allocator_placement_mutex() {
    static std::mutex mutex;
    return mutex;
}

CrossAllocatorPlacement::CrossAllocatorPlacement(IDevice& device, const AllocatorImpl* own) :
    lock_(cross_allocator_placement_mutex()) {
    std::vector<Device*> chips;
    if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(&device)) {
        chips = mesh->impl().get_devices();
    } else {
        chips.push_back(&dynamic_cast<Device&>(device));
    }
    auto add = [&](const AllocatorImpl* allocator, std::optional<int> mesh_id) {
        const auto is_it = [&](const AllocatorImpl::OtherAllocator& other) { return other.allocator == allocator; };
        if (allocator != own && std::none_of(others_.begin(), others_.end(), is_it)) {
            others_.push_back({.allocator = allocator, .mesh_id = mesh_id});
        }
    };
    for (Device* chip : chips) {
        add(chip->allocator_impl().get(), std::nullopt);
        for (const auto& listed : chip->meshes()) {
            auto mesh = listed.lock();
            if (mesh == nullptr) {
                continue;
            }
            // Kept until the lock is released: dropping a last reference closes the mesh, which takes the lock.
            const auto& impl = meshes_.emplace_back(std::move(mesh))->impl();
            if (!impl.has_allocator()) {
                continue;
            }
            TT_FATAL(
                impl.get_active_sub_device_manager_id() == impl.get_default_sub_device_manager_id(),
                "Allocation at a given address does not support a loaded sub-device manager");
            add(impl.allocator_impl().get(), impl.id());
        }
    }
}

}  // namespace tt::tt_metal
