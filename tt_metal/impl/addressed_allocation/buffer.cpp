// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>

#include <algorithm>
#include <mutex>
#include <string_view>
#include <utility>

#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/addressed_allocation/spanning_meshes.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_sharding_args_impl.hpp"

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

namespace {

// Appends every mesh in `mesh`'s tree to `tree`: its root and the root's submeshes, recursively.
void append_mesh_tree(
    const distributed::MeshDevice& mesh, std::vector<std::shared_ptr<const distributed::MeshDevice>>& tree) {
    const distributed::MeshDevice* root = &mesh;
    while (root->get_parent_mesh()) {
        root = root->get_parent_mesh().get();
    }
    auto visit = [&](const distributed::MeshDevice& node, auto& self) -> void {
        tree.push_back(node.shared_from_this());
        for (const auto& submesh : node.get_submeshes()) {
            self(*submesh, self);
        }
    };
    visit(*root, visit);
}

// Whether `mesh` has an allocator over `device`. Takes `what` as meshes_spanning_device does.
bool spans_device(const distributed::MeshDevice& mesh, const IDevice* device, std::optional<std::string_view> what) {
    const auto devices = mesh.get_devices();
    // An uninitialized mesh (e.g. the parent from create_unit_meshes) has no allocator.
    if (!mesh.is_initialized() || std::find(devices.begin(), devices.end(), device) == devices.end()) {
        return false;
    }
    TT_FATAL(
        !what.has_value() || mesh.get_active_sub_device_manager_id() == mesh.get_default_sub_device_manager_id(),
        "{} does not support a loaded sub-device manager",
        what.value_or(""));
    return true;
}

std::mutex& cross_allocator_placement_mutex() {
    static std::mutex mutex;
    return mutex;
}

}  // namespace

std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes_spanning_device(
    const distributed::MeshDevice& mesh, const IDevice* device, std::optional<std::string_view> what) {
    std::vector<std::shared_ptr<const distributed::MeshDevice>> meshes;
    append_mesh_tree(mesh, meshes);
    std::erase_if(meshes, [&](const auto& node) { return !spans_device(*node, device, what); });
    return meshes;
}

AllocatorsOverChip allocators_over_chip(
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
    AllocatorsOverChip over{
        .meshes = meshes_spanning_device(mesh_device, device, query), .allocators = {device->allocator_impl().get()}};
    for (const auto& mesh : over.meshes) {
        over.allocators.push_back(mesh->allocator_impl().get());
    }
    return over;
}

CrossAllocatorPlacement::CrossAllocatorPlacement(
    IDevice& device, const AllocatorImpl* own, std::optional<std::string_view> what) :
    lock_(cross_allocator_placement_mutex()) {
    std::vector<IDevice*> chips{&device};
    if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(&device)) {
        chips = mesh->get_devices();
        append_mesh_tree(*mesh, meshes_);
    } else if (const auto chip_mesh = device.get_mesh_device()) {
        append_mesh_tree(*chip_mesh, meshes_);
    }
    auto add = [&](const AllocatorImpl* allocator, std::optional<int> mesh_id) {
        const auto is_it = [&](const AllocatorImpl::OtherAllocator& other) { return other.allocator == allocator; };
        if (allocator != own && std::none_of(others_.begin(), others_.end(), is_it)) {
            others_.push_back({.allocator = allocator, .mesh_id = mesh_id});
        }
    };
    for (IDevice* chip : chips) {
        add(chip->allocator_impl().get(), std::nullopt);
        for (const auto& mesh : meshes_) {
            if (spans_device(*mesh, chip, what)) {
                add(mesh->allocator_impl().get(), mesh->id());
            }
        }
    }
}

}  // namespace tt::tt_metal
