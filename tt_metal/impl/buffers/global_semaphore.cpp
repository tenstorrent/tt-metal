// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/global_semaphore.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "global_semaphore_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/dispatch/host_device_transfer.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "distributed/mesh_device_impl.hpp"
#include <tt_stl/reflection.hpp>
#include "impl/context/metal_env_impl.hpp"
#include "impl/debug/inspector/inspector.hpp"

namespace tt::tt_metal {

// GlobalSemaphoreImpl implementation

GlobalSemaphoreImpl::GlobalSemaphoreImpl(
    distributed::MeshCommandQueue& mesh_cq,
    CoreRangeSet cores,
    std::optional<uint32_t> initial_value,
    BufferType buffer_type) :
    device_{mesh_cq.device()}, cores_{std::move(cores)} {
    this->setup_buffer(initial_value, buffer_type, std::nullopt, mesh_cq);
}

GlobalSemaphoreImpl::GlobalSemaphoreImpl(
    distributed::MeshCommandQueue& mesh_cq,
    CoreRangeSet cores,
    std::optional<uint32_t> initial_value,
    BufferType buffer_type,
    uint64_t address) :
    device_{mesh_cq.device()}, cores_{std::move(cores)} {
    this->setup_buffer(initial_value, buffer_type, address, mesh_cq);
}

GlobalSemaphoreImpl::GlobalSemaphoreImpl(
    distributed::MeshDevice* device, CoreRangeSet cores, std::optional<distributed::MeshCoordinate> device_coord) :
    device_{device}, cores_{std::move(cores)}, device_coord_{std::move(device_coord)} {}

GlobalSemaphoreImpl GlobalSemaphoreImpl::create_per_core(
    distributed::MeshCommandQueue& mesh_cq,
    CoreRangeSet cores,
    std::optional<uint32_t> initial_value,
    const std::optional<distributed::MeshCoordinate>& device_coord) {
    auto* mesh_device = mesh_cq.device();
    // Checked the same way on every rank, before anything is reserved or shared.
    TT_FATAL(cores.num_cores() > 0, "CoreRangeSet must have at least one core");
    if (device_coord.has_value()) {
        TT_FATAL(
            distributed::MeshCoordinateRange(mesh_device->shape()).contains(*device_coord),
            "Per-core global semaphore: device {} is outside the mesh",
            *device_coord);
    }

    GlobalSemaphoreImpl impl(mesh_device, std::move(cores), device_coord);

    // Read the mode through the mesh's own context, as the allocation below resolves it.
    if (!mesh_device->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid()) {
        // No per-core L1 without the hybrid allocator: the buffer is the lockstep one every global semaphore has.
        // device_coord_ still limits the writes to its device.
        impl.setup_buffer(initial_value, BufferType::L1, std::nullopt, mesh_cq);
        return impl;
    }

    const uint32_t num_cores = impl.cores_.num_cores();
    auto shard_parameters = ShardSpecBuffer(impl.cores_, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_cores, 1});
    BufferShardingArgs sharding_args(std::move(shard_parameters), TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(sharding_args, true);
    const distributed::ReplicatedBufferConfig replicated_config{.size = num_cores * sizeof(uint32_t)};
    const distributed::DeviceLocalBufferConfig device_local_config{
        .page_size = sizeof(uint32_t),
        .buffer_type = BufferType::L1,
        .sharding_args = std::move(sharding_args),
    };

    // The co-owners' context exists, on every rank, only when several MPI ranks each drive a device of the mesh.
    const auto& context = mesh_device->impl().coowner_context();
    if (!device_coord.has_value()) {
        // A common address on every device needs every device's free L1, and this rank sees only its own devices.
        // The co-owners' context exists on every rank sharing the mesh, so they all stop here together.
        TT_FATAL(
            context == nullptr,
            "A per-core global semaphore on every device of the mesh is not supported on a mesh that several MPI "
            "ranks share. Pass a device coordinate to place it on one device, or create a lockstep GlobalSemaphore.");
        // Without that context a device can still belong to another rank: one other rank drives the whole mesh.
        for (const auto& coord : distributed::MeshCoordinateRange(mesh_device->shape())) {
            TT_FATAL(
                mesh_device->impl().is_local(coord),
                "Per-core global semaphore: this process does not drive device {} of the mesh. Without a device "
                "coordinate the semaphore can only be created by the process that drives every device of the mesh.",
                coord);
        }
        impl.buffer_ = experimental::per_core_allocation::create_at_common_address(
            replicated_config, device_local_config, mesh_device, std::nullopt);
        Inspector::global_semaphore_created(impl.buffer_.get(), impl.cores_);
        if (initial_value.has_value()) {
            impl.reset_semaphore_value(initial_value.value(), mesh_cq);
        }
        return impl;
    }

    const bool device_is_local = mesh_device->impl().is_local(*device_coord);
    // A lockstep buffer is no way out here: on a process that drives no device it has address 0, which is not the
    // address the driving process reserved. So this process cannot learn the address, and it fails.
    TT_FATAL(
        device_is_local || context != nullptr,
        "Per-core global semaphore: this process does not drive device {}, and it cannot learn the address from the "
        "process that does. The address is only shared between MPI ranks that each drive a device of the mesh. "
        "Create the semaphore only on the rank that drives the device.",
        *device_coord);

    // Sent in place of the address when the owner failed, so that the co-owners fail too instead of waiting.
    constexpr uint32_t allocation_failed = std::numeric_limits<uint32_t>::max();
    uint32_t local_address = 0;
    std::exception_ptr failure;
    if (device_is_local) {
        try {
            impl.buffer_ = experimental::per_core_allocation::create_at_common_address(
                replicated_config, device_local_config, mesh_device, device_coord);
            local_address = static_cast<uint32_t>(impl.buffer_->address());
            Inspector::global_semaphore_created(impl.buffer_.get(), impl.cores_, device_coord);
            // The initial value is written before the address is shared, so that a failed write also reaches the
            // co-owners. The blocking write takes no call that the other ranks would have to join.
            if (initial_value.has_value()) {
                impl.reset_semaphore_value(initial_value.value(), mesh_cq);
            }
        } catch (...) {
            failure = std::current_exception();
            local_address = allocation_failed;
            // Frees the L1 if the allocation succeeded and the write failed.
            impl.buffer_ = nullptr;
        }
    }
    // Only a rank driving the device knows the address. The others send 0, so the maximum is that address.
    uint32_t shared_address = local_address;
    if (context) {
        context->all_reduce(
            ttsl::Span<uint32_t>(&local_address, 1),
            ttsl::Span<uint32_t>(&shared_address, 1),
            distributed::multihost::ReduceOp::MAX);
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    TT_FATAL(
        shared_address != allocation_failed,
        "The rank driving device {} failed to create the per-core global semaphore.",
        *device_coord);
    if (context) {
        // Checked on every rank sharing the mesh, the rank that allocated included, so that they all fail together.
        // 0 means no rank reserved L1: no rank drives the device, or graph capture intercepted the allocation.
        TT_FATAL(
            shared_address != 0,
            "No rank sharing the mesh allocated the per-core global semaphore on device {}.",
            *device_coord);
    }
    if (!device_is_local) {
        // This rank holds no buffer: there is nothing for it to report or to write.
        impl.remote_address_ = shared_address;
    }
    return impl;
}

distributed::MeshDevice& GlobalSemaphoreImpl::device() const { return *device_; }

const CoreRangeSet& GlobalSemaphoreImpl::cores() const { return cores_; }

BufferType GlobalSemaphoreImpl::buffer_type() const {
    return buffer_ != nullptr ? buffer_->device_local_config().buffer_type : BufferType::L1;
}

DeviceAddr GlobalSemaphoreImpl::address() const { return buffer_ != nullptr ? buffer_->address() : remote_address_; }

void GlobalSemaphoreImpl::reset_semaphore_value(uint32_t reset_value, distributed::MeshCommandQueue& mesh_cq) const {
    // Blocking write here to ensure that Global Semaphore reset value lands on
    // each physical device before the next program runs.
    // This is to ensure that cross-chip writes to the Global Semaphore are not
    // lost due to device skew.
    std::vector<uint32_t> host_buffer(cores_.num_cores(), reset_value);
    auto& mesh_device = device();
    TT_FATAL(mesh_cq.device() == &mesh_device, "MeshCommandQueue belongs to a different MeshDevice");
    if (buffer_ == nullptr) {
        // The semaphore lives on a device another MPI rank drives; that rank writes it.
        return;
    }
    const auto& rtoptions = mesh_device.impl().metal_env().get_rtoptions();
    bool using_fast_dispatch = rtoptions.get_fast_dispatch();
    bool using_simulator = rtoptions.get_simulator_enabled();
    if (using_fast_dispatch && !using_simulator) {
        if (device_coord_.has_value()) {
            // Only this device holds the semaphore; the address is not reserved on the others.
            mesh_cq.enqueue_write_shard_to_sub_grid(
                *buffer_, host_buffer.data(), distributed::MeshCoordinateRange(*device_coord_), /*blocking=*/true);
        } else {
            mesh_cq.enqueue_write_mesh_buffer(buffer_, host_buffer.data(), /*blocking=*/true);
        }
    } else {
        for (const auto& coord : distributed::MeshCoordinateRange(mesh_device.shape())) {
            if (!mesh_device.is_local(coord)) {
                continue;
            }
            if (device_coord_.has_value() && coord != *device_coord_) {
                continue;
            }
            tt::tt_metal::slow_dispatch::WriteToBuffer(*buffer_->get_device_buffer(coord), host_buffer);
        }
    }
    Inspector::global_semaphore_reset(buffer_.get(), reset_value);
}

void GlobalSemaphoreImpl::setup_buffer(
    std::optional<uint32_t> initial_value,
    BufferType buffer_type,
    std::optional<uint64_t> address,
    distributed::MeshCommandQueue& mesh_cq) {
    TT_FATAL(
        buffer_type == BufferType::L1 or buffer_type == BufferType::L1_SMALL,
        "Global semaphore can only be created for L1 buffer types");
    TT_FATAL(cores_.num_cores() > 0, "CoreRangeSet must have at least one core");
    uint32_t num_cores = cores_.num_cores();
    auto shard_parameters = ShardSpecBuffer(cores_, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_cores, 1});
    buffer_ = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_cores * sizeof(uint32_t)},
        distributed::DeviceLocalBufferConfig{
            .page_size = sizeof(uint32_t),
            .buffer_type = buffer_type,
            .sharding_args = BufferShardingArgs(std::move(shard_parameters), TensorMemoryLayout::HEIGHT_SHARDED),
        },
        device_,
        address);
    Inspector::global_semaphore_created(buffer_.get(), cores_, device_coord_);

    if (initial_value.has_value()) {
        this->reset_semaphore_value(initial_value.value(), mesh_cq);
    }
}

namespace experimental {
// Forge backdoor API.
GlobalSemaphore CreateGlobalSemaphore(
    distributed::MeshCommandQueue& mesh_cq,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    BufferType buffer_type,
    uint64_t address) {
    // Validate every destination in its selected SRAM region before any constructor can write.
    for (auto* local_device : mesh_cq.device()->get_devices()) {
        const auto& allocator = local_device->allocator_impl();
        const auto footprint = tt::align(sizeof(uint32_t), allocator->get_alignment(BufferType::L1));
        allocator->validate_l1_range(address, footprint, buffer_type);
    }
    return GlobalSemaphore{GlobalSemaphoreImpl{mesh_cq, cores, initial_value, buffer_type, address}};
}

GlobalSemaphore CreateGlobalSemaphore(
    distributed::MeshDevice& device,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    BufferType buffer_type,
    uint64_t address,
    uint8_t cq_id) {
    return CreateGlobalSemaphore(device.mesh_command_queue(cq_id), cores, initial_value, buffer_type, address);
}

namespace per_core_allocation {

GlobalSemaphore CreatePerCoreGlobalSemaphore(
    distributed::MeshCommandQueue& mesh_cq,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    const std::optional<distributed::MeshCoordinate>& device_coord) {
    return GlobalSemaphore{GlobalSemaphoreImpl::create_per_core(mesh_cq, cores, initial_value, device_coord)};
}

GlobalSemaphore CreatePerCoreGlobalSemaphore(
    distributed::MeshDevice& device,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    const std::optional<distributed::MeshCoordinate>& device_coord,
    uint8_t cq_id) {
    return CreatePerCoreGlobalSemaphore(device.mesh_command_queue(cq_id), cores, initial_value, device_coord);
}

}  // namespace per_core_allocation
}  // namespace experimental

// GlobalSemaphore implementation

GlobalSemaphore::GlobalSemaphore(
    distributed::MeshDevice& device,
    CoreRangeSet cores,
    uint32_t initial_value,
    BufferType buffer_type,
    uint8_t cq_id) :
    GlobalSemaphore(device.mesh_command_queue(cq_id), std::move(cores), initial_value, buffer_type) {}

GlobalSemaphore::GlobalSemaphore(
    distributed::MeshCommandQueue& mesh_cq, CoreRangeSet cores, uint32_t initial_value, BufferType buffer_type) :
    GlobalSemaphore{GlobalSemaphoreImpl{mesh_cq, std::move(cores), initial_value, buffer_type}} {}

GlobalSemaphore::GlobalSemaphore(GlobalSemaphoreImpl impl) :
    impl_(std::make_unique<GlobalSemaphoreImpl>(std::move(impl))) {}

GlobalSemaphore::GlobalSemaphore(const GlobalSemaphore& other) :
    impl_(other.impl_ ? std::make_unique<GlobalSemaphoreImpl>(*other.impl_) : nullptr) {}

GlobalSemaphore& GlobalSemaphore::operator=(const GlobalSemaphore& other) {
    if (this != &other) {
        impl_ = other.impl_ ? std::make_unique<GlobalSemaphoreImpl>(*other.impl_) : nullptr;
    }
    return *this;
}

GlobalSemaphore::GlobalSemaphore(GlobalSemaphore&& other) noexcept = default;

GlobalSemaphore& GlobalSemaphore::operator=(GlobalSemaphore&& other) noexcept = default;

GlobalSemaphore::~GlobalSemaphore() = default;

IDevice* GlobalSemaphore::device() const { return &impl().device(); }

GlobalSemaphoreImpl& GlobalSemaphore::impl() {
    TT_FATAL(impl_ != nullptr, "GlobalSemaphore is in a moved-from state.");
    return *impl_;
}

const GlobalSemaphoreImpl& GlobalSemaphore::impl() const {
    TT_FATAL(impl_ != nullptr, "GlobalSemaphore is in a moved-from state.");
    return *impl_;
}

DeviceAddr GlobalSemaphore::address() const { return impl().address(); }

void GlobalSemaphore::reset_semaphore_value(uint32_t reset_value, uint8_t cq_id) const {
    reset_semaphore_value(reset_value, impl().device().mesh_command_queue(cq_id));
}

void GlobalSemaphore::reset_semaphore_value(uint32_t reset_value, distributed::MeshCommandQueue& mesh_cq) const {
    impl().reset_semaphore_value(reset_value, mesh_cq);
}

std::tuple<CoreRangeSet, BufferType> GlobalSemaphore::attribute_values() const {
    return std::make_tuple(impl().cores(), impl().buffer_type());
}

}  // namespace tt::tt_metal

std::ostream& operator<<(std::ostream& os, const tt::tt_metal::GlobalSemaphore& global_semaphore) {
    ttsl::reflection::operator<<(os, global_semaphore);
    return os;
}

namespace std {

std::size_t hash<tt::tt_metal::GlobalSemaphore>::operator()(
    const tt::tt_metal::GlobalSemaphore& global_semaphore) const {
    return ttsl::hash::hash_objects_with_default_seed(global_semaphore.attribute_values());
}

}  // namespace std
