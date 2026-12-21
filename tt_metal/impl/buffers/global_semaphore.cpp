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
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "global_semaphore_impl.hpp"
#include "impl/buffers/idle_eth_l1_arena.hpp"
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
    distributed::MeshDevice& device,
    const distributed::MeshCoordinateRange& devices,
    CoreRangeSet cores,
    uint32_t initial_value) :
    device_{&device}, cores_{std::move(cores)}, idle_eth_devices_(devices.begin(), devices.end()) {
    TT_FATAL(cores_.num_cores() > 0, "CoreRangeSet must have at least one core");
    auto& env = device.impl().metal_env();
    TT_FATAL(
        !env.get_rtoptions().get_fast_dispatch(),
        "Global semaphores on idle Ethernet cores need slow dispatch (TT_METAL_SLOW_DISPATCH_MODE=1)");
    std::vector<IdleEthCore> eth_cores;
    for (const distributed::MeshCoordinate& coord : idle_eth_devices_) {
        TT_FATAL(
            device.is_local(coord),
            "Global semaphore on idle Ethernet cores of device {}, which this rank does not drive",
            coord);
        const IDevice* local_device = device.impl().get_device(coord);
        const auto inactive = local_device->get_inactive_ethernet_cores();
        for (const CoreCoord& core : corerange_to_cores(cores_)) {
            TT_FATAL(
                inactive.contains(core),
                "Global semaphore core {} is not an idle Ethernet core of device {}",
                core.str(),
                local_device->id());
            eth_cores.push_back({.chip = local_device->id(), .core = core});
        }
    }
    const uint32_t alignment = env.get_hal().get_alignment(HalMemType::L1);
    idle_eth_l1_ = device.impl().idle_eth_l1_arena().allocate(std::move(eth_cores), sizeof(uint32_t), alignment);
    this->reset_semaphore_value(initial_value, device.mesh_command_queue(0));
}

distributed::MeshDevice& GlobalSemaphoreImpl::device() const { return *device_; }

const CoreRangeSet& GlobalSemaphoreImpl::cores() const { return cores_; }

BufferType GlobalSemaphoreImpl::buffer_type() const {
    return idle_eth_l1_ ? BufferType::L1 : buffer_->device_local_config().buffer_type;
}

DeviceAddr GlobalSemaphoreImpl::address() const { return idle_eth_l1_ ? idle_eth_l1_->addr() : buffer_->address(); }

void GlobalSemaphoreImpl::reset_semaphore_value(uint32_t reset_value, distributed::MeshCommandQueue& mesh_cq) const {
    // Blocking write here to ensure that Global Semaphore reset value lands on
    // each physical device before the next program runs.
    // This is to ensure that cross-chip writes to the Global Semaphore are not
    // lost due to device skew.
    std::vector<uint32_t> host_buffer(cores_.num_cores(), reset_value);
    auto& mesh_device = device();
    TT_FATAL(mesh_cq.device() == &mesh_device, "MeshCommandQueue belongs to a different MeshDevice");
    if (idle_eth_l1_) {
        std::vector<uint32_t> word = {reset_value};
        for (const distributed::MeshCoordinate& coord : idle_eth_devices_) {
            IDevice* local_device = mesh_device.impl().get_device(coord);
            for (const CoreCoord& core : corerange_to_cores(cores_)) {
                detail::WriteToDeviceL1(local_device, core, idle_eth_l1_->addr(), word, CoreType::ETH);
            }
        }
        return;
    }
    const auto& rtoptions = mesh_device.impl().metal_env().get_rtoptions();
    bool using_fast_dispatch = rtoptions.get_fast_dispatch();
    bool using_simulator = rtoptions.get_simulator_enabled();
    if (using_fast_dispatch && !using_simulator) {
        mesh_cq.enqueue_write_mesh_buffer(buffer_, host_buffer.data(), /*blocking=*/true);
    } else {
        for (const auto& coord : distributed::MeshCoordinateRange(mesh_device.shape())) {
            if (!mesh_device.is_local(coord)) {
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
    Inspector::global_semaphore_created(buffer_.get(), cores_);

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

GlobalSemaphore CreateIdleEthernetGlobalSemaphore(
    distributed::MeshDevice& device,
    const distributed::MeshCoordinateRange& devices,
    const CoreRangeSet& cores,
    uint32_t initial_value) {
    return GlobalSemaphore{GlobalSemaphoreImpl{device, devices, cores, initial_value}};
}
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
