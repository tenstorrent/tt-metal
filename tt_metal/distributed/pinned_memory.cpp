// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/pinned_memory.hpp>
#include "pinned_memory_impl.hpp"

#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <cstdint>
#include <utility>
#include <unistd.h>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include "mesh_event_impl.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include "impl/dispatch/host_cq.hpp"
#include "llrt/tt_cluster.hpp"
#include <distributed/mesh_device_impl.hpp>
#include <distributed/mesh_device_view_impl.hpp>

namespace tt::tt_metal::experimental {

namespace {

tt::umd::DeviceBufferAccess to_umd_access(PinnedMemoryDeviceAccess access) {
    return access == PinnedMemoryDeviceAccess::ReadOnly ? tt::umd::DeviceBufferAccess::READ_ONLY
                                                        : tt::umd::DeviceBufferAccess::READ_WRITE;
}

}  // namespace

// PinnedMemoryImpl implementation
PinnedMemoryImpl::PinnedMemoryImpl(
    MetalEnvImpl& metal_env,
    ContextId context_id,
    const std::vector<IDevice*>& devices,
    void* host_buffer,
    size_t buffer_size,
    bool map_to_noc,
    PinnedMemoryDeviceAccess access) :
    metal_env_(&metal_env),
    context_id_(context_id),
    buffer_size_(buffer_size),
    map_to_noc_(map_to_noc),
    device_access_(access) {
    initialize_from_devices(devices, host_buffer, buffer_size, map_to_noc, access);
}

PinnedMemoryImpl::~PinnedMemoryImpl() {
    drain_barrier_events();
    release_or_quarantine_device_buffers();
}

PinnedMemoryImpl::PinnedMemoryImpl(PinnedMemoryImpl&& other) noexcept :
    metal_env_(std::exchange(other.metal_env_, nullptr)),
    context_id_(other.context_id_),
    buffer_size_(std::exchange(other.buffer_size_, 0)),
    map_to_noc_(std::exchange(other.map_to_noc_, false)),
    device_access_(std::exchange(other.device_access_, PinnedMemoryDeviceAccess::ReadWrite)),
    use_64bit_address_space_(std::exchange(other.use_64bit_address_space_, false)),
    host_offset_(std::exchange(other.host_offset_, 0)),
    is_mock_(std::exchange(other.is_mock_, false)),
    mock_host_ptr_(std::exchange(other.mock_host_ptr_, nullptr)),
    device_buffers_(std::move(other.device_buffers_)),
    device_to_mmio_map_(std::move(other.device_to_mmio_map_)),
    barrier_events_(std::move(other.barrier_events_)) {}

PinnedMemoryImpl& PinnedMemoryImpl::operator=(PinnedMemoryImpl&& other) noexcept {
    if (this != &other) {
        drain_barrier_events();
        release_or_quarantine_device_buffers();

        metal_env_ = std::exchange(other.metal_env_, nullptr);
        context_id_ = other.context_id_;
        buffer_size_ = std::exchange(other.buffer_size_, 0);
        map_to_noc_ = std::exchange(other.map_to_noc_, false);
        device_access_ = std::exchange(other.device_access_, PinnedMemoryDeviceAccess::ReadWrite);
        use_64bit_address_space_ = std::exchange(other.use_64bit_address_space_, false);
        host_offset_ = std::exchange(other.host_offset_, 0);
        is_mock_ = std::exchange(other.is_mock_, false);
        mock_host_ptr_ = std::exchange(other.mock_host_ptr_, nullptr);
        device_buffers_ = std::move(other.device_buffers_);
        device_to_mmio_map_ = std::move(other.device_to_mmio_map_);
        barrier_events_ = std::move(other.barrier_events_);
    }
    return *this;
}

void PinnedMemoryImpl::initialize_from_devices(
    const std::vector<IDevice*>& devices,
    void* host_buffer,
    size_t buffer_size,
    bool map_to_noc,
    PinnedMemoryDeviceAccess access) {
    if (devices.empty()) {
        throw std::invalid_argument("Cannot create PinnedMemory with empty device list");
    }

    if (buffer_size == 0) {
        throw std::invalid_argument("Buffer size must be greater than 0");
    }

    if (!host_buffer) {
        throw std::invalid_argument(
            "PinnedMemory only supports mapping existing host memory. Use constructor with host_buffer parameter.");
    }

    auto& cluster = metal_env_->get_cluster();

    // Collect all devices and their associated MMIO devices, deduplicating MMIO devices
    std::unordered_map<ChipId, ChipId> device_to_mmio_map;
    std::unordered_set<ChipId> unique_mmio_devices;

    for (IDevice* device : devices) {
        ChipId device_id = device->id();
        ChipId mmio_device_id = cluster.get_associated_mmio_device(device_id);
        device_to_mmio_map[device_id] = mmio_device_id;
        unique_mmio_devices.insert(mmio_device_id);
    }

    // MockChip has no system memory allocator, so there is nothing to map: keep the host pointer and let
    // device/NOC queries return dummies (see get_device_addr / get_noc_addr). Mock only, not
    // is_mock_or_emulated() — SWEmuleChip has a real allocator, and a dummy address
    // would strand the host-facing socket counters an emulated kernel writes back.
    if (cluster.get_target_device_type() == tt::TargetDevice::Mock) {
        is_mock_ = true;
        mock_host_ptr_ = host_buffer;
        host_offset_ = 0;
        device_to_mmio_map_ = std::move(device_to_mmio_map);
        return;
    }

    // Determine system page size and align the host buffer down to page boundary
    size_t page_size = 4096;
    long sys_page = sysconf(_SC_PAGESIZE);
    if (sys_page > 0) {
        page_size = static_cast<size_t>(sys_page);
    }

    uintptr_t host_addr = reinterpret_cast<uintptr_t>(host_buffer);
    uintptr_t aligned_base_addr = host_addr & ~(static_cast<uintptr_t>(page_size) - 1);
    host_offset_ = static_cast<size_t>(host_addr - aligned_base_addr);
    size_t mapped_size = buffer_size + host_offset_;
    void* aligned_host_ptr = reinterpret_cast<void*>(aligned_base_addr);

    // Create one buffer per unique MMIO device, all mapping the same aligned host memory
    std::unordered_map<ChipId, std::unique_ptr<tt::umd::SysmemBuffer>> mmio_buffers;
    if (metal_env_->get_hal().get_supports_64_bit_pcie_addressing()) {
        // On Blackhole, we can use 64-bit address space, so we don't need to use the iATU.
        map_to_noc = false;
        use_64bit_address_space_ = true;
    }

    const uint64_t pcie_tile_local_noc_addr_base = metal_env_->get_hal().get_pcie_tile_local_noc_addr_base();
    for (ChipId mmio_device_id : unique_mmio_devices) {
        const auto map = [&](bool through_iatu) {
            auto buffer = cluster.map_sysmem_buffer(
                mmio_device_id, aligned_host_ptr, mapped_size, through_iatu, to_umd_access(access));
            if (!buffer) {
                throw std::runtime_error(
                    "Failed to create SysmemBuffer for MMIO device " + std::to_string(mmio_device_id));
            }
            return buffer;
        };
        auto buffer = map(map_to_noc);

        // The device addresses this buffer by its IOVA, but below KMD 2.10.0 (64-bit streaming DMA mask) the IOMMU
        // can hand out one the PCIe tile serves itself: writes there never reach the host, and reads return the
        // tile's configuration registers. Map the buffer through the outbound iATU instead, whose output reaches any
        // IOVA. get_noc_addr then returns its iATU address.
        // IOVAs from 2^58 up outside that range stay directly addressed: below KMD 2.10.0 an AMD IOMMU hands out all
        // of its IOVAs from the top of the 64-bit space, those reach the host in practice, and the iATU has too few
        // regions (16 per device) to map every buffer.
        if (use_64bit_address_space_ && buffer->get_iova() + (mapped_size - 1) >= pcie_tile_local_noc_addr_base) {
            log_debug(
                tt::LogMetal,
                "PinnedMemory: IOVA 0x{:x} on device {} is in the PCIe tile's own NoC range; mapping through the iATU",
                buffer->get_iova(),
                mmio_device_id);
            buffer.reset();
            buffer = map(/*through_iatu=*/true);
        }

        mmio_buffers[mmio_device_id] = std::move(buffer);
    }

    device_buffers_ = std::move(mmio_buffers);
    device_to_mmio_map_ = std::move(device_to_mmio_map);
}

tt::umd::SysmemBuffer& PinnedMemoryImpl::get_buffer(ChipId device_id) {
    auto mmio_it = device_to_mmio_map_.find(device_id);
    if (mmio_it == device_to_mmio_map_.end()) {
        throw std::invalid_argument("Device " + std::to_string(device_id) + " not found in PinnedMemory");
    }

    ChipId mmio_device_id = mmio_it->second;
    auto buffer_it = device_buffers_.find(mmio_device_id);
    if (buffer_it == device_buffers_.end()) {
        throw std::invalid_argument(
            "MMIO device " + std::to_string(mmio_device_id) + " buffer not found in PinnedMemory");
    }
    return *buffer_it->second;
}

const tt::umd::SysmemBuffer& PinnedMemoryImpl::get_buffer(ChipId device_id) const {
    auto mmio_it = device_to_mmio_map_.find(device_id);
    if (mmio_it == device_to_mmio_map_.end()) {
        throw std::invalid_argument("Device " + std::to_string(device_id) + " not found in PinnedMemory");
    }

    ChipId mmio_device_id = mmio_it->second;
    auto buffer_it = device_buffers_.find(mmio_device_id);
    if (buffer_it == device_buffers_.end()) {
        throw std::invalid_argument(
            "MMIO device " + std::to_string(mmio_device_id) + " buffer not found in PinnedMemory");
    }
    return *buffer_it->second;
}

void* PinnedMemoryImpl::get_host_ptr() {
    if (is_mock_) {
        return mock_host_ptr_;
    }
    if (device_buffers_.empty()) {
        throw std::runtime_error("No buffers available in PinnedMemory");
    }
    // Return the original (unaligned) host pointer by adjusting from aligned base
    auto* base = static_cast<std::uint8_t*>(device_buffers_.begin()->second->get_va());
    return static_cast<void*>(base + host_offset_);
}

const void* PinnedMemoryImpl::get_host_ptr() const {
    if (is_mock_) {
        return mock_host_ptr_;
    }
    if (device_buffers_.empty()) {
        throw std::runtime_error("No buffers available in PinnedMemory");
    }
    // Return the original (unaligned) host pointer by adjusting from aligned base
    const auto* base = static_cast<const std::uint8_t*>(device_buffers_.begin()->second->get_va());
    return static_cast<const void*>(base + host_offset_);
}

uint64_t PinnedMemoryImpl::get_device_addr(ChipId device_id) const {
    if (is_mock_) {
        return 0;
    }
    return get_buffer(device_id).get_iova() + static_cast<uint64_t>(host_offset_);
}

std::optional<PinnedMemory::NocAddr> PinnedMemoryImpl::get_noc_addr(ChipId device_id) const {
    if (is_mock_) {
        // No sysmem mapping under mock; hand back a dummy NOC address. device_id is
        // echoed back so the H2D/D2H socket's "mapped to the same device as the
        // {receiver,sender} core" FATAL check passes.
        return PinnedMemory::NocAddr{.pcie_xy_enc = 0, .addr = 0, .device_id = device_id};
    }
    auto mmio_it = device_to_mmio_map_.find(device_id);
    if (mmio_it == device_to_mmio_map_.end()) {
        return std::nullopt;
    }

    ChipId mmio_device_id = mmio_it->second;
    auto buffer_it = device_buffers_.find(mmio_device_id);
    if (buffer_it == device_buffers_.end()) {
        return std::nullopt;
    }
    const auto& soc = metal_env_->get_cluster().get_soc_desc(mmio_device_id);
    const auto& pcie_cores = soc.get_cores(CoreType::PCIE, CoordSystem::TRANSLATED);
    TT_ASSERT(!pcie_cores.empty());
    auto pcie_xy = pcie_cores.front();
    uint32_t pcie_xy_enc = metal_env_->get_hal().noc_xy_pcie64_encoding(pcie_xy.x, pcie_xy.y);

    // A buffer mapped through the iATU has a NOC address of its own; that includes 64-bit buffers whose IOVA the
    // device cannot reach directly (see initialize_from_devices).
    auto noc_addr_opt = buffer_it->second->get_noc_address();
    if (!noc_addr_opt.has_value()) {
        if (use_64bit_address_space_) {
            return PinnedMemory::NocAddr{
                .pcie_xy_enc = pcie_xy_enc,
                .addr = buffer_it->second->get_iova(host_offset_),
                .device_id = mmio_device_id};
        }
        return std::nullopt;
    }

    // Return NOC address and the MMIO device ID where it's usable from
    return PinnedMemory::NocAddr{
        .pcie_xy_enc = pcie_xy_enc,
        .addr = noc_addr_opt.value() + static_cast<uint64_t>(host_offset_),
        .device_id = mmio_device_id};
}

std::vector<ChipId> PinnedMemoryImpl::get_device_ids() const {
    std::vector<ChipId> device_ids;
    device_ids.reserve(device_to_mmio_map_.size());

    for (const auto& pair : device_to_mmio_map_) {
        device_ids.push_back(pair.first);
    }

    std::sort(device_ids.begin(), device_ids.end());
    return device_ids;
}

bool PinnedMemoryImpl::has_device(ChipId device_id) const { return device_to_mmio_map_.contains(device_id); }

bool PinnedMemoryImpl::usable_from_noc(ChipId device_id) const {
    // Check if mapped to NOC and device is its own MMIO device (i.e., MMIO-capable)
    auto mmio_it = device_to_mmio_map_.find(device_id);
    if (mmio_it == device_to_mmio_map_.end()) {
        return false;
    }

    return map_to_noc_ && (mmio_it->second == device_id);
}

bool PinnedMemoryImpl::is_barrier_event_retired(uint64_t event_quiesce_generation) const {
    if (!MetalContext::instance_exists(context_id_)) {
        return true;
    }
    const auto& ctx = MetalContext::instance(context_id_);
    return ctx.skip_hw_teardown_after_quiesce() || ctx.quiesce_generation() != event_quiesce_generation;
}

void PinnedMemoryImpl::release_or_quarantine_device_buffers() {
    if (device_buffers_.empty()) {
        return;
    }
    if (MetalContext::instance_exists(context_id_) && MetalContext::instance(context_id_).quiesce_context_state() ==
                                                          MetalContext::QuiesceContextState::QuiesceTimedOut) {
        // Keep SysmemBuffers pinned until process exit so unquiesced kernels cannot UAF
        // released physical pages even if caller-owned PinnedMemory objects are destroyed.
        static std::mutex quarantine_mutex;
        static auto* quarantined_buffers = new std::vector<std::unique_ptr<tt::umd::SysmemBuffer>>();
        std::lock_guard<std::mutex> lock(quarantine_mutex);
        for (auto& [_chip_id, buf] : device_buffers_) {
            if (buf) {
                quarantined_buffers->push_back(std::move(buf));
            }
        }
        device_buffers_.clear();
        return;
    }
    device_buffers_.clear();
}

void PinnedMemoryImpl::add_barrier_event(const distributed::MeshEvent& event) {
    const uint64_t quiesce_gen =
        MetalContext::instance_exists(context_id_) ? MetalContext::instance(context_id_).quiesce_generation() : 0;
    barrier_events_.push_back(BarrierEventEntry{event, quiesce_gen});

    // Clear completed (or quiesce-retired) barrier events to avoid unbounded growth of the barrier queue.
    while (!barrier_events_.empty()) {
        auto& entry = barrier_events_.front();
        if (is_barrier_event_retired(entry.quiesce_generation)) {
            barrier_events_.pop_front();
            continue;
        }
        if (!metal_env_->get_rtoptions().get_fast_dispatch()) {
            barrier_events_.pop_front();
            continue;
        }
        bool all_devices_completed = true;
        for (const auto& coord : entry.event.impl().device_range()) {
            auto* physical_device = entry.event.device()->impl().get_device(coord);
            if (host_cq(*physical_device, entry.event.impl().mesh_cq_id()).last_completed_event() <
                entry.event.impl().id()) {
                all_devices_completed = false;
                break;
            }
        }
        if (all_devices_completed) {
            barrier_events_.pop_front();
        } else {
            break;
        }
    }
}

bool PinnedMemoryImpl::lock_may_block() const { return !barrier_events_.empty(); }

void PinnedMemoryImpl::drain_barrier_events() {
    while (!barrier_events_.empty()) {
        auto& entry = barrier_events_.front();
        if (!is_barrier_event_retired(entry.quiesce_generation)) {
            distributed::EventSynchronize(entry.event);
        }
        barrier_events_.pop_front();
    }
}

void* PinnedMemoryImpl::lock() {
    drain_barrier_events();
    return get_host_ptr();
}

void PinnedMemoryImpl::unlock() {}

// PinnedMemory pimpl wrapper implementation
PinnedMemory::PinnedMemory(
    distributed::MeshDevice& mesh_device,
    const std::vector<IDevice*>& devices,
    void* host_buffer,
    size_t buffer_size,
    bool map_to_noc,
    PinnedMemoryDeviceAccess access) :
    pImpl(std::make_unique<PinnedMemoryImpl>(
        mesh_device.impl().metal_env(),
        mesh_device.impl().get_context_id(),
        devices,
        host_buffer,
        buffer_size,
        map_to_noc,
        access)) {}

PinnedMemory::~PinnedMemory() = default;

PinnedMemory::PinnedMemory(PinnedMemory&& other) noexcept = default;
PinnedMemory& PinnedMemory::operator=(PinnedMemory&& other) noexcept = default;

tt::umd::SysmemBuffer& PinnedMemory::get_buffer(ChipId device_id) { return pImpl->get_buffer(device_id); }

const tt::umd::SysmemBuffer& PinnedMemory::get_buffer(ChipId device_id) const { return pImpl->get_buffer(device_id); }

void* PinnedMemory::get_host_ptr() { return pImpl->get_host_ptr(); }

const void* PinnedMemory::get_host_ptr() const { return pImpl->get_host_ptr(); }

uint64_t PinnedMemory::get_device_addr(ChipId device_id) const { return pImpl->get_device_addr(device_id); }

std::optional<PinnedMemory::NocAddr> PinnedMemory::get_noc_addr(ChipId device_id) const {
    return pImpl->get_noc_addr(device_id);
}

size_t PinnedMemory::get_buffer_size() const { return pImpl->get_buffer_size(); }

PinnedMemoryDeviceAccess PinnedMemory::get_device_access() const { return pImpl->get_device_access(); }

std::vector<ChipId> PinnedMemory::get_device_ids() const { return pImpl->get_device_ids(); }

bool PinnedMemory::has_device(ChipId device_id) const { return pImpl->has_device(device_id); }

bool PinnedMemory::usable_from_noc(ChipId device_id) const { return pImpl->usable_from_noc(device_id); }

void PinnedMemory::add_barrier_event(const distributed::MeshEvent& event) { pImpl->add_barrier_event(event); }

bool PinnedMemory::lock_may_block() const { return pImpl->lock_may_block(); }

void* PinnedMemory::lock() { return pImpl->lock(); }

void PinnedMemory::unlock() { pImpl->unlock(); }

std::shared_ptr<PinnedMemory> PinnedMemory::Create(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRangeSet& coordinate_range_set,
    HostBuffer& host_buffer,
    bool map_to_noc,
    PinnedMemoryDeviceAccess access) {
    TT_FATAL(
        access != PinnedMemoryDeviceAccess::ReadOnly || GetMemoryPinningParameters(mesh_device).supports_read_only,
        "Device-read-only pinning was requested but is not available on this system; it needs an active IOMMU and "
        "KMD 2.9.0 or newer. Check MemoryPinningParameters::supports_read_only before requesting ReadOnly, or "
        "request ReadWrite.");

    // Extract all coordinates from the range set
    std::vector<distributed::MeshCoordinate> coordinates = coordinate_range_set.coords();

    // Convert coordinates to devices using the mesh view
    const auto& view = mesh_device.get_view();
    std::vector<IDevice*> devices;
    devices.reserve(coordinates.size());
    for (const auto& coord : coordinates) {
        if (view.contains(coord)) {
            if (auto* device = view.impl().get_device(coord)) {
                devices.push_back(device);
            }
        }
    }

    if (devices.empty()) {
        throw std::invalid_argument("No valid devices found in the specified coordinate range set");
    }

    auto bytes = host_buffer.view_bytes();
    void* host_ptr = static_cast<void*>(bytes.data());
    size_t buffer_size = bytes.size();

    auto pinned_memory = std::shared_ptr<PinnedMemory>(
        new PinnedMemory(mesh_device, devices, host_ptr, buffer_size, map_to_noc, access));
    HostBufferSetPinnedMemory(host_buffer, pinned_memory);
    return pinned_memory;
}

experimental::MemoryPinningParameters GetMemoryPinningParameters(distributed::MeshDevice& mesh_device) {
    auto& env = mesh_device.impl().metal_env();
    // Use UMD Cluster to determine IOMMU and NOC mapping support and arch
    bool iommu_enabled = env.get_cluster().is_iommu_enabled();
    if (!iommu_enabled) {
        return experimental::MemoryPinningParameters{0u, 0u, false, false};
    }

    const auto& hal = env.get_hal();
    experimental::MemoryPinningParameters params{};
    params.max_pins = hal.get_max_pinned_memory_count();
    params.max_total_pin_size = hal.get_total_pinned_memory_size();
    // Ideally use a 64-bit addresses through the NOC, but otherwise use the iATU to translate 36-bit addresses to 64
    // bit addresses.
    params.can_map_to_noc = true;
    params.supports_read_only = env.get_cluster().is_read_only_page_pinning_supported();
    return params;
}

class HostBufferPinnedMemoryHelper {
public:
    static void SetPinnedMemory(HostBuffer& host_buffer, std::shared_ptr<PinnedMemory> pinned_memory) {
        host_buffer.pinned_memory_ = std::move(pinned_memory);
    }
    static std::shared_ptr<PinnedMemory> GetPinnedMemory(HostBuffer& host_buffer) { return host_buffer.pinned_memory_; }
};

void HostBufferSetPinnedMemory(HostBuffer& host_buffer, std::shared_ptr<PinnedMemory> pinned_memory) {
    HostBufferPinnedMemoryHelper::SetPinnedMemory(host_buffer, std::move(pinned_memory));
}

std::shared_ptr<PinnedMemory> HostBufferGetPinnedMemory(HostBuffer& host_buffer) {
    return HostBufferPinnedMemoryHelper::GetPinnedMemory(host_buffer);
}

class ShardDataTransferHelper {
public:
    static void SetPinnedMemory(
        distributed::ShardDataTransfer& shard_data_transfer, std::shared_ptr<PinnedMemory> pinned_memory) {
        shard_data_transfer.pinned_memory_ = std::move(pinned_memory);
    }
    static const std::shared_ptr<PinnedMemory>& GetPinnedMemory(
        const distributed::ShardDataTransfer& shard_data_transfer) {
        return shard_data_transfer.pinned_memory_;
    }
};

void ShardDataTransferSetPinnedMemory(
    distributed::ShardDataTransfer& shard_data_transfer, std::shared_ptr<PinnedMemory> pinned_memory) {
    ShardDataTransferHelper::SetPinnedMemory(shard_data_transfer, std::move(pinned_memory));
}

const std::shared_ptr<PinnedMemory>& ShardDataTransferGetPinnedMemory(
    const distributed::ShardDataTransfer& shard_data_transfer) {
    return ShardDataTransferHelper::GetPinnedMemory(shard_data_transfer);
}
}  // namespace tt::tt_metal::experimental
