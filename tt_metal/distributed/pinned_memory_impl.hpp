// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
#include <deque>

#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include "impl/context/context_types.hpp"

namespace tt::umd {
class SysmemBuffer;
}

namespace tt::tt_metal {

class IDevice;
class MetalEnvImpl;
using ChipId = int;

namespace experimental {

/**
 * @brief Implementation class for PinnedMemory using pimpl pattern
 *
 * This class contains all the implementation details that were previously
 * in the public PinnedMemory interface.
 */
class PinnedMemoryImpl {
public:
    /**
     * @brief Construct PinnedMemory implementation from devices with existing host memory
     * @param metal_env Env owning the cluster and HAL these devices belong to.
     * @param devices Vector of devices to map buffers for
     * @param host_buffer Existing host memory to map (must not be null)
     * @param buffer_size Size of buffer to map
     * @param map_to_noc Whether to map the buffer to the NOC
     */
    PinnedMemoryImpl(
        MetalEnvImpl& metal_env,
        ContextId context_id,
        const std::vector<IDevice*>& devices,
        void* host_buffer,
        size_t buffer_size,
        bool map_to_noc = false,
        PinnedMemoryDeviceAccess access = PinnedMemoryDeviceAccess::ReadWrite);

    ~PinnedMemoryImpl();

    // Move semantics
    PinnedMemoryImpl(PinnedMemoryImpl&& other) noexcept;
    PinnedMemoryImpl& operator=(PinnedMemoryImpl&& other) noexcept;

    // Delete copy semantics
    PinnedMemoryImpl(const PinnedMemoryImpl&) = delete;
    PinnedMemoryImpl& operator=(const PinnedMemoryImpl&) = delete;

    // Buffer access methods
    tt::umd::SysmemBuffer& get_buffer(ChipId device_id);
    const tt::umd::SysmemBuffer& get_buffer(ChipId device_id) const;

    // Host pointer access methods
    void* get_host_ptr();
    const void* get_host_ptr() const;

    // Device address access method
    uint64_t get_device_addr(ChipId device_id) const;

    // NOC address access method
    std::optional<PinnedMemory::NocAddr> get_noc_addr(ChipId device_id) const;

    // Utility methods
    size_t get_buffer_size() const { return buffer_size_; }
    PinnedMemoryDeviceAccess get_device_access() const { return device_access_; }
    std::vector<ChipId> get_device_ids() const;
    bool has_device(ChipId device_id) const;
    bool usable_from_noc(ChipId device_id) const;

    void add_barrier_event(const distributed::MeshEvent& event);

    bool lock_may_block() const;
    void* lock();

    void unlock();

private:
    struct BarrierEventEntry {
        distributed::MeshEvent event;
        uint64_t quiesce_generation = 0;
    };

    bool is_barrier_event_retired(uint64_t event_quiesce_generation) const;
    void drain_barrier_events();
    void release_or_quarantine_device_buffers();

    void initialize_from_devices(
        const std::vector<IDevice*>& devices,
        void* host_buffer,
        size_t buffer_size,
        bool map_to_noc,
        PinnedMemoryDeviceAccess access);

    // Pointer rather than reference so the move assignment operator below stays viable.
    MetalEnvImpl* metal_env_ = nullptr;
    ContextId context_id_ = DEFAULT_CONTEXT_ID;
    size_t buffer_size_;
    bool map_to_noc_;
    PinnedMemoryDeviceAccess device_access_ = PinnedMemoryDeviceAccess::ReadWrite;
    bool use_64bit_address_space_ = false;
    // Offset from the aligned mapped base to the actual host buffer start
    size_t host_offset_ = 0;

    // Mock/emulated devices have no system memory allocator (MockChip::get_system_memory_allocator()
    // returns nullptr), so there is nothing to map host memory to. In that case we
    // keep the host pointer only and hand out dummy device/NOC addresses: this lets
    // H2D/D2H socket construction proceed (it just bakes these as compile-time args
    // for JIT and never dereferences the buffer at compile time). The runtime
    // write_tensor/read_tensor path is not exercised under mock.
    bool is_mock_ = false;
    void* mock_host_ptr_ = nullptr;

    // Map from device ID to SysmemBuffer (keyed by MMIO device ID)
    std::unordered_map<ChipId, std::unique_ptr<tt::umd::SysmemBuffer>> device_buffers_;

    // Map from logical device ID to its associated MMIO device ID
    std::unordered_map<ChipId, ChipId> device_to_mmio_map_;

    std::deque<BarrierEventEntry> barrier_events_;
};

}  // namespace experimental

}  // namespace tt::tt_metal
