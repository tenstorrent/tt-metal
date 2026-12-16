// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt_stl/span.hpp>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "tt-metalium/mesh/allocator.hpp"
#include "impl/allocator/persistent_l1_arena.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "llrt/hal_types.hpp"
#include "tt-metalium/mesh/sub_device.hpp"
#include "tt-metalium/mesh/sub_device_types.hpp"
#include <impl/context/context_types.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
struct MeshTraceBuffer;
}  // namespace tt::tt_metal::distributed
namespace tt::tt_metal {

class SubDeviceManager {
public:
    // Constructor used for the default/global device
    SubDeviceManager(
        distributed::MeshDevice* device,
        std::unique_ptr<AllocatorImpl>&& global_allocator,
        ttsl::Span<const SubDevice> sub_devices);
    // Constructor used for regular sub-devices
    SubDeviceManager(
        ttsl::Span<const SubDevice> sub_devices, DeviceAddr local_l1_size, distributed::MeshDevice* device);

    SubDeviceManager(const SubDeviceManager& other) = delete;
    SubDeviceManager& operator=(const SubDeviceManager& other) = delete;

    SubDeviceManager(SubDeviceManager&& other) noexcept = default;
    SubDeviceManager& operator=(SubDeviceManager&& other) noexcept = default;

    ~SubDeviceManager();

    SubDeviceManagerId id() const;

    const std::vector<SubDeviceId>& get_sub_device_ids() const;
    const SubDevice& sub_device(SubDeviceId sub_device_id) const;

    bool has_noc_mcast_txns(SubDeviceId sub_device_id) const;

    const std::vector<std::pair<CoreRangeSet, uint32_t>>& get_core_go_message_mapping() const;

    const std::unique_ptr<AllocatorImpl>& allocator(SubDeviceId sub_device_id) const;
    std::unique_ptr<AllocatorImpl>& sub_device_allocator(SubDeviceId sub_device_id);
    const std::vector<std::unique_ptr<AllocatorImpl>>& allocators() const { return sub_device_allocators_; }

    std::shared_ptr<distributed::MeshTraceBuffer>& create_trace(const distributed::MeshTraceId& trace_id);
    void release_trace(const distributed::MeshTraceId& trace_id);
    std::shared_ptr<distributed::MeshTraceBuffer> get_trace(const distributed::MeshTraceId& trace_id);
    std::size_t num_traces() const { return trace_buffer_pool_.size(); }
    DeviceAddr get_max_trace_high_water_mark() const;

    uint8_t num_sub_devices() const;
    bool has_allocations() const;
    DeviceAddr local_l1_size() const;
    DeviceAddr global_l1_bottom_reservation_size() const;

    const std::vector<SubDeviceId>& get_sub_device_stall_group() const;
    void set_sub_device_stall_group(ttsl::Span<const SubDeviceId> sub_device_ids);
    void reset_sub_device_stall_group();

    // Replaces the default manager's full-grid sub-devices after the device's compute grid changes, which manual
    // fast dispatch does when it claims or releases the dispatch cores. The global allocator is left as is.
    void reset_full_grid_sub_devices(ttsl::Span<const SubDevice> sub_devices);

private:
    void validate_sub_devices() const;
    uint8_t get_sub_device_index(SubDeviceId sub_device_id) const;
    void populate_sub_device_ids();
    void populate_num_cores();
    void populate_sub_allocators();
    void populate_noc_data();

    static std::atomic<uint64_t> next_sub_device_manager_id_;

    SubDeviceManagerId id_;

    // TODO: We have a max number of sub-devices, so we can use a fixed size array
    std::vector<SubDevice> sub_devices_;
    std::vector<SubDeviceId> sub_device_ids_;
    std::vector<SubDeviceId> sub_device_stall_group_;
    distributed::MeshDevice* device_;
    tt::tt_metal::ContextId context_id_;

    DeviceAddr local_l1_size_;
    DeviceAddr global_l1_bottom_reservation_size_ = 0;
    std::vector<std::unique_ptr<AllocatorImpl>> sub_device_allocators_;
    // One seal per sub-device Tensix grid carved in populate_sub_allocators.
    // Empty when local_l1_size_ == 0. Destructors unseal even during MeshDevice
    // tracker teardown, when device_->allocator_impl() is no longer usable.
    std::vector<PersistentL1Arena::Seal> persistent_l1_seals_;

    std::array<uint32_t, NumHalProgrammableCoreTypes> num_cores_{};

    std::vector<bool> has_noc_mcast_txns_;

    std::vector<std::pair<CoreRangeSet, uint32_t>> core_go_message_mapping_;

    std::unordered_map<distributed::MeshTraceId, std::shared_ptr<distributed::MeshTraceBuffer>> trace_buffer_pool_;

    // TODO #15944: Temporary until migration to actual fabric is complete
    std::optional<SubDeviceId> fabric_sub_device_id_ = std::nullopt;
};

}  // namespace tt::tt_metal
