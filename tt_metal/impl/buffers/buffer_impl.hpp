// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tt::tt_metal {

class AllocatorImpl;
class IDevice;

class BufferImpl {
public:
    enum class AllocationStatus : uint8_t {
        ALLOCATION_REQUESTED,
        ALLOCATED,
        DEALLOCATED,
    };

    BufferImpl(
        IDevice* device,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args,
        std::optional<bool> bottom_up,
        std::optional<SubDeviceId> sub_device_id,
        bool owns_data,
        std::optional<size_t> unique_id = std::nullopt);

    static std::shared_ptr<Buffer> create(
        IDevice* device,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args = std::nullopt,
        std::optional<bool> bottom_up = std::nullopt,
        std::optional<SubDeviceId> sub_device_id = std::nullopt);
    static std::shared_ptr<Buffer> create(
        IDevice* device,
        DeviceAddr address,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args = std::nullopt,
        std::optional<bool> bottom_up = std::nullopt,
        std::optional<SubDeviceId> sub_device_id = std::nullopt);
    // Creates a device's buffer of a per-core MeshBuffer. All of them take the MeshBuffer's `unique_id`, so the
    // allocator and graph tracking see one allocation identified like the MeshBuffer.
    static std::shared_ptr<Buffer> create_for_mesh_buffer(
        IDevice* device,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args,
        std::optional<bool> bottom_up,
        std::optional<SubDeviceId> sub_device_id,
        size_t unique_id);
    // Same, for a per-core L1 buffer that must also keep clear of `per_core_extra_occupied_ranges` on each of its
    // cores. The ranges are [start, end) L1 addresses. Every device buffer of a MeshBuffer that gets the same list
    // (one that covers what each of its cores holds) is placed at the same address on every core.
    static std::shared_ptr<Buffer> create_for_mesh_buffer(
        IDevice* device,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args,
        std::optional<bool> bottom_up,
        std::optional<SubDeviceId> sub_device_id,
        size_t unique_id,
        std::vector<std::pair<DeviceAddr, DeviceAddr>> per_core_extra_occupied_ranges);

    std::shared_ptr<Buffer> view(Buffer& self, const BufferRegion& region);

    bool is_allocated() const { return allocation_status_ == AllocationStatus::ALLOCATED; }
    HalMemType memory_type() const;
    bool is_valid_region(const BufferRegion& region) const;
    bool is_valid_partial_region(const BufferRegion& region) const;
    bool bottom_up() const { return bottom_up_; }

    std::shared_ptr<Buffer> root_buffer(Buffer& self);
    BufferRegion root_buffer_region() const { return BufferRegion(root_buffer_offset_, size_); }
    std::optional<SubDeviceId> sub_device_id() const { return sub_device_id_; }
    void mark_as_deallocated() { allocation_status_ = AllocationStatus::DEALLOCATED; }

    void allocate_impl(Buffer& self);
    void deallocate(Buffer& self);
    void deallocate_impl(Buffer& self);
    DeviceAddr translate_page_address(const Buffer& self, DeviceAddr offset, uint32_t bank_id) const;

    void set_per_core_addresses(std::unordered_map<CoreCoord, DeviceAddr> addrs) {
        per_core_addresses_ = std::move(addrs);
    }

    IDevice* const device_;
    const DeviceAddr size_;
    const BufferType buffer_type_;
    const TensorMemoryLayout buffer_layout_;
    const bool bottom_up_;
    const std::optional<SubDeviceId> sub_device_id_;
    const bool owns_data_;

    std::optional<SubDeviceManagerId> sub_device_manager_id_;
    AllocatorImpl* allocator_ = nullptr;

    AllocationStatus allocation_status_ = AllocationStatus::ALLOCATION_REQUESTED;
    bool hooked_allocation_ = false;
    DeviceAddr address_ = 0;

    DeviceAddr page_size_;
    std::optional<ShardSpecBuffer> shard_spec_;
    std::shared_ptr<const BufferPageMapping> buffer_page_mapping_;

    std::optional<BufferDistributionSpec> buffer_distribution_spec_;

    bool per_core_allocation_ = false;
    std::unordered_map<CoreCoord, DeviceAddr> per_core_addresses_;
    // Only read while a per-core buffer is being allocated: L1 [start, end) ranges every core of the buffer must
    // avoid, on top of what the allocator already tracks for that core. Emptied once the buffer is placed.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> per_core_extra_occupied_ranges_;

    // Lockstep only across the cores this buffer occupies, rather than every core on the device.
    bool range_lockstep_allocation_ = false;

    std::shared_ptr<Buffer> root_buffer_;
    DeviceAddr root_buffer_offset_ = 0;

    size_t unique_id_ = 0;
    static std::atomic<size_t> next_unique_id;
    // Draws a new ID for a Buffer or for the allocation of a MeshBuffer.
    static size_t allocate_unique_id() { return next_unique_id.fetch_add(1); }

private:
    static std::shared_ptr<Buffer> create_owning(
        IDevice* device,
        DeviceAddr size,
        DeviceAddr page_size,
        BufferType buffer_type,
        const BufferShardingArgs& sharding_args,
        std::optional<bool> bottom_up,
        std::optional<SubDeviceId> sub_device_id,
        std::optional<size_t> unique_id,
        std::vector<std::pair<DeviceAddr, DeviceAddr>> per_core_extra_occupied_ranges = {});
};

// Number of nodes holding the buffer's data, or nullopt for a buffer that is not sharded.
std::optional<uint32_t> num_nodes_with_data(
    TensorMemoryLayout buffer_layout,
    const std::optional<ShardSpecBuffer>& shard_spec,
    const std::optional<BufferDistributionSpec>& buffer_distribution_spec);

// Number of pages the buffer takes on the device: `num_pages` for a buffer that is not sharded, otherwise the
// largest shard's pages on each node holding data.
uint32_t num_dev_pages(
    uint32_t num_pages,
    TensorMemoryLayout buffer_layout,
    const std::optional<ShardSpecBuffer>& shard_spec,
    const std::optional<BufferDistributionSpec>& buffer_distribution_spec);

}  // namespace tt::tt_metal
