// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include <atomic>
#include <memory>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>

namespace tt::tt_metal {
class TensorSpec;
}

namespace tt::tt_metal::distributed {

// Specifies how a buffer is laid out across Memory Banks within a single device.
struct DeviceLocalBufferConfig {
    DeviceAddr page_size = 0;

    // Can be DRAM, L1, SYSTEM_MEMORY, L1_SMALL, TRACE.
    BufferType buffer_type = BufferType::DRAM;

    BufferShardingArgs sharding_args;

    // The direction in which memory for this buffer is allocated.
    std::optional<bool> bottom_up;

    // Optional: Specify the worker sub device this buffer will be allocated on
    std::optional<SubDeviceId> sub_device_id = std::nullopt;
};

// Specifies MeshBuffer that is replicated across the virtual mesh.
// Write APIs for replicated buffers will write the same data to all devices in the virtual mesh.
struct ReplicatedBufferConfig {
    // Each device will get a buffer of this size.
    DeviceAddr size = 0;
};

class MeshBuffer;

}  // namespace tt::tt_metal::distributed

// Forward declaration for experimental per-core allocation friend
namespace tt::tt_metal::experimental::per_core_allocation {
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> create_on_single_device(
    const tt::tt_metal::distributed::ReplicatedBufferConfig& replicated_config,
    const tt::tt_metal::distributed::DeviceLocalBufferConfig& device_local_config,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const tt::tt_metal::distributed::MeshCoordinate& coord);
}  // namespace tt::tt_metal::experimental::per_core_allocation

namespace tt::tt_metal::distributed {

// MeshBuffer allocates a buffer replicated across a mesh of devices: each device gets a buffer of the same size at the
// same address. The allocation is done in lock-step across all devices in the mesh.
class MeshBuffer {
public:
    static std::shared_ptr<MeshBuffer> create(
        const ReplicatedBufferConfig& replicated_config,
        const DeviceLocalBufferConfig& device_local_config,
        MeshDevice* mesh_device,
        std::optional<DeviceAddr> address = std::nullopt);
    // Creates a non-owning MeshBuffer at `address` on `mesh_device`, with `source`'s replicated config and
    // `device_local_config`.
    static std::shared_ptr<MeshBuffer> create_view(
        const MeshBuffer& source,
        const DeviceLocalBufferConfig& device_local_config,
        MeshDevice* mesh_device,
        DeviceAddr address);
    ~MeshBuffer();

    // MeshBuffer manages device memory and owns the backing allocation. Copying would create
    // multiple owners of the same device memory, leading to double-free on destruction.
    MeshBuffer(const MeshBuffer&) = delete;
    MeshBuffer& operator=(const MeshBuffer&) = delete;
    MeshBuffer(MeshBuffer&& other) noexcept;
    MeshBuffer& operator=(MeshBuffer&& other) noexcept;

    // Returns true if the MeshBuffer is allocated. Note that MeshBuffer is created in the allocated state; either the
    // destructor or the `deallocate` method deallocate the MeshBuffer.
    bool is_allocated() const;

    // Deallocates the MeshBuffer.
    // TODO: Re-consider a need for explicit deallocation methods, as opposed to relying on RAII to clean up the
    // resources.
    void deallocate();

    // Throws an exception if the corresponding MeshDevice is already deallocated
    MeshDevice* device() const;
    DeviceAddr size() const;
    DeviceAddr device_local_size() const { return device_local_size_; }
    DeviceAddr address() const { return address_; };

    const ReplicatedBufferConfig& replicated_config() const { return config_; }

    const DeviceLocalBufferConfig& device_local_config() const { return device_local_config_; }

    Buffer* get_device_buffer(const MeshCoordinate& device_coord) const;

    // Page placement chosen by the allocator. It doesn't depend on the device, so all device buffers share it.

    /// Alignment of the buffer's memory type, in bytes.
    uint32_t alignment() const;
    /// Page size rounded up to the alignment.
    DeviceAddr aligned_page_size() const;
    /// Number of pages on each device, including padding pages of sharded buffers.
    uint32_t num_dev_pages() const;
    /// Total size of the pages on each device, aligned.
    DeviceAddr aligned_size() const;
    /// Size the allocation takes in each bank. Throws if none of the device buffers are local to this host: the bank
    /// count comes from a local allocator.
    DeviceAddr aligned_size_per_bank() const;

    // TODO: Remove this method, once there is no need to interop MeshBuffer with Buffer.
    // The reference buffer allows "casting" the MeshBuffer to a buffer allocated on a
    // single device. This allows users of this object that only need to query single device
    // attributes to do so without having to keep track of MeshDevice attributes.
    Buffer* get_reference_buffer() const;

    // Identifies the device allocation this MeshBuffer owns. The Buffers holding the allocation share this ID, so the
    // allocator and graph tracking report the allocation under it. Like Buffer::unique_id(), it stays the same after
    // the MeshBuffer is deallocated.
    // std::nullopt if the MeshBuffer never owned an allocation: it was created at an explicit address.
    std::optional<std::uint64_t> unique_id() const { return unique_id_; }

    uint32_t page_size() const { return device_local_config_.page_size; }
    uint32_t num_pages() const;

private:
    // Creates an owning `MeshBuffer`, backed by an allocation made through `backing_buffer`.
    MeshBuffer(
        const ReplicatedBufferConfig& config,
        const DeviceLocalBufferConfig& device_local_config,
        DeviceAddr device_local_size,
        MeshDevice* mesh_device,
        std::shared_ptr<Buffer> backing_buffer) :
        config_(config),
        device_local_config_(device_local_config),
        mesh_device_(mesh_device->shared_from_this()),
        devices_lifetime_(devices_lifetime_of(*mesh_device)),
        address_(backing_buffer->address()),
        device_local_size_(device_local_size),
        buffers_(MeshShape(mesh_device->shape())),
        unique_id_(backing_buffer->unique_id()),
        state_(OwnedBufferState{std::move(backing_buffer)}),
        built_device_buffers_(std::make_unique<std::atomic<Buffer*>[]>(buffers_.shape().mesh_size())) {}

    // Creates a non-owning `MeshBuffer` as "view" over an existing `address`.
    MeshBuffer(
        const ReplicatedBufferConfig& config,
        const DeviceLocalBufferConfig& device_local_config,
        DeviceAddr address,
        DeviceAddr device_local_size,
        MeshDevice* mesh_device) :
        config_(config),
        device_local_config_(device_local_config),
        mesh_device_(mesh_device->shared_from_this()),
        devices_lifetime_(devices_lifetime_of(*mesh_device)),
        address_(address),
        device_local_size_(device_local_size),
        buffers_(MeshShape(mesh_device->shape())),
        state_(ExternallyOwnedState{}),
        built_device_buffers_(std::make_unique<std::atomic<Buffer*>[]>(buffers_.shape().mesh_size())) {}

    void initialize_device_buffers();
    static std::weak_ptr<const void> devices_lifetime_of(MeshDevice& mesh_device);
    ReplicatedBufferConfig config_;
    DeviceLocalBufferConfig device_local_config_;
    std::weak_ptr<MeshDevice> mesh_device_;
    // A handle to the devices' lifetime, which expires when every MeshDevice that held them, such as a submesh and its
    // parent, has released them. Separate from mesh_device_, because a submesh's MeshDevice can be gone while its
    // parent keeps the devices open.
    std::weak_ptr<const void> devices_lifetime_;
    DeviceAddr address_ = 0;
    DeviceAddr device_local_size_ = 0;

    DistributedMeshContainer<std::shared_ptr<Buffer>> buffers_;
    std::optional<std::uint64_t> unique_id_;

    // `MeshBufferState` specifies the state of the MeshBuffer. It can either be:
    // 1. Owned - a single device buffer is responsible for providing the address for the entire mesh buffer.
    // 2. Externally owned - the MeshBuffer was created as a view over an existing address.
    // 3. Deallocated - the MeshBuffer is in the deallocated state.
    struct OwnedBufferState {
        std::shared_ptr<Buffer> backing_buffer;
    };
    struct ExternallyOwnedState {};
    struct DeallocatedState {};
    using MeshBufferState = std::variant<OwnedBufferState, ExternallyOwnedState, DeallocatedState>;
    MeshBufferState state_;
    // The built entries of buffers_ by linear index, read by get_device_buffer() without its lock; cleared on
    // deallocation.
    std::unique_ptr<std::atomic<Buffer*>[]> built_device_buffers_;
    // MeshDeviceImpl::close_count() when the entries were last checked against a live MeshDevice.
    mutable std::atomic<uint64_t> cached_close_count_ = 0;

    friend std::shared_ptr<MeshBuffer> tt::tt_metal::experimental::per_core_allocation::create_on_single_device(
        const tt::tt_metal::distributed::ReplicatedBufferConfig&,
        const tt::tt_metal::distributed::DeviceLocalBufferConfig&,
        tt::tt_metal::distributed::MeshDevice*,
        const tt::tt_metal::distributed::MeshCoordinate&);
};

}  // namespace tt::tt_metal::distributed
