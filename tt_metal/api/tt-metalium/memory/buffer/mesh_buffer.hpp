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

// Specifies sharded MeshBuffer.
// Write APIs for sharded buffers will split the data so that each device in the virtual mesh will only get a fraction
// of the data.
struct [[deprecated(
    "Use ReplicatedBufferConfig with per-device writes, or a TT-NN distributed tensor, instead. This API will be "
    "removed after 2027-01-01.")]] ShardedBufferConfig {
    // Note: Only 2D sharding and replication is supported by the APIs exposed through this struct.
    // This interface will likely change over time depending on the status of native ND sharding.
    // Global buffer size. Each device will get a fraction of this size.
    DeviceAddr global_size = 0;

    // Global shape of the buffer; at metal-level, we expect the shape to be aligned with the mesh shape.
    Shape2D global_buffer_shape = {0, 0};

    // Shard shape, sent to each device.
    Shape2D shard_shape = {0, 0};

    // Orientation of the shards in a mesh.
    ShardOrientation shard_orientation = ShardOrientation::ROW_MAJOR;

    // Computes the number of bytes per datum in the sharded buffer.
    uint32_t compute_datum_size_bytes() const;

    std::pair<bool, bool> replicated_dims() const;

    Shape2D physical_shard_shape() const;
};

enum class [[deprecated(
    "ShardedBufferConfig is deprecated, so every MeshBuffer is replicated. This API will be removed after "
    "2027-01-01.")]] MeshBufferLayout : uint8_t {
    REPLICATED,
    SHARDED
};

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
using MeshBufferConfig
    [[deprecated("Use ReplicatedBufferConfig instead. This API will be removed after 2027-01-01.")]] =
        std::variant<ReplicatedBufferConfig, ShardedBufferConfig>;
#pragma GCC diagnostic pop

class MeshBuffer;

}  // namespace tt::tt_metal::distributed

// Forward declaration for experimental per-core allocation friend
namespace tt::tt_metal::experimental::per_core_allocation {
struct PerNodeMeshDeviceMemorySpan;
distributed::MeshBuffer create_sram_buffer_view(
    distributed::MeshDevice&, const TensorSpec&, const PerNodeMeshDeviceMemorySpan&);
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> create_on_single_device(
    const tt::tt_metal::distributed::ReplicatedBufferConfig& replicated_config,
    const tt::tt_metal::distributed::DeviceLocalBufferConfig& device_local_config,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const tt::tt_metal::distributed::MeshCoordinate& coord);
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> create_at_common_address(
    const tt::tt_metal::distributed::ReplicatedBufferConfig& replicated_config,
    const tt::tt_metal::distributed::DeviceLocalBufferConfig& device_local_config,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const std::optional<tt::tt_metal::distributed::MeshCoordinate>& coord);
}  // namespace tt::tt_metal::experimental::per_core_allocation

namespace tt::tt_metal::distributed {

// MeshBuffer allocates a buffer across a mesh of devices according to the specified configuration: either full
// replication, or 2D sharding. The allocation is done in lock-step across all devices in the mesh.
class MeshBuffer {
public:
    static std::shared_ptr<MeshBuffer> create(
        const ReplicatedBufferConfig& replicated_config,
        const DeviceLocalBufferConfig& device_local_config,
        MeshDevice* mesh_device,
        std::optional<DeviceAddr> address = std::nullopt);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    [[deprecated(
        "Use the overload that takes a ReplicatedBufferConfig instead. This API will be removed after "
        "2027-01-01.")]]
    static std::shared_ptr<MeshBuffer> create(
        const MeshBufferConfig& mesh_buffer_config,
        const DeviceLocalBufferConfig& device_local_config,
        MeshDevice* mesh_device,
        std::optional<DeviceAddr> address = std::nullopt);
#pragma GCC diagnostic pop
    // Creates a non-owning MeshBuffer at `address` on `mesh_device`, with `source`'s global config and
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

    [[deprecated(
        "ShardedBufferConfig is deprecated, so every MeshBuffer is replicated. This API will be removed after "
        "2027-01-01.")]] MeshBufferLayout
    global_layout() const;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    [[deprecated(
        "Use create_view() to create a MeshBuffer over existing memory with the same config, or replicated_config() to "
        "read the config. This API will be removed after 2027-01-01.")]]
    const MeshBufferConfig& global_config() const {
        return config_;
    }
#pragma GCC diagnostic pop
    // The config of a replicated MeshBuffer. Fails for a MeshBuffer created with the deprecated ShardedBufferConfig.
    const ReplicatedBufferConfig& replicated_config() const;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    [[deprecated(
        "ShardedBufferConfig is deprecated. This API will be removed after 2027-01-01.")]] const ShardedBufferConfig&
    global_shard_spec() const;
#pragma GCC diagnostic pop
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
    // The backing buffer represents the buffer object keeping the MeshBuffer alive/allocated
    // at its specific address. The backing buffer will not be populated if an address was passed
    // into the creation API.
    [[deprecated(
        "Use unique_id() to identify the allocation, get_device_buffer() for per-device attributes, or a MeshTensor "
        "to bind a circular buffer. This API will be removed after 2026-12-03.")]]
    Buffer* get_backing_buffer() const;

    // Identifies the device allocation this MeshBuffer owns. The Buffers holding the allocation share this ID, so the
    // allocator and graph tracking report the allocation under it. Like Buffer::unique_id(), it stays the same after
    // the MeshBuffer is deallocated.
    // std::nullopt if the MeshBuffer never owned an allocation: it was created at an explicit address.
    std::optional<std::uint64_t> unique_id() const { return unique_id_; }

    [[deprecated(
        "ShardedBufferConfig is deprecated, so every MeshBuffer is replicated. This API will be removed after "
        "2027-01-01.")]]
    uint32_t datum_size_bytes() const;
    [[deprecated(
        "ShardedBufferConfig is deprecated, so every MeshBuffer is replicated. This API will be removed after "
        "2027-01-01.")]]
    Shape2D physical_shard_shape() const;
    [[deprecated(
        "ShardedBufferConfig is deprecated, so every MeshBuffer is replicated. This API will be removed after "
        "2027-01-01.")]]
    std::pair<bool, bool> replicated_dims() const;
    uint32_t page_size() const { return device_local_config_.page_size; }
    uint32_t num_pages() const;

private:
    // The private members hold and take the deprecated MeshBufferConfig until ShardedBufferConfig is removed.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    // Creates an owning `MeshBuffer`, backed by an allocation made through `backing_buffer`.
    MeshBuffer(
        const MeshBufferConfig& config,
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
        const MeshBufferConfig& config,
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
    MeshBufferConfig config_;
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

    friend tt::tt_metal::distributed::MeshBuffer
    tt::tt_metal::experimental::per_core_allocation::create_sram_buffer_view(
        tt::tt_metal::distributed::MeshDevice&,
        const tt::tt_metal::TensorSpec&,
        const tt::tt_metal::experimental::per_core_allocation::PerNodeMeshDeviceMemorySpan&);

    friend std::shared_ptr<MeshBuffer> tt::tt_metal::experimental::per_core_allocation::create_on_single_device(
        const tt::tt_metal::distributed::ReplicatedBufferConfig&,
        const tt::tt_metal::distributed::DeviceLocalBufferConfig&,
        tt::tt_metal::distributed::MeshDevice*,
        const tt::tt_metal::distributed::MeshCoordinate&);

    friend std::shared_ptr<MeshBuffer> tt::tt_metal::experimental::per_core_allocation::create_at_common_address(
        const tt::tt_metal::distributed::ReplicatedBufferConfig&,
        const tt::tt_metal::distributed::DeviceLocalBufferConfig&,
        tt::tt_metal::distributed::MeshDevice*,
        const std::optional<tt::tt_metal::distributed::MeshCoordinate>&);
#pragma GCC diagnostic pop
};

}  // namespace tt::tt_metal::distributed
