// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <enchantum/entries.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <vector>

namespace tt::tt_fabric {
class ControlPlane;
}

namespace tt::tt_metal {
class IdleEthL1Allocation;
}

namespace tt::tt_metal::distributed {

// Multi-Dimensional coordinate struct used to access individual cores in a MeshDevice.
struct MeshCoreCoord {
    MeshCoordinate device_coord = MeshCoordinate(0);
    CoreCoord core_coord = CoreCoord(0, 0);
    // ETH: an idle Ethernet core (slow dispatch).
    CoreType core_type = CoreType::WORKER;

    // User-provided constructor to make this non-aggregate (prevents ambiguity with Reflectable concept)
    MeshCoreCoord() = default;
    MeshCoreCoord(
        const MeshCoordinate& device_coord, const CoreCoord& core_coord, CoreType core_type = CoreType::WORKER) :
        device_coord(device_coord), core_coord(core_coord), core_type(core_type) {}

    bool operator==(const MeshCoreCoord& other) const {
        return device_coord == other.device_coord && core_coord == other.core_coord && core_type == other.core_type;
    }

    static constexpr auto attribute_names = std::forward_as_tuple("device_coord", "core_coord", "core_type");
    auto attribute_values() const { return std::forward_as_tuple(device_coord, core_coord, core_type); }
};

// Specifies how sender cores on a Virtual Mesh connect to receiver cores on the same or another Virtual Mesh.
// Used to determine which cores the socket config must be written to and the sender to receiver mapping.
// Cannot reuse senders and receivers in a single socket context. Each socket connection is 1:1.
struct SocketConnection {
    MeshCoreCoord sender_core;
    MeshCoreCoord receiver_core;

    // User-provided constructor to make this non-aggregate (prevents ambiguity with Reflectable concept)
    SocketConnection() = default;
    SocketConnection(const MeshCoreCoord& sender_core, const MeshCoreCoord& receiver_core) :
        sender_core(sender_core), receiver_core(receiver_core) {}

    bool operator==(const SocketConnection& other) const {
        return sender_core == other.sender_core && receiver_core == other.receiver_core;
    }

    static constexpr auto attribute_names = std::forward_as_tuple("sender_core", "receiver_core");
    auto attribute_values() const { return std::forward_as_tuple(sender_core, receiver_core); }
};

// Specifies how memory is allocated for this socket.
// Socket memory is allocated in lockstep across each MeshDevice.
struct SocketMemoryConfig {
    BufferType socket_storage_type = BufferType::L1;
    uint32_t fifo_size = 0;
    // Up to the user: Can tie socket lifetime to sub device lifetime and regen socket
    // each time SD is loaded Or keep socket persistent in global mem pool and use across SD.
    // TODO: Should data cores be on a different sub device?
    std::optional<SubDeviceId> sender_sub_device = std::nullopt;
    std::optional<SubDeviceId> receiver_sub_device = std::nullopt;
    // Allocate the socket buffers per-core, only on their endpoint (device, core), instead of on every worker core of
    // every device: the receiver's FIFO and config buffer, and the sender's config buffer when the sender is a single
    // (device, core). Needs L1 storage and TT_METAL_ALLOCATOR_MODE_HYBRID=1 set before the device is opened, and the
    // rank that builds a per-core endpoint must drive that endpoint's device.
    bool per_core_allocation = false;

    // User-provided constructor to make this non-aggregate (prevents ambiguity with Reflectable concept)
    SocketMemoryConfig() = default;
    SocketMemoryConfig(
        BufferType socket_storage_type,
        uint32_t fifo_size,
        std::optional<SubDeviceId> sender_sub_device = std::nullopt,
        std::optional<SubDeviceId> receiver_sub_device = std::nullopt,
        bool per_core_allocation = false) :
        socket_storage_type(socket_storage_type),
        fifo_size(fifo_size),
        sender_sub_device(sender_sub_device),
        receiver_sub_device(receiver_sub_device),
        per_core_allocation(per_core_allocation) {}

    static constexpr auto attribute_names = std::forward_as_tuple(
        "socket_storage_type", "fifo_size", "sender_sub_device", "receiver_sub_device", "per_core_allocation");
    auto attribute_values() const {
        return std::forward_as_tuple(
            socket_storage_type, fifo_size, sender_sub_device, receiver_sub_device, per_core_allocation);
    }
};

// A socket config fully specifies the following:
// 1. The physical connections making up a socket (can only support single sender to single receiver -> cannot reuse
// sender and receiver cores in a socket)
// 2. Memory allocations required to setup the socket.
struct SocketConfig {
    std::vector<SocketConnection> socket_connection_config;
    SocketMemoryConfig socket_mem_config;
    // Specifies the ranks of the sender and receiver hosts in a multi-host context.
    // When a socket is constructed via explicit ranks, those ranks define the
    // point-to-point handshake participants only. SocketConnection device
    // coordinates remain canonical logical mesh coordinates within the sender
    // and receiver meshes.
    std::optional<tt::tt_fabric::MeshId> sender_mesh_id = std::nullopt;
    std::optional<tt::tt_fabric::MeshId> receiver_mesh_id = std::nullopt;
    multihost::Rank sender_rank{0};
    multihost::Rank receiver_rank{0};
    std::shared_ptr<multihost::DistributedContext> distributed_context = nullptr;

    SocketConfig() = default;

    SocketConfig(
        const std::vector<SocketConnection>& socket_connection_config,
        const SocketMemoryConfig& socket_mem_config,
        std::optional<tt::tt_fabric::MeshId> sender_mesh_id = std::nullopt,
        std::optional<tt::tt_fabric::MeshId> receiver_mesh_id = std::nullopt,
        const std::shared_ptr<multihost::DistributedContext>& distributed_context = nullptr) :
        socket_connection_config(socket_connection_config),
        socket_mem_config(socket_mem_config),
        sender_mesh_id(sender_mesh_id),
        receiver_mesh_id(receiver_mesh_id),
        distributed_context(distributed_context) {}

    SocketConfig(
        const std::vector<SocketConnection>& socket_connection_config,
        const SocketMemoryConfig& socket_mem_config,
        multihost::Rank sender_rank,
        multihost::Rank receiver_rank,
        const std::shared_ptr<multihost::DistributedContext>& distributed_context = nullptr) :
        socket_connection_config(socket_connection_config),
        socket_mem_config(socket_mem_config),
        sender_rank(sender_rank),
        receiver_rank(receiver_rank),
        distributed_context(distributed_context) {}

    static constexpr auto attribute_names = std::forward_as_tuple(
        "socket_connection_config",
        "socket_mem_config",
        "sender_mesh_id",
        "receiver_mesh_id",
        "sender_rank",
        "receiver_rank");
    auto attribute_values() const {
        return std::forward_as_tuple(
            socket_connection_config, socket_mem_config, sender_mesh_id, receiver_mesh_id, sender_rank, receiver_rank);
    }
};

enum class SocketEndpoint : uint8_t { SENDER, RECEIVER };

// Socket Handle exposed to the user.
// A user can use this object to allocate and open multiple connections between two different MeshDevices
// or within the same MeshDevice.
// The connectivity of sender/receiver endpoints over sockets is encapsulated in the socket_connection_config, passed
// through the socket_config object.
class MeshSocket {
public:
    // A rank-scoped socket is point-to-point between two ranks, so this returns early on every
    // other rank (a "null socket") and allocates nothing, including on ranks co-owning the
    // endpoint's mesh. Such a socket must therefore be fully per-core (see
    // socket_is_fully_per_core): its buffers then occupy L1 only on the two endpoint cores and a
    // co-owner has nothing to reserve. One needing lockstep buffers is rejected instead.
    MeshSocket(const std::shared_ptr<MeshDevice>& device, const SocketConfig& config);
    // Sockets can only be created in sender/receiver pairs.
    // With fifo_of, the receiver reuses that receiver socket's FIFO: same mesh device, receiver cores and storage, and
    // a fifo_size no larger than its. Both keep their own config buffers. The caller guarantees the two sockets never
    // hold pages at the same time.
    static std::pair<MeshSocket, MeshSocket> create_socket_pair(
        const std::shared_ptr<MeshDevice>& sender,
        const std::shared_ptr<MeshDevice>& receiver,
        const SocketConfig& base_config,
        const MeshSocket* fifo_of = nullptr);
    // Access the data-buffer associated with the socket on the receiver mesh. Can only be queried for receiver sockets.
    std::shared_ptr<MeshBuffer> get_data_buffer() const;
    // Access the config buffer associated with this socket.
    std::shared_ptr<MeshBuffer> get_config_buffer() const;
    // The L1 address of the config buffer, as handed to device kernels and to the peer descriptor. A per-core config
    // buffer is on its endpoint's device only, so only the rank that drives that device has one.
    DeviceAddr get_config_buffer_address() const;
    // L1 address of a receiver's FIFO.
    DeviceAddr get_data_buffer_address() const;
    // Offset of the first downstream's bytes_acked word in a sender core's config buffer.
    static uint32_t sender_bytes_acked_offset(uint32_t l1_alignment);
    // Access the underlying configuration of the instantiated socket (connectivity of senders/receivers and the socket
    // memory config).
    const SocketConfig& get_config() const;
    // Access the socket endpoint type (SENDER or RECEIVER).
    SocketEndpoint get_socket_endpoint_type() const { return socket_endpoint_type_; }
    // Returns true when this socket was constructed from explicit sender/receiver
    // ranks and therefore uses pairwise rank-scoped handshake semantics.
    bool is_rank_scoped_socket() const { return rank_scoped_socket_; }

    tt::tt_fabric::FabricNodeId get_fabric_node_id(SocketEndpoint endpoint, const MeshCoordinate& coord) const;

    std::vector<MeshCoreCoord> get_active_cores() const;

    MeshDevice* get_mesh_device() const;
    static constexpr auto attribute_names =
        std::forward_as_tuple("config", "socket_endpoint_type", "fabric_node_id_map");
    auto attribute_values() const { return std::forward_as_tuple(config_, socket_endpoint_type_, fabric_node_id_map_); }

private:
    // One endpoint of a socket pair; a receiver may reuse fifo_of's FIFO.
    MeshSocket(
        const std::shared_ptr<MeshDevice>& device,
        const SocketConfig& config,
        SocketEndpoint socket_endpoint_type,
        const MeshSocket* fifo_of = nullptr);
    // Allocates the config buffer and receiver FIFO, or takes fifo_of's FIFO.
    void allocate_buffers(const std::shared_ptr<MeshDevice>& device, const MeshSocket* fifo_of = nullptr);
    // Takes fifo_of's receiver FIFO instead of allocating one.
    void share_fifo(const MeshDevice& device, const MeshSocket& fifo_of);
    void process_host_ranks(const tt::tt_fabric::ControlPlane& control_plane);
    void process_mesh_ids(const tt::tt_fabric::ControlPlane& control_plane);
    static SocketConfig populate_mesh_ids(
        const std::shared_ptr<MeshDevice>& sender,
        const std::shared_ptr<MeshDevice>& receiver,
        const SocketConfig& base_config);
    void connect_with_peer(const std::shared_ptr<multihost::DistributedContext>& context);

    std::shared_ptr<MeshBuffer> data_buffer_;
    std::shared_ptr<MeshBuffer> config_buffer_;
    // Idle Ethernet L1, in place of MeshBuffers.
    std::shared_ptr<IdleEthL1Allocation> idle_eth_data_;
    std::shared_ptr<IdleEthL1Allocation> idle_eth_config_;
    std::weak_ptr<MeshDevice> mesh_device_;
    SocketConfig config_;
    SocketEndpoint socket_endpoint_type_;
    bool rank_scoped_socket_ = false;
    std::unordered_map<multihost::Rank, multihost::Rank> rank_translation_table_;
    // TODO: replace with enchantum::array
    std::array<std::unordered_map<MeshCoordinate, tt::tt_fabric::FabricNodeId>, enchantum::count<SocketEndpoint>>
        fabric_node_id_map_;
};

}  // namespace tt::tt_metal::distributed

namespace std {
template <>
struct hash<tt::tt_metal::distributed::MeshCoreCoord> {
    size_t operator()(const tt::tt_metal::distributed::MeshCoreCoord& coord) const noexcept;
};
template <>
struct hash<tt::tt_metal::distributed::SocketConnection> {
    size_t operator()(const tt::tt_metal::distributed::SocketConnection& conn) const noexcept;
};
template <>
struct hash<tt::tt_metal::distributed::SocketConfig> {
    size_t operator()(const tt::tt_metal::distributed::SocketConfig& config) const noexcept;
};
template <>
struct hash<tt::tt_metal::distributed::MeshSocket> {
    size_t operator()(const tt::tt_metal::distributed::MeshSocket& socket) const noexcept;
};

}  // namespace std
