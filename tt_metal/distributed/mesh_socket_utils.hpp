// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <cstdint>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "tt_metal/hw/inc/hostdev/socket.h"

#include <unordered_set>

namespace tt::tt_metal::distributed {

// Whether endpoint is a claimed service core. Collective over a shared mesh, so every co-owner gets the owner's answer.
bool host_socket_endpoint_is_service_core(MeshDevice& mesh_device, const MeshCoreCoord& endpoint);

// Collective over a shared mesh: reject service endpoints before ranks enter different allocators.
// Returns whether endpoint is a claimed service core, the same answer on every co-owner.
bool validate_host_socket_allocation(MeshDevice& mesh_device, const MeshCoreCoord& endpoint);

// Host I/O is only valid on the rank that owns the endpoint. Sockets resolve this once at
// construction and check the stored answer on every I/O call: the real-time profiler receiver
// polls D2H sockets from its own thread, and MeshDevice::is_local reads the mesh view that
// reshape() replaces without a lock the receiver could take.
// Descriptor connectors have no MeshDevice and retain host I/O access.
bool rank_owns_host_socket_endpoint(const MeshDevice* mesh_device, const MeshCoreCoord& endpoint);
void validate_host_socket_access(bool rank_owns_endpoint, const MeshCoreCoord& endpoint);

// A host socket's region in a caller's L1 buffer: size bytes at offset of buffer's shard on endpoint's core. Checks
// only the buffer's mesh-wide layout, so every rank sharing the mesh reaches the same verdict, and returns the region's
// address: on endpoint's chip if this rank drives it, else on the first chip this rank drives (a per-core buffer's
// address on a chip another rank drives is unknown here), checked L1-aligned on endpoint's chip only.
DeviceAddr host_socket_l1_region_address(
    const MeshDevice& mesh_device,
    const MeshCoreCoord& endpoint,
    const MeshBuffer& buffer,
    uint32_t offset,
    uint32_t size);

struct SocketSenderSize {
    const uint32_t l1_alignment;
    const uint32_t md_size_bytes;
    const uint32_t ack_size_bytes;
    const uint32_t enc_size_bytes;

    explicit SocketSenderSize(uint32_t l1_alignment) :
        l1_alignment(l1_alignment),
        md_size_bytes(tt::align(sizeof(sender_socket_md), l1_alignment)),
        ack_size_bytes(tt::align(sizeof(uint32_t), l1_alignment)),
        enc_size_bytes(tt::align(sizeof(sender_downstream_encoding), l1_alignment)) {}
};

// Utiity struct used for Sender and Receiver Hanshaking.
// Each endpoint (sender/receiver) needs to know the following about its peer:
// 1. The socket config used to create the connection (this is used for validation to ensure that both endpoints
// correspond to the same socket config)
// 2. Addresses of the peer's socket config and data buffers
// 3. The Mesh and Chip IDs corresponding to the peer endpoint (to compute the fabric encoding)

// For single-host sockets, this struct can be directly used when writing the socket config to the MeshDevice.
// For multi-host sockets, this struct is serialized to a FlatBuffer and sent over the network to the peer endpoint.
struct SocketPeerDescriptor {
    SocketConfig config;
    DeviceAddr config_buffer_address = 0;
    DeviceAddr data_buffer_address = 0;
    multihost::Tag exchange_tag = multihost::Tag{0};
    // Fabric chip id of this endpoint's core per connection (socket_connection_config order),
    // resolved locally from its own MeshDevice. Lets the peer skip deriving the chip from a
    // submesh-local coord, which mis-resolves when a submesh spans several ranks. Empty if the
    // peer did not supply it; callers then fall back to the coordinate derivation.
    std::vector<uint32_t> local_chip_ids;
};

// True when `mesh_device` covers devices this rank does not drive, i.e. a submesh co-owned by
// several ranks.
bool mesh_is_coowned(const MeshDevice& mesh_device);

// The distinct (device, core) pairs this endpoint occupies.
std::unordered_set<MeshCoreCoord> socket_endpoint_cores(const SocketConfig& config, SocketEndpoint socket_endpoint);

// Whether this endpoint's config buffer is per-core rather than lockstep. Requires
// per_core_allocation, L1 storage, and a single (device, core) for the endpoint, since the peer
// descriptor carries one address per buffer.
bool socket_endpoint_uses_per_core_allocation(const SocketConfig& config, SocketEndpoint socket_endpoint);

// Whether every buffer of this socket is per-core and so occupies L1 only on its two endpoint
// cores, leaving nothing for a co-owning rank to reserve.
bool socket_is_fully_per_core(const SocketConfig& config);

// Allocates a per-core socket buffer on its endpoint device `device_coord` only and reports it to the Inspector, as
// MeshBuffer::create does. TT_FATALs when this rank does not drive that device, since it could not resolve the
// buffer's address.
std::shared_ptr<MeshBuffer> create_per_core_socket_buffer(
    const ReplicatedBufferConfig& replicated_config,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice& mesh_device,
    const MeshCoordinate& device_coord);

// Allocates a host socket's config buffer on a worker core and returns its address in config_buffer_address.
// Call it on every rank sharing the mesh, and not for a claimed service core.
// HYBRID allocator mode: the buffer is per-core on endpoint only, like the H2D data FIFO, so it takes no L1 from any
// other core or device. The rank driving endpoint's device allocates it and sends its address to the co-owners, which
// allocate nothing and get a null buffer.
// The endpoint core then has one per-core buffer more than the other cores. A per-core tensor allocated afterwards
// can get a different address on that core than elsewhere, the same as after an H2D data FIFO. A caller that needs
// equal per-core addresses on all cores and devices must allocate such tensors first, or reserve the same L1 on the
// other cores itself.
// LOCKSTEP allocator mode: a lockstep buffer, as before.
std::shared_ptr<MeshBuffer> create_host_socket_config_buffer(
    const ReplicatedBufferConfig& replicated_config,
    DeviceLocalBufferConfig device_local_config,
    MeshDevice& mesh_device,
    const MeshCoreCoord& endpoint,
    uint32_t& config_buffer_address);

// Create send/receive socket config buffers
std::shared_ptr<MeshBuffer> create_socket_config_buffer(
    const std::shared_ptr<MeshDevice>& device, const SocketConfig& config, SocketEndpoint socket_endpoint);

// Create socket data buffer on receiver
std::shared_ptr<MeshBuffer> create_socket_data_buffer(
    const std::shared_ptr<MeshDevice>& receiver, const SocketConfig& config);

// Write socket config data to allocated buffers
void write_socket_configs(
    const std::shared_ptr<MeshBuffer>& config_buffer,
    const SocketPeerDescriptor& local_descriptor,
    const SocketPeerDescriptor& peer_descriptor,
    SocketEndpoint socket_endpoint,
    const std::shared_ptr<MeshDevice>& peer_device = nullptr);

SocketPeerDescriptor generate_local_endpoint_descriptor(
    const MeshSocket& socket_endpoint, std::optional<multihost::DistributedContextId> context_id = std::nullopt);

void forward_descriptor_to_peer(
    const SocketPeerDescriptor& desc,
    multihost::Rank peer_rank,
    const std::shared_ptr<const multihost::DistributedContext>& context);

void forward_descriptor_to_peer(
    const SocketPeerDescriptor& desc,
    SocketEndpoint socket_endpoint_type,
    const std::shared_ptr<const multihost::DistributedContext>& context,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table,
    const tt::tt_fabric::ControlPlane& control_plane);

SocketPeerDescriptor receive_and_verify_descriptor_from_peer(
    const SocketPeerDescriptor& desc,
    multihost::Rank peer_rank,
    const std::shared_ptr<const multihost::DistributedContext>& context);

SocketPeerDescriptor receive_and_verify_descriptor_from_peer(
    const SocketPeerDescriptor& desc,
    SocketEndpoint socket_endpoint_type,
    const std::shared_ptr<const multihost::DistributedContext>& context,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table,
    const tt::tt_fabric::ControlPlane& control_plane);

// Map each connection's endpoint coords to fabric node ids.
//
// An endpoint backed by a local MeshDevice resolves through it. For a remote endpoint, pass the chip
// ids the peer sent in its descriptor (SocketPeerDescriptor::local_chip_ids) -- the peer resolved
// them from its own device handle, so they stay correct when its submesh spans several ranks. When
// they are empty the coord is derived from the owning rank's host binding, which assumes the submesh
// begins at that rank's host slice.
std::array<std::unordered_map<MeshCoordinate, tt::tt_fabric::FabricNodeId>, 2> generate_fabric_node_id_map(
    const SocketConfig& config,
    const tt::tt_fabric::ControlPlane& control_plane,
    const std::shared_ptr<MeshDevice>& sender_device = nullptr,
    const std::shared_ptr<MeshDevice>& receiver_device = nullptr,
    const std::vector<uint32_t>& peer_sender_chip_ids = {},
    const std::vector<uint32_t>& peer_receiver_chip_ids = {});

std::vector<multihost::Rank> get_ranks_for_mesh_id(
    const tt::tt_fabric::ControlPlane& control_plane,
    tt_fabric::MeshId mesh_id,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table);

template <typename OperationType, typename... Args>
void execute_with_timeout(OperationType&& operation, Args&&... args) {
#if defined(TT_METAL_USE_EMULE)
    // The peers reach their sockets minutes apart under emulation (each JIT-compiles its own stage,
    // serialized by the dispatch lock), so a silicon-sized budget expires on skew rather than on a
    // real failure. Still bounded: this is a safety net, not a synchronization mechanism.
    static const float timeout_s = [] {
        constexpr float kDefault = 900.0f;
        const char* v = std::getenv("TT_EMULE_SOCKET_CONNECT_TIMEOUT_S");
        if (v == nullptr || v[0] == '\0') {
            return kDefault;
        }
        // Validate rather than trust strtof: a typo parses as 0 and expires instantly, and "nan"
        // makes `elapsed >= timeout` permanently false, which silently removes the bound entirely.
        char* end = nullptr;
        errno = 0;
        const float parsed = std::strtof(v, &end);
        if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(parsed) || parsed <= 0.0f) {
            std::fprintf(
                stderr,
                "[EMULE] ignoring TT_EMULE_SOCKET_CONNECT_TIMEOUT_S=\"%s\": expected a positive finite "
                "number of seconds; using %.0fs.\n",
                v,
                static_cast<double>(kDefault));
            return kDefault;
        }
        return parsed;
    }();
    const auto timeout = std::chrono::duration<float>(timeout_s);
#else
    const auto timeout = std::chrono::duration<float>(10.0f);
#endif

    std::atomic<bool> completed{false};
    std::atomic<bool> failed{false};
    std::exception_ptr exception_ptr{nullptr};

    std::thread thread([&]() {
        try {
            operation(std::forward<Args>(args)...);
            completed = true;
        } catch (...) {
            exception_ptr = std::current_exception();
            failed = true;
        }
    });

    auto start = std::chrono::steady_clock::now();
    while (!completed && !failed) {
        std::this_thread::yield();
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration<float>(now - start).count();
        if (elapsed >= timeout.count()) {
            thread.detach();
            TT_THROW(
                "Timed out trying to establish a socket connection. Please ensure that the socket is being created on "
                "all hosts mapped to the requested meshes.");
        }
    }

    if (thread.joinable()) {
        thread.join();
    }

    if (failed && exception_ptr) {
        std::rethrow_exception(exception_ptr);
    }
}

}  // namespace tt::tt_metal::distributed
