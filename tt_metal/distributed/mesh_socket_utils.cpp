// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string_view>
#include <tt_stl/fmt.hpp>
#include "tt_metal/distributed/mesh_socket_utils.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_device_view_impl.hpp"
#include "impl/context/metal_context.hpp"
#include <internal/service/service_core_manager.hpp>
#include "impl/context/metal_env_impl.hpp"
#include "impl/debug/inspector/inspector.hpp"
#include "tt_metal/distributed/mesh_socket_serialization.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <internal/mesh_device.hpp>

using namespace tt::tt_metal::distributed::multihost;

namespace tt::tt_metal::distributed {

bool host_socket_endpoint_is_service_core(MeshDevice& mesh_device, const MeshCoreCoord& endpoint) {
    uint32_t local_service_core = 0;
    if (mesh_device.is_local(endpoint.device_coord)) {
        auto* device = internal::get_device(mesh_device, endpoint.device_coord);
        auto& service = mesh_device.impl().metal_context().get_service_core_manager();
        local_service_core = service.claimed_cores(device->id()).contains(endpoint.core_coord) ? 1 : 0;
    }
    const auto& context = mesh_device.impl().coowner_context();
    if (!context) {
        return local_service_core != 0;
    }
    uint32_t service_core = 0;
    context->all_reduce(
        ttsl::Span<uint32_t>(&local_service_core, 1), ttsl::Span<uint32_t>(&service_core, 1), ReduceOp::MAX);
    return service_core != 0;
}

bool validate_host_socket_allocation(MeshDevice& mesh_device, const MeshCoreCoord& endpoint) {
    const bool service_core = host_socket_endpoint_is_service_core(mesh_device, endpoint);
    if (!mesh_device.impl().coowner_context()) {
        return service_core;
    }
    // TT_METAL_SOCKET_COOWNERS_MIRROR=1 (see mesh_socket.cpp): every co-owner builds the same host socket on its own
    // chips' service cores, so the claim is symmetric across the shared mesh.
    if (mesh_device.impl().metal_env().get_rtoptions().get_socket_coowners_mirror()) {
        return service_core;
    }
    TT_FATAL(!service_core, "Host sockets on shared meshes do not support claimed service-core endpoints.");
    return service_core;
}

bool rank_owns_host_socket_endpoint(const MeshDevice* mesh_device, const MeshCoreCoord& endpoint) {
    return !mesh_device || mesh_device->is_local(endpoint.device_coord);
}

void validate_host_socket_access(bool rank_owns_endpoint, const MeshCoreCoord& endpoint) {
    TT_FATAL(rank_owns_endpoint, "Host socket I/O requires the rank owning endpoint {}.", endpoint.device_coord);
}

DeviceAddr host_socket_l1_region_address(
    const MeshDevice& mesh_device,
    const MeshCoreCoord& endpoint,
    const MeshBuffer& buffer,
    uint32_t offset,
    uint32_t size) {
    TT_FATAL(buffer.is_allocated(), "A host socket's L1 buffer must be allocated.");
    TT_FATAL(buffer.device() == &mesh_device, "A host socket's L1 buffer must be on the socket's mesh device.");
    const auto& local_config = buffer.device_local_config();
    TT_FATAL(local_config.buffer_type == BufferType::L1, "A host socket's buffer must be in L1.");
    const auto& sharding = local_config.sharding_args;
    bool on_core = false;
    if (const auto& spec = sharding.buffer_distribution_spec()) {
        const auto& cores = spec->cores_with_data();
        on_core = std::find(cores.begin(), cores.end(), endpoint.core_coord) != cores.end();
    } else if (const auto& spec = sharding.shard_spec()) {
        on_core = spec->grid().contains(endpoint.core_coord);
    }
    TT_FATAL(
        is_sharded(sharding.buffer_layout()) && on_core,
        "A host socket's L1 buffer must be sharded with a shard on the socket's core ({}, {}).",
        endpoint.core_coord.x,
        endpoint.core_coord.y);
    const uint32_t l1_alignment = mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    TT_FATAL(offset % l1_alignment == 0, "Host socket offset {} in its L1 buffer must be L1-aligned.", offset);
    const DeviceAddr shard_size = buffer.aligned_size_per_bank();
    TT_FATAL(
        static_cast<DeviceAddr>(offset) + size <= shard_size,
        "Host socket region [{}, {}) does not fit the {} B shard of its L1 buffer.",
        offset,
        static_cast<DeviceAddr>(offset) + size,
        shard_size);
    // A per-core buffer places each chip's shard on its own and leaves the mesh-wide address at zero, so read a chip's
    // shard: the endpoint chip's where this rank drives it, else the reference (first local) chip's.
    const bool owner = mesh_device.is_local(endpoint.device_coord);
    const Buffer& device_buffer =
        owner ? *buffer.get_device_buffer(endpoint.device_coord) : *buffer.get_reference_buffer();
    const DeviceAddr address =
        experimental::per_core_allocation::get_shard_base_address(device_buffer, endpoint.core_coord) + offset;
    TT_FATAL(!owner || address % l1_alignment == 0, "Host socket address 0x{:x} must be L1-aligned.", address);
    return address;
}

namespace {

// Need to index the connections to properly read the FabricNodeId from peer descriptor.
// This will get cleaned up with the improved socket APIs. See Issue #27207
std::unordered_map<MeshCoordinate, std::unordered_map<CoreCoord, std::vector<std::pair<uint32_t, SocketConnection>>>>
group_socket_connections(const SocketConfig& config, SocketEndpoint socket_endpoint) {
    bool is_sender = socket_endpoint == SocketEndpoint::SENDER;
    // Group by endpoint device coordinate, then by endpoint core
    std::
        unordered_map<MeshCoordinate, std::unordered_map<CoreCoord, std::vector<std::pair<uint32_t, SocketConnection>>>>
            grouped_connections;
    uint32_t conn_idx = 0;
    for (const auto& connection : config.socket_connection_config) {
        const auto& core = is_sender ? connection.sender_core : connection.receiver_core;
        grouped_connections[core.device_coord][core.core_coord].push_back(std::make_pair(conn_idx++, connection));
    }
    return grouped_connections;
}

std::unordered_map<SocketConnection, uint32_t> get_receiver_ids_per_sender(const SocketConfig& config) {
    std::unordered_map<SocketConnection, uint32_t> connection_to_receiver_id;
    std::unordered_map<MeshCoreCoord, uint32_t> sender_counter;

    // Assign unique IDs starting from 0 for each sender
    for (const auto& connection : config.socket_connection_config) {
        uint32_t receiver_id = sender_counter[connection.sender_core]++;
        connection_to_receiver_id[connection] = receiver_id;
    }

    return connection_to_receiver_id;
}

// Get the maximum number of downstreams per sender core to calculate size of the metadata buffer.
// This will get cleaned up along with improved socket APIs. See Issue #27207
uint32_t get_max_num_downstreams_per_core(const SocketConfig& config) {
    std::unordered_map<MeshCoreCoord, uint32_t> num_downstreams_per_core;
    uint32_t max_num_downstreams = 0;
    for (const auto& connection : config.socket_connection_config) {
        num_downstreams_per_core[connection.sender_core]++;
        max_num_downstreams = std::max(max_num_downstreams, num_downstreams_per_core[connection.sender_core]);
    }
    return max_num_downstreams;
}

void validate_fabric_config_for_sockets(
    tt_fabric::FabricConfig fabric_config, tt_fabric::FabricNodeId sender_node, tt_fabric::FabricNodeId recv_node) {
    if (sender_node != recv_node) {
        TT_FATAL(
            fabric_config != tt_fabric::FabricConfig::DISABLED,
            "Can only create multi-device sockets with fabric enabled.");
    }

    static const std::unordered_set<tt_fabric::FabricConfig> supported_fabrics = {
        tt_fabric::FabricConfig::FABRIC_1D,
        tt_fabric::FabricConfig::FABRIC_1D_RING,
        tt_fabric::FabricConfig::FABRIC_2D,
        tt_fabric::FabricConfig::FABRIC_2D_TORUS_X,
        tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y,
        tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt_fabric::FabricConfig::DISABLED,  // Fabric can be disabled as long as socket endpoints are on the same
                                            // physical device

    };

    bool fabric_config_supported = supported_fabrics.contains(fabric_config);
    TT_FATAL(fabric_config_supported, "Unsupported Fabric Config for Sockets specified {}", fabric_config);
}

// This does not return a FabricNodeId because for 1D fabric, we return a distance between the sender and receiver
// instead of a chip id (FabricNodeId also stores its chip_id as uint32_t)
std::pair<tt_fabric::MeshId, uint32_t> get_sender_receiver_chip_fabric_encoding(
    const tt_fabric::ControlPlane& control_plane,
    tt_fabric::FabricNodeId sender_node_id,
    tt_fabric::FabricNodeId recv_node_id,
    tt_fabric::FabricConfig fabric_config,
    SocketEndpoint socket_endpoint) {
    bool is_sender = socket_endpoint == SocketEndpoint::SENDER;

    validate_fabric_config_for_sockets(fabric_config, sender_node_id, recv_node_id);

    if (fabric_config == tt_fabric::FabricConfig::FABRIC_1D or
        fabric_config == tt_fabric::FabricConfig::FABRIC_1D_RING) {
        // 1D Fabric requires passing in the number of hops between the sender and receiver
        // Assume 1D is a single mesh
        TT_FATAL(
            sender_node_id.mesh_id == recv_node_id.mesh_id,
            "1D Fabric requires sender and receiver to be on the same mesh");
        auto mesh_id = is_sender ? sender_node_id.mesh_id : recv_node_id.mesh_id;
        auto mesh_shape = control_plane.get_physical_mesh_shape(mesh_id);
        TT_FATAL(mesh_shape.dims() == 2, "1D Fabric requires a 2D mesh");
        MeshCoordinate sender_global_coord =
            MeshCoordinate(sender_node_id.chip_id / mesh_shape[1], sender_node_id.chip_id % mesh_shape[1]);
        MeshCoordinate recv_global_coord =
            MeshCoordinate(recv_node_id.chip_id / mesh_shape[1], recv_node_id.chip_id % mesh_shape[1]);
        TT_FATAL(
            sender_global_coord[0] == recv_global_coord[0] || sender_global_coord[1] == recv_global_coord[1],
            "Sender and receiver chips must be in the same row or column when using 1D Line Fabric");

        // Calculate the number of hops between the sender and receiver needed for 1D Fabric
        // mesh_id is a don't care value for 1D Fabric
        return std::make_pair(
            mesh_id,
            std::abs(static_cast<int>(sender_global_coord[0]) - static_cast<int>(recv_global_coord[0])) +
                std::abs(static_cast<int>(sender_global_coord[1]) - static_cast<int>(recv_global_coord[1])));
    }  // 2D/Mesh Fabric requires looking up "logical" encodings from the control plane
    if (is_sender) {
        return {recv_node_id.mesh_id, recv_node_id.chip_id};
    }
    return {sender_node_id.mesh_id, sender_node_id.chip_id};
}

// Validate the remote descriptor received from the peer against the local descriptor.
// This is done when:
// 1. Consolidating descriptors across hosts in a Big Mesh (validate validate_buffer_addresses = true in this case),
//    due the lock-step allocation of buffers across a mesh.
// 2. Exchanging descriptors between the controller host and all peers.
void validate_remote_desc(
    const SocketPeerDescriptor& local_desc,
    const SocketPeerDescriptor& remote_desc,
    bool validate_buffer_addresses = true) {
    // Verify that socket connection config matches
    TT_FATAL(
        local_desc.config.socket_connection_config.size() == remote_desc.config.socket_connection_config.size(),
        "Mismatch in number of socket connections during handshake.");
    for (size_t i = 0; i < local_desc.config.socket_connection_config.size(); ++i) {
        const auto& local_conn = local_desc.config.socket_connection_config[i];
        const auto& remote_conn = remote_desc.config.socket_connection_config[i];
        TT_FATAL(local_conn.sender_core == remote_conn.sender_core, "Mismatch in sender core during handshake.");
        TT_FATAL(local_conn.receiver_core == remote_conn.receiver_core, "Mismatch in receiver core during handshake.");
    }
    // Verify that socket memory config matches
    TT_FATAL(
        local_desc.config.socket_mem_config.socket_storage_type ==
            remote_desc.config.socket_mem_config.socket_storage_type,
        "Mismatch in socket storage type during handshake.");
    TT_FATAL(
        local_desc.config.socket_mem_config.fifo_size == remote_desc.config.socket_mem_config.fifo_size,
        "Mismatch in socket FIFO size during handshake.");

    TT_FATAL(
        local_desc.config.socket_mem_config.sender_sub_device == remote_desc.config.socket_mem_config.sender_sub_device,
        "Mismatch in sender sub-device during handshake.");

    TT_FATAL(
        local_desc.config.socket_mem_config.receiver_sub_device ==
            remote_desc.config.socket_mem_config.receiver_sub_device,
        "Mismatch in receiver sub-device during handshake.");

    TT_FATAL(
        local_desc.config.socket_mem_config.per_core_allocation ==
            remote_desc.config.socket_mem_config.per_core_allocation,
        "Mismatch in socket per-core allocation flag during handshake.");
    if (validate_buffer_addresses) {
        TT_FATAL(
            local_desc.config_buffer_address == remote_desc.config_buffer_address,
            "Mismatch in config buffer address during handshake.");
        TT_FATAL(
            local_desc.data_buffer_address == remote_desc.data_buffer_address,
            "Mismatch in data buffer address during handshake.");
    }
    // Verify that the mesh IDs match
    TT_FATAL(
        local_desc.config.sender_mesh_id.value() == remote_desc.config.sender_mesh_id.value(),
        "Mismatch in sender mesh ID during handshake.");
    TT_FATAL(
        local_desc.config.receiver_mesh_id.value() == remote_desc.config.receiver_mesh_id.value(),
        "Mismatch in receiver mesh ID during handshake.");
}

Tag generate_descriptor_exchange_tag(tt_fabric::MeshId peer_mesh_id, std::optional<DistributedContextId> context_id) {
    // Generate a unique id to tag the exchange of socket peer
    // descriptors between the sender and receiver.
    // This is used to ensure that the sender and receiver are
    // exchanging the correct descriptors.
    static std::unordered_map<DistributedContextId, std::unordered_map<tt_fabric::MeshId, uint32_t>> exchange_tags;
    DistributedContextId unique_context_id = context_id.value_or(DistributedContext::get_current_world()->id());
    return Tag{static_cast<int>(exchange_tags[unique_context_id][peer_mesh_id]++)};
}

Tag generate_rank_scoped_exchange_tag(
    Rank sender_rank, Rank receiver_rank, std::optional<DistributedContextId> context_id) {
    // Rank-scoped sockets are pairwise between the owning sender/receiver
    // ranks, even when the endpoints live on different meshes. Key the counter
    // on the ordered rank pair so both sides deterministically produce the same
    // tag independent of mesh participation.
    static std::unordered_map<DistributedContextId, std::unordered_map<uint64_t, uint32_t>> exchange_tags;
    DistributedContextId unique_context_id = context_id.value_or(DistributedContext::get_current_world()->id());
    uint64_t pair_key = (static_cast<uint64_t>(*sender_rank) << 32) | static_cast<uint64_t>(*receiver_rank);
    return Tag{static_cast<int>(exchange_tags[unique_context_id][pair_key]++)};
}
}  // namespace

bool mesh_is_coowned(const MeshDevice& mesh_device) {
    const auto& view = mesh_device.get_view();
    return view.num_devices() != view.impl().get_devices().size();
}

std::unordered_set<MeshCoreCoord> socket_endpoint_cores(const SocketConfig& config, SocketEndpoint socket_endpoint) {
    const bool is_sender = socket_endpoint == SocketEndpoint::SENDER;
    std::unordered_set<MeshCoreCoord> cores;
    for (const auto& connection : config.socket_connection_config) {
        cores.insert(is_sender ? connection.sender_core : connection.receiver_core);
    }
    return cores;
}

bool socket_endpoint_uses_per_core_allocation(const SocketConfig& config, SocketEndpoint socket_endpoint) {
    const auto& mem_config = config.socket_mem_config;
    if (!mem_config.per_core_allocation || mem_config.socket_storage_type != BufferType::L1) {
        return false;
    }
    // A per-core buffer holds a different address per core while the peer descriptor carries one
    // address per buffer, so this requires a single (device, core) -- the same restriction
    // create_socket_data_buffer places on receivers. A fan-out sender stays lockstep.
    return socket_endpoint_cores(config, socket_endpoint).size() == 1;
}

bool socket_is_fully_per_core(const SocketConfig& config) {
    return socket_endpoint_uses_per_core_allocation(config, SocketEndpoint::SENDER) &&
           socket_endpoint_uses_per_core_allocation(config, SocketEndpoint::RECEIVER);
}

// Logical core -> page index within the shard of the config buffer on a local device, used by
// write_socket_configs to find the entry for a given socket core.
//
// A lockstep config buffer reads this off the device buffer's page mapping. A per-core config
// buffer needs no page mapping: per-core requires a single (device, core) for the endpoint, so
// the shard is one page belonging to that core.
std::unordered_map<CoreCoord, uint32_t> config_buffer_core_to_id(
    const std::shared_ptr<MeshBuffer>& config_buffer,
    const MeshCoordinate& device_coord,
    const SocketConfig& config,
    SocketEndpoint socket_endpoint) {
    if (socket_endpoint_uses_per_core_allocation(config, socket_endpoint)) {
        const auto cores = socket_endpoint_cores(config, socket_endpoint);
        return {{cores.begin()->core_coord, 0}};
    }
    return config_buffer->get_device_buffer(device_coord)->get_buffer_page_mapping()->core_to_core_id;
}

std::shared_ptr<MeshBuffer> create_per_core_socket_buffer(
    const ReplicatedBufferConfig& replicated_config,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice& mesh_device,
    const MeshCoordinate& device_coord) {
    TT_FATAL(
        mesh_device.is_local(device_coord),
        "A per-core socket buffer lives only on its endpoint device {}, which this rank does not drive. Create the "
        "socket on the rank that drives that device (a rank-scoped socket), or set per_core_allocation to false.",
        device_coord);
    auto buffer = experimental::per_core_allocation::create_on_single_device(
        replicated_config, device_local_config, &mesh_device, device_coord);
    Inspector::mesh_buffer_allocated(buffer.get());
    return buffer;
}

std::shared_ptr<MeshBuffer> create_host_socket_config_buffer(
    const ReplicatedBufferConfig& replicated_config,
    DeviceLocalBufferConfig device_local_config,
    MeshDevice& mesh_device,
    const MeshCoreCoord& endpoint,
    uint32_t& config_buffer_address) {
    const bool endpoint_is_local = mesh_device.is_local(endpoint.device_coord);
    const auto& context = mesh_device.impl().coowner_context();
    // Read the mode through the mesh's own context, as the allocation below resolves it. A rank that does not drive
    // the endpoint device needs the co-owners' context to learn the address; without one it keeps the lockstep buffer.
    const bool per_core = mesh_device.impl().metal_env().get_rtoptions().get_allocator_mode_hybrid() &&
                          (endpoint_is_local || context != nullptr);
    if (!per_core) {
        auto buffer = MeshBuffer::create(replicated_config, device_local_config, &mesh_device);
        config_buffer_address = buffer->address();
        return buffer;
    }

    // Sent in place of the address when the allocation failed, so that the co-owners fail too instead of waiting.
    constexpr uint32_t allocation_failed = std::numeric_limits<uint32_t>::max();
    std::shared_ptr<MeshBuffer> buffer;
    uint32_t local_address = 0;
    std::exception_ptr failure;
    if (endpoint_is_local) {
        try {
            experimental::per_core_allocation::set_per_core_allocation(device_local_config.sharding_args, true);
            buffer = create_per_core_socket_buffer(
                replicated_config, device_local_config, mesh_device, endpoint.device_coord);
            // A per-core buffer has no lockstep address(); ask for the address on its one core.
            local_address = static_cast<uint32_t>(experimental::per_core_allocation::get_per_core_address(
                *buffer, endpoint.device_coord, endpoint.core_coord));
        } catch (...) {
            failure = std::current_exception();
            local_address = allocation_failed;
        }
    }
    // Only the rank driving the endpoint device knows the address. Co-owners send 0, so the maximum is that address.
    uint32_t shared_address = local_address;
    if (context) {
        context->all_reduce(
            ttsl::Span<uint32_t>(&local_address, 1), ttsl::Span<uint32_t>(&shared_address, 1), ReduceOp::MAX);
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    TT_FATAL(
        shared_address != allocation_failed,
        "The rank driving device {} failed to allocate the host socket config buffer.",
        endpoint.device_coord);
    // With TT_METAL_SOCKET_COOWNERS_MIRROR=1 several co-owners can own a socket in this same call, so a rank that
    // allocated keeps its own address.
    config_buffer_address = endpoint_is_local ? local_address : shared_address;
    TT_FATAL(
        config_buffer_address != 0,
        "No rank sharing the mesh allocated the host socket config buffer on device {}.",
        endpoint.device_coord);
    return buffer;
}

std::shared_ptr<MeshBuffer> create_socket_config_buffer(
    const std::shared_ptr<MeshDevice>& device, const SocketConfig& config, SocketEndpoint socket_endpoint) {
    const auto& socket_connections = config.socket_connection_config;
    const auto& socket_mem_config = config.socket_mem_config;
    bool is_sender = socket_endpoint == SocketEndpoint::SENDER;
    uint32_t config_buffer_size = 0;
    if (is_sender) {
        const auto max_num_downstreams = get_max_num_downstreams_per_core(config);
        const SocketSenderSize sender_size(device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
        config_buffer_size =
            sender_size.md_size_bytes + max_num_downstreams * (sender_size.ack_size_bytes + sender_size.enc_size_bytes);
    } else {
        config_buffer_size = sizeof(receiver_socket_md);
    }
    std::set<CoreRange> all_cores_set;
    std::unordered_map<MeshCoordinate, std::set<CoreRange>> socket_cores_per_device;
    for (const auto& connection : socket_connections) {
        const auto& socket_device =
            is_sender ? connection.sender_core.device_coord : connection.receiver_core.device_coord;
        const auto& socket_core = is_sender ? connection.sender_core.core_coord : connection.receiver_core.core_coord;
        TT_FATAL(
            is_sender || socket_cores_per_device[socket_device].insert(socket_core).second,
            "Cannot reuse receiver cores in a single socket.");
        all_cores_set.insert(socket_core);
    }

    auto all_cores = CoreRangeSet(all_cores_set);
    auto num_cores = all_cores_set.size();
    auto total_config_buffer_size = num_cores * config_buffer_size;

    auto shard_params =
        ShardSpecBuffer(all_cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {static_cast<uint32_t>(num_cores), 1});

    // A lockstep config buffer is replicated across the mesh, which is correct whenever every
    // co-owner allocates it (create_socket_pair, mesh-scoped sockets). Only the rank-scoped path
    // skips co-owners; that precondition is checked once in the MeshSocket constructor.
    auto sharding_args = BufferShardingArgs(shard_params, TensorMemoryLayout::HEIGHT_SHARDED);
    const bool per_core = socket_endpoint_uses_per_core_allocation(config, socket_endpoint);
    if (per_core) {
        TT_FATAL(
            device->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid(),
            "Per-core socket allocation requires the device to be opened with AllocatorMode::HYBRID "
            "(set TT_METAL_ALLOCATOR_MODE_HYBRID=1 before opening the device).");
        experimental::per_core_allocation::set_per_core_allocation(sharding_args, true);
    }

    DeviceLocalBufferConfig buffer_specs = {
        .page_size = config_buffer_size,
        .buffer_type = BufferType::L1,
        .sharding_args = sharding_args,
        .bottom_up = std::nullopt,
        .sub_device_id = is_sender ? socket_mem_config.sender_sub_device : socket_mem_config.receiver_sub_device,
    };

    if (buffer_specs.sub_device_id.has_value()) {
        auto sub_device_id = buffer_specs.sub_device_id.value();
        auto device_cores = device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id);
        auto device_cores_set = CoreRangeSet(device_cores);
        TT_FATAL(device_cores_set.contains(all_cores), "Socket cores must be contained in the specified sub device");
    }

    ReplicatedBufferConfig mesh_buffer_specs{
        .size = total_config_buffer_size,
    };

    if (per_core) {
        // Per-core requires a single (device, core) for the endpoint, so only that device needs the buffer.
        const MeshCoreCoord endpoint = *socket_endpoint_cores(config, socket_endpoint).begin();
        return create_per_core_socket_buffer(mesh_buffer_specs, buffer_specs, *device, endpoint.device_coord);
    }
    return MeshBuffer::create(mesh_buffer_specs, buffer_specs, device.get());
}

std::shared_ptr<MeshBuffer> create_socket_data_buffer(
    const std::shared_ptr<MeshDevice>& receiver, const SocketConfig& config) {
    const auto& socket_mem_config = config.socket_mem_config;

    uint32_t num_data_cores = 0;
    CoreRangeSet shard_grid;
    bool per_core = socket_mem_config.per_core_allocation;
    if (per_core) {
        TT_FATAL(
            socket_mem_config.socket_storage_type == BufferType::L1,
            "Per-core socket allocation is only supported for L1 storage (got {}).",
            socket_mem_config.socket_storage_type);
        std::unordered_set<MeshCoreCoord> receiver_cores;
        for (const auto& connection : config.socket_connection_config) {
            receiver_cores.insert(connection.receiver_core);
        }
        TT_FATAL(
            receiver_cores.size() == 1,
            "Per-core socket allocation (v1) supports exactly one distinct receiver core (device + core) per "
            "socket, but the connection config resolves to {} distinct (device, core) receivers. A per-core "
            "socket may not span multiple receiver cores or devices.",
            receiver_cores.size());

        TT_FATAL(
            receiver->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid(),
            "Per-core socket allocation requires the device to be opened with AllocatorMode::HYBRID "
            "(set TT_METAL_ALLOCATOR_MODE_HYBRID=1 before opening the device).");

        shard_grid = CoreRangeSet(receiver_cores.begin()->core_coord);
        num_data_cores = 1;
    } else if (socket_mem_config.socket_storage_type == BufferType::DRAM) {
        // Allocate DRAM Sharded Buffer
        shard_grid =
            CoreRange(CoreCoord(0, 0), CoreCoord(receiver->dram_grid_size().x - 1, receiver->dram_grid_size().y - 1));
        num_data_cores = receiver->dram_grid_size().x * receiver->dram_grid_size().y;
    } else {
        // Allocate Sharded buffer on worker cores
        auto receiver_sub_device_id = socket_mem_config.receiver_sub_device.value_or(SubDeviceId{0});
        shard_grid = receiver->worker_cores(HalProgrammableCoreType::TENSIX, receiver_sub_device_id);
        num_data_cores = receiver->num_worker_cores(HalProgrammableCoreType::TENSIX, receiver_sub_device_id);
    }
    // Allocate a shard of size fifo_size on each data core. User decides how these data-cores must be used
    const auto total_data_buffer_size = num_data_cores * socket_mem_config.fifo_size;
    auto sharding_args = BufferShardingArgs(
        ShardSpecBuffer(shard_grid, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_data_cores, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    if (per_core) {
        experimental::per_core_allocation::set_per_core_allocation(sharding_args, true);
    }
    DeviceLocalBufferConfig socket_data_buffer_specs = {
        .page_size = socket_mem_config.fifo_size,
        .buffer_type = socket_mem_config.socket_storage_type,
        .sharding_args = sharding_args,
        .bottom_up = std::nullopt,
        .sub_device_id = socket_mem_config.socket_storage_type == BufferType::DRAM
                             ? std::nullopt
                             : socket_mem_config.receiver_sub_device,
    };
    ReplicatedBufferConfig socket_data_mesh_buffer_specs{
        .size = total_data_buffer_size,
    };

    if (per_core) {
        // The single receiver (device, core) checked above is the only place the FIFO is needed.
        const auto& receiver_device = config.socket_connection_config.front().receiver_core.device_coord;
        return create_per_core_socket_buffer(
            socket_data_mesh_buffer_specs, socket_data_buffer_specs, *receiver, receiver_device);
    }
    return MeshBuffer::create(socket_data_mesh_buffer_specs, socket_data_buffer_specs, receiver.get());
}

void write_socket_configs(
    const std::shared_ptr<MeshBuffer>& config_buffer,
    const SocketPeerDescriptor& local_descriptor,
    const SocketPeerDescriptor& peer_descriptor,
    SocketEndpoint socket_endpoint,
    const std::shared_ptr<MeshDevice>& peer_device) {
    auto* mesh_device = config_buffer->device();
    bool is_sender = socket_endpoint == SocketEndpoint::SENDER;
    // The peer descriptor has already been validated to use the same socket
    // config. Keep using the local descriptor's config here so rank-scoped
    // metadata generated from the local MeshSocket stays available even though
    // the serialized peer descriptor does not carry that extra context.
    const auto& config = local_descriptor.config;
    auto grouped_connections = group_socket_connections(config, socket_endpoint);
    auto peer_config_buf_addr = peer_descriptor.config_buffer_address;
    auto& metal_env = mesh_device->impl().metal_env();
    const SocketSenderSize sender_size(metal_env.get_hal().get_alignment(HalMemType::L1));
    tt_fabric::FabricConfig fabric_config = metal_env.get_fabric_config();
    const auto receiver_ids_per_sender = get_receiver_ids_per_sender(config);
    const auto& control_plane = metal_env.get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& global_bindings = control_plane.get_global_logical_bindings();

    auto get_fabric_node_from_coord = [&](const MeshCoordinate& device_coord,
                                          const std::shared_ptr<MeshDevice>& peer_device,
                                          tt_fabric::MeshId peer_mesh_id,
                                          multihost::Rank peer_rank,
                                          uint32_t connection_idx) -> tt_fabric::FabricNodeId {
        if (peer_device) {
            return peer_device->get_fabric_node_id(device_coord);
        }
        // peer_device is null for rank-scoped cross-process sockets, so we can't ask the peer's
        // MeshDevice directly. Prefer the chip the peer resolved from its OWN device handle and sent
        // in its descriptor: it is authoritative, and it stays correct when the peer's submesh is
        // shared by several ranks (a 4x2 stage carved from two 4x1 host slices), where the fallback
        // below lands on the neighbouring chip. This value becomes the kernel's fabric destination.
        if (connection_idx < peer_descriptor.local_chip_ids.size()) {
            return tt_fabric::FabricNodeId(peer_mesh_id, peer_descriptor.local_chip_ids[connection_idx]);
        }
        // Fallback (peer sent no chip ids): resolve the peer's submesh-local coordinate to its GLOBAL
        // chip via the peer rank's host binding — without host_rank, coordinate_to_chip assumes
        // host-rank 0 and maps every cross-rank receiver into rank 0's chips (wrong destination ->
        // hang). This assumes the peer's submesh starts at that rank's host slice.
        auto it = global_bindings.find(peer_rank);
        std::optional<tt_fabric::MeshHostRankId> host_rank;
        if (it != global_bindings.end()) {
            host_rank = std::get<1>(it->second);
        }
        return tt_fabric::FabricNodeId(
            peer_mesh_id, mesh_graph.coordinate_to_chip(peer_mesh_id, device_coord, host_rank));
    };

    if (is_sender) {
        const auto max_num_downstreams = get_max_num_downstreams_per_core(config);
        const auto sender_total_size_bytes =
            sender_size.md_size_bytes +
            (max_num_downstreams * (sender_size.ack_size_bytes + sender_size.enc_size_bytes));
        std::vector<uint32_t> config_data(config_buffer->size() / sizeof(uint32_t), 0);

        for (const auto& [device_coord, cores_map] : grouped_connections) {
            // Only program sockets whose sender device is on this host's local mesh. Use
            // MeshDevice::is_local (the same local-ownership check #44890 introduced and uses
            // in global_semaphore.cpp): it tests the coordinate against this mesh_device's
            // own frame, so it works for both full-mesh coordinates (multi-host) and the
            // submesh-local coordinates used by rank-scoped stage sockets. The previous
            // get_coord_range(mesh_id, LOCAL).contains(device_coord) check only matched
            // full-mesh coords and silently skipped submesh-local ones (writing zeros).
            if (!mesh_device->is_local(device_coord)) {
                continue;
            }
            const auto core_to_core_id = config_buffer_core_to_id(config_buffer, device_coord, config, socket_endpoint);
            if (cores_map.size() > 1) {
                log_warning(
                    tt::LogAlways,
                    "Multiple sender cores on a single device may lead to errors due to Fabric limitations.");
            }
            for (const auto& [sender_core_coord, connections] : cores_map) {
                MeshCoreCoord sender_core = {device_coord, sender_core_coord};

                uint32_t idx = core_to_core_id.at(sender_core.core_coord);
                // write sender_socket_md (only once per sender core)
                uint32_t md_offset = idx * sender_total_size_bytes / sizeof(uint32_t);
                config_data[md_offset++] = 0;                     // bytes_sent
                config_data[md_offset++] = connections.size();    // num_downstreams
                config_data[md_offset++] = 0;                     // write_ptr (offset from downstream_fifo_addr)
                config_data[md_offset++] = peer_config_buf_addr;  // downstream_bytes_sent_addr
                config_data[md_offset++] = peer_descriptor.data_buffer_address;  // downstream_fifo_addr
                config_data[md_offset++] = config.socket_mem_config.fifo_size;   // downstream_fifo_total_size
                config_data[md_offset++] = 0;                                    // is_d2h

                // Write downstream encodings for each receiver of this sender core
                uint32_t enc_offset = (idx * sender_total_size_bytes + sender_size.md_size_bytes +
                                       sender_size.ack_size_bytes * connections.size()) /
                                      sizeof(uint32_t);

                // Write one encoding per receiver, ordered by receiver ID
                for (const auto& indexed_connection : connections) {
                    const auto& connection = indexed_connection.second;
                    MeshCoordinate recv_device_coord = connection.receiver_core.device_coord;
                    auto recv_virtual_core =
                        mesh_device->worker_core_from_logical_core(connection.receiver_core.core_coord);
                    tt_fabric::FabricNodeId recv_fabric_node_id = get_fabric_node_from_coord(
                        recv_device_coord,
                        peer_device,
                        config.receiver_mesh_id.value(),
                        config.receiver_rank,
                        indexed_connection.first);
                    uint32_t receiver_id = receiver_ids_per_sender.at(connection);
                    auto sender_node = mesh_device->get_fabric_node_id(sender_core.device_coord);
                    auto [downstream_mesh_id, downstream_chip_id] = get_sender_receiver_chip_fabric_encoding(
                        control_plane, sender_node, recv_fabric_node_id, fabric_config, SocketEndpoint::SENDER);
                    // Write to the correct slot based on receiver ID
                    uint32_t receiver_enc_offset =
                        enc_offset + (receiver_id * (sender_size.enc_size_bytes / sizeof(uint32_t)));
                    config_data[receiver_enc_offset] = *downstream_mesh_id;      // downstream_mesh_id
                    config_data[receiver_enc_offset + 1] = downstream_chip_id;   // downstream_chip_id
                    config_data[receiver_enc_offset + 2] = recv_virtual_core.y;  // downstream_noc_y
                    config_data[receiver_enc_offset + 3] = recv_virtual_core.x;  // downstream_noc_x
                }
            }
            distributed::WriteShard(mesh_device->mesh_command_queue(0), config_buffer, config_data, device_coord, true);
        }
    } else {
        std::vector<receiver_socket_md> config_data(
            config_buffer->size() / sizeof(receiver_socket_md), receiver_socket_md());

        for (const auto& [device_coord, cores_map] : grouped_connections) {
            // See the sender branch: use MeshDevice::is_local so submesh-local rank-scoped
            // socket coords are programmed (get_coord_range(..., LOCAL) only matches full-mesh
            // coords and skipped them, leaving the receiver config zeroed).
            if (!mesh_device->is_local(device_coord)) {
                continue;
            }
            const auto core_to_core_id = config_buffer_core_to_id(config_buffer, device_coord, config, socket_endpoint);

            for (const auto& [recv_core_coord, indexed_connections] : cores_map) {
                const auto& connection =
                    indexed_connections.front().second;  // Only one connection per receiver core for now
                MeshCoordinate sender_device_coord = connection.sender_core.device_coord;
                auto sender_virtual_core =
                    mesh_device->worker_core_from_logical_core(connection.sender_core.core_coord);
                tt_fabric::FabricNodeId sender_fabric_node_id = get_fabric_node_from_coord(
                    sender_device_coord,
                    peer_device,
                    config.sender_mesh_id.value(),
                    config.sender_rank,
                    indexed_connections.front().first);
                MeshCoreCoord recv_core = {device_coord, recv_core_coord};

                auto [upstream_mesh_id, upstream_chip_id] = get_sender_receiver_chip_fabric_encoding(
                    control_plane,
                    sender_fabric_node_id,
                    mesh_device->get_fabric_node_id(recv_core.device_coord),
                    fabric_config,
                    SocketEndpoint::RECEIVER);

                uint32_t idx = core_to_core_id.at(recv_core.core_coord);
                auto& md = config_data[idx];
                md.bytes_sent = 0;
                md.bytes_acked = 0;
                md.read_ptr = local_descriptor.data_buffer_address;
                md.fifo_addr = local_descriptor.data_buffer_address;
                md.fifo_total_size = config.socket_mem_config.fifo_size;
                md.is_h2d = 0;
                md.d2d.upstream_mesh_id = *upstream_mesh_id;
                md.d2d.upstream_chip_id = upstream_chip_id;
                md.d2d.upstream_noc_y = sender_virtual_core.y;
                md.d2d.upstream_noc_x = sender_virtual_core.x;
                md.d2d.upstream_bytes_acked_addr = peer_config_buf_addr + sender_size.md_size_bytes +
                                                   sender_size.ack_size_bytes * receiver_ids_per_sender.at(connection);
            }
            distributed::WriteShard(mesh_device->mesh_command_queue(0), config_buffer, config_data, device_coord, true);
        }
    }
}

DeviceAddr get_receiver_data_buffer_address(const MeshSocket& receiver_socket) {
    const auto& config = receiver_socket.get_config();
    const auto& data_buffer = *receiver_socket.get_data_buffer();
    if (!config.socket_mem_config.per_core_allocation) {
        return data_buffer.address();
    }
    TT_FATAL(
        !config.socket_connection_config.empty(),
        "Per-core socket has no connections; cannot resolve receiver data buffer address.");
    const auto& receiver_core = config.socket_connection_config.front().receiver_core;
    return experimental::per_core_allocation::get_per_core_address(
        data_buffer, receiver_core.device_coord, receiver_core.core_coord);
}

SocketPeerDescriptor generate_local_endpoint_descriptor(
    const MeshSocket& socket_endpoint, std::optional<DistributedContextId> context_id) {
    const auto& config = socket_endpoint.get_config();
    bool is_sender = socket_endpoint.get_socket_endpoint_type() == SocketEndpoint::SENDER;

    auto my_mesh_id = is_sender ? config.sender_mesh_id.value() : config.receiver_mesh_id.value();
    auto peer_mesh_id = is_sender ? config.receiver_mesh_id.value() : config.sender_mesh_id.value();
    bool same_mesh = (my_mesh_id == peer_mesh_id);
    bool use_rank_scoped_exchange = socket_endpoint.is_rank_scoped_socket() || same_mesh;
    Tag tag = use_rank_scoped_exchange
                  ? generate_rank_scoped_exchange_tag(config.sender_rank, config.receiver_rank, context_id)
                  : generate_descriptor_exchange_tag(peer_mesh_id, context_id);

    // Resolve THIS endpoint's chip per connection from our own device handle -- the only frame that
    // is always right, since a submesh shared by several ranks does not start at the endpoint rank's
    // host slice. The peer consumes these rather than deriving the chip from the coord itself.
    std::vector<uint32_t> local_chip_ids;
    if (auto* device = socket_endpoint.get_config_buffer()->device()) {
        local_chip_ids.reserve(config.socket_connection_config.size());
        for (const auto& connection : config.socket_connection_config) {
            const auto& core = is_sender ? connection.sender_core : connection.receiver_core;
            local_chip_ids.push_back(device->get_fabric_node_id(core.device_coord).chip_id);
        }
    }

    SocketPeerDescriptor local_endpoint_desc = {
        .config = config,
        .config_buffer_address = socket_endpoint.get_config_buffer_address(),
        .data_buffer_address = is_sender ? 0 : get_receiver_data_buffer_address(socket_endpoint),
        .exchange_tag = tag,
        .local_chip_ids = std::move(local_chip_ids)};
    return local_endpoint_desc;
}

void validate_subordinate_descriptors(
    const SocketPeerDescriptor& desc,
    std::vector<uint8_t>& serialized_local_desc,
    const tt_metal::distributed::multihost::Rank& controller_rank,
    const std::vector<tt_metal::distributed::multihost::Rank>& ranks,
    const std::shared_ptr<const multihost::DistributedContext>& context) {
    // Send size of serialized descriptor first, so that the peer knows the amount of data to expect
    int local_descriptor_size_bytes = serialized_local_desc.size();
    SocketPeerDescriptor subordinate_desc = {};
    for (const auto& rank : ranks) {
        if (rank == controller_rank) {
            continue;
        }
        if (context->rank() == controller_rank) {
            int expected_subordinate_descriptor_size_bytes = 0;
            context->recv(
                ttsl::Span<std::byte>(
                    reinterpret_cast<std::byte*>(&expected_subordinate_descriptor_size_bytes),
                    sizeof(expected_subordinate_descriptor_size_bytes)),
                rank,
                desc.exchange_tag);
            auto subordinate_descriptor_size_bytes = context->snoop_incoming_msg_size(Rank{rank}, desc.exchange_tag);
            TT_FATAL(
                subordinate_descriptor_size_bytes == expected_subordinate_descriptor_size_bytes,
                "Expected {} bytes in the subordinate descriptor, but got {} bytes during multi-host handshake.",
                expected_subordinate_descriptor_size_bytes,
                subordinate_descriptor_size_bytes);
            std::vector<uint8_t> serialized_subordinate_desc(subordinate_descriptor_size_bytes);
            context->recv(
                ttsl::as_writable_bytes(
                    ttsl::Span<uint8_t>(serialized_subordinate_desc.data(), serialized_subordinate_desc.size())),
                Rank{rank},
                desc.exchange_tag);
            subordinate_desc = deserialize_from_bytes(serialized_subordinate_desc);
            validate_remote_desc(desc, subordinate_desc, true);
        } else {
            context->send(
                ttsl::Span<std::byte>(
                    reinterpret_cast<std::byte*>(&local_descriptor_size_bytes), sizeof(local_descriptor_size_bytes)),
                controller_rank,
                desc.exchange_tag);
            context->send(
                ttsl::as_writable_bytes(
                    ttsl::Span<uint8_t>(serialized_local_desc.data(), serialized_local_desc.size())),
                controller_rank,
                desc.exchange_tag);
        }
    }
}

void forward_descriptor_to_peer(
    const SocketPeerDescriptor& desc,
    SocketEndpoint socket_endpoint_type,
    const std::shared_ptr<const multihost::DistributedContext>& context,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table,
    const tt_fabric::ControlPlane& control_plane) {
    const auto& config = desc.config;
    bool is_sender = socket_endpoint_type == SocketEndpoint::SENDER;
    auto my_mesh_id = is_sender ? config.sender_mesh_id.value() : config.receiver_mesh_id.value();
    auto peer_mesh_id = is_sender ? config.receiver_mesh_id.value() : config.sender_mesh_id.value();

    std::vector<tt_metal::distributed::multihost::Rank> my_mesh_id_ranks =
        get_ranks_for_mesh_id(control_plane, my_mesh_id, rank_translation_table);
    std::vector<tt_metal::distributed::multihost::Rank> peer_mesh_id_ranks =
        get_ranks_for_mesh_id(control_plane, peer_mesh_id, rank_translation_table);
    tt_metal::distributed::multihost::Rank controller_rank =
        *std::min_element(my_mesh_id_ranks.begin(), my_mesh_id_ranks.end());

    // Forward descriptor to controller host. This host is on the same mesh with the lowest host rank.
    std::vector<uint8_t> serialized_local_desc = serialize_to_bytes(desc);
    execute_with_timeout([&]() {
        validate_subordinate_descriptors(desc, serialized_local_desc, controller_rank, my_mesh_id_ranks, context);
    });
    int local_descriptor_size_bytes = serialized_local_desc.size();
    // Once all descriptors are validated, forward the socket descriptor from the controller to all peers.
    if (context->rank() == controller_rank) {
        for (const auto& peer_rank : peer_mesh_id_ranks) {
            execute_with_timeout([&]() {
                context->send(
                    ttsl::Span<std::byte>(
                        reinterpret_cast<std::byte*>(&local_descriptor_size_bytes),
                        sizeof(local_descriptor_size_bytes)),
                    Rank{peer_rank},
                    desc.exchange_tag  // Forward this descriptor over the specified tag
                );
            });
            // Send the serialized descriptor
            execute_with_timeout([&]() {
                context->send(
                    ttsl::as_writable_bytes(
                        ttsl::Span<uint8_t>(serialized_local_desc.data(), serialized_local_desc.size())),
                    Rank{peer_rank},
                    desc.exchange_tag  // Forward this descriptor over the specified tag
                );
            });
        }
    }
}

SocketPeerDescriptor receive_and_verify_descriptor_from_peer(
    const SocketPeerDescriptor& desc,
    SocketEndpoint socket_endpoint_type,
    const std::shared_ptr<const multihost::DistributedContext>& context,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table,
    const tt_fabric::ControlPlane& control_plane) {
    const auto& config = desc.config;
    bool is_sender = socket_endpoint_type == SocketEndpoint::SENDER;
    auto peer_mesh_id = is_sender ? config.receiver_mesh_id.value() : config.sender_mesh_id.value();
    auto peer_ranks = get_ranks_for_mesh_id(control_plane, peer_mesh_id, rank_translation_table);
    tt_metal::distributed::multihost::Rank peer_controller_rank =
        *std::min_element(peer_ranks.begin(), peer_ranks.end());

    // Query the size of the serialized descriptor first (this is the only element in the header)
    std::size_t msg_header_size = 0;
    execute_with_timeout(
        [&]() { msg_header_size = context->snoop_incoming_msg_size(Rank{peer_controller_rank}, desc.exchange_tag); });
    TT_FATAL(
        msg_header_size == sizeof(int),
        "Expected {} bytes in the header for socket descriptor, but got {} bytes during multi-host handshake.",
        sizeof(int),
        msg_header_size);

    int expected_descriptor_size_bytes = 0;
    execute_with_timeout([&]() {
        context->recv(
            ttsl::Span<std::byte>(
                reinterpret_cast<std::byte*>(&expected_descriptor_size_bytes), sizeof(expected_descriptor_size_bytes)),
            Rank{peer_controller_rank},
            desc.exchange_tag  // Read the descriptor over the specified tag
        );
    });
    // Validate that the size in the header matches the descriptor message size
    auto descriptor_size_bytes = context->snoop_incoming_msg_size(Rank{peer_controller_rank}, desc.exchange_tag);
    TT_FATAL(
        descriptor_size_bytes == expected_descriptor_size_bytes,
        "Expected {} bytes in the socket descriptor, but got {} bytes during multi-host handshake.",
        expected_descriptor_size_bytes,
        descriptor_size_bytes);

    // Allocate a buffer to receive the serialized descriptor
    std::vector<uint8_t> serialized_remote_desc(descriptor_size_bytes);
    // Receive the serialized descriptor
    execute_with_timeout([&]() {
        context->recv(
            ttsl::as_writable_bytes(ttsl::Span<uint8_t>(serialized_remote_desc.data(), serialized_remote_desc.size())),
            Rank{peer_controller_rank},
            desc.exchange_tag  // Read the descriptor over the specified tag
        );
    });
    // Deserialize the received descriptor
    auto remote_desc = deserialize_from_bytes(serialized_remote_desc);
    validate_remote_desc(desc, remote_desc, false);
    return remote_desc;
}

void forward_descriptor_to_peer(
    const SocketPeerDescriptor& desc,
    multihost::Rank peer_rank,
    const std::shared_ptr<const multihost::DistributedContext>& context) {
    auto serialized = serialize_to_bytes(desc);
    int size = static_cast<int>(serialized.size());
    execute_with_timeout([&]() {
        context->send(
            ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(&size), sizeof(size)), peer_rank, desc.exchange_tag);
    });
    execute_with_timeout([&]() {
        context->send(
            ttsl::as_writable_bytes(ttsl::Span<uint8_t>(serialized.data(), serialized.size())),
            peer_rank,
            desc.exchange_tag);
    });
}

SocketPeerDescriptor receive_and_verify_descriptor_from_peer(
    const SocketPeerDescriptor& desc,
    multihost::Rank peer_rank,
    const std::shared_ptr<const multihost::DistributedContext>& context) {
    int remote_size = 0;
    execute_with_timeout([&]() {
        context->recv(
            ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(&remote_size), sizeof(remote_size)),
            peer_rank,
            desc.exchange_tag);
    });
    std::vector<uint8_t> serialized_remote(remote_size);
    execute_with_timeout([&]() {
        context->recv(
            ttsl::as_writable_bytes(ttsl::Span<uint8_t>(serialized_remote.data(), serialized_remote.size())),
            peer_rank,
            desc.exchange_tag);
    });
    return deserialize_from_bytes(serialized_remote);
}

std::array<std::unordered_map<MeshCoordinate, tt::tt_fabric::FabricNodeId>, 2> generate_fabric_node_id_map(
    const SocketConfig& config,
    const tt_fabric::ControlPlane& control_plane,
    const std::shared_ptr<MeshDevice>& sender_device,
    const std::shared_ptr<MeshDevice>& receiver_device,
    const std::vector<uint32_t>& peer_sender_chip_ids,
    const std::vector<uint32_t>& peer_receiver_chip_ids) {
    std::array<std::unordered_map<MeshCoordinate, tt::tt_fabric::FabricNodeId>, 2> fabric_node_id_map;
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& global_bindings = control_plane.get_global_logical_bindings();

    auto resolve_fabric_node_id = [&](const MeshCoordinate& device_coord,
                                      tt_fabric::MeshId mesh_id,
                                      const std::shared_ptr<MeshDevice>& device,
                                      multihost::Rank rank,
                                      const std::vector<uint32_t>& peer_chip_ids,
                                      uint32_t connection_idx) -> tt_fabric::FabricNodeId {
        if (device) {
            return device->get_fabric_node_id(device_coord);
        }
        // No local device handle. Prefer the chip the peer resolved from ITS own device handle and
        // sent in the descriptor: it is authoritative, and unlike the derivation below it holds when
        // the peer's submesh is shared by several ranks.
        if (connection_idx < peer_chip_ids.size()) {
            return tt_fabric::FabricNodeId(mesh_id, peer_chip_ids[connection_idx]);
        }
        // Fallback (peer sent no chip ids): resolve the submesh-local coord to its global chip via
        // the owning rank's host binding (host_rank). Without it, coordinate_to_chip assumes
        // host-rank 0 and the kernel's fabric routes point at the wrong chip. NOTE: this assumes the
        // submesh starts at that rank's host slice, so it lands on the wrong chip for a submesh
        // spanning several ranks -- which is exactly what the descriptor's chip ids avoid.
        auto it = global_bindings.find(rank);
        std::optional<tt_fabric::MeshHostRankId> host_rank;
        if (it != global_bindings.end()) {
            host_rank = std::get<1>(it->second);
        }
        return tt_fabric::FabricNodeId(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, device_coord, host_rank));
    };

    for (uint32_t i = 0; i < config.socket_connection_config.size(); ++i) {
        const auto& connection = config.socket_connection_config[i];
        TT_FATAL(config.sender_mesh_id.has_value(), "Sender mesh id is not set.");
        TT_FATAL(config.receiver_mesh_id.has_value(), "Receiver mesh id is not set.");
        fabric_node_id_map[static_cast<std::underlying_type_t<SocketEndpoint>>(SocketEndpoint::SENDER)].emplace(
            connection.sender_core.device_coord,
            resolve_fabric_node_id(
                connection.sender_core.device_coord,
                config.sender_mesh_id.value(),
                sender_device,
                config.sender_rank,
                peer_sender_chip_ids,
                i));
        fabric_node_id_map[static_cast<std::underlying_type_t<SocketEndpoint>>(SocketEndpoint::RECEIVER)].emplace(
            connection.receiver_core.device_coord,
            resolve_fabric_node_id(
                connection.receiver_core.device_coord,
                config.receiver_mesh_id.value(),
                receiver_device,
                config.receiver_rank,
                peer_receiver_chip_ids,
                i));
    }
    return fabric_node_id_map;
}

std::vector<multihost::Rank> get_ranks_for_mesh_id(
    const tt_fabric::ControlPlane& control_plane,
    tt_fabric::MeshId mesh_id,
    const std::unordered_map<multihost::Rank, multihost::Rank>& rank_translation_table) {
    const auto& global_logical_bindings = control_plane.get_global_logical_bindings();
    std::vector<multihost::Rank> ranks;
    ranks.reserve(global_logical_bindings.size());

    for (const auto& [rank, mesh_id_and_host_rank] : global_logical_bindings) {
        if (std::get<0>(mesh_id_and_host_rank) == mesh_id && rank_translation_table.contains(rank)) {
            ranks.push_back(rank_translation_table.at(rank));
        }
    }

    return ranks;
}

}  // namespace tt::tt_metal::distributed
