// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <string_view>
#include <tt_stl/reflection.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include "tt_metal/distributed/mesh_socket_utils.hpp"
#include "impl/buffers/idle_eth_l1_arena.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/debug/inspector/inspector.hpp"
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/topology_mapper.hpp"

using namespace tt::tt_metal::distributed::multihost;

namespace tt::tt_metal::distributed {

namespace {

bool socket_uses_rank_scoped_semantics(const SocketConfig& config) {
    // Public SocketConfig construction is currently split into two modes:
    // 1. Explicit sender/receiver ranks, where endpoint device coordinates are
    //    expressed in canonical logical mesh coordinates and the handshake is
    //    scoped to the owning rank pair.
    // 2. Explicit sender/receiver mesh IDs, where handshakes remain mesh-scoped.
    return !config.sender_mesh_id.has_value();
}

void barrier_across_send_recv_ranks(
    const std::vector<Rank>& sender_ranks,
    const std::vector<Rank>& recv_ranks,
    const std::shared_ptr<multihost::DistributedContext>& distributed_context) {
    std::vector<int> ranks;
    ranks.reserve(sender_ranks.size() + recv_ranks.size());
    for (const auto& sender_rank : sender_ranks) {
        ranks.push_back(*sender_rank);
    }
    for (const auto& recv_rank : recv_ranks) {
        ranks.push_back(*recv_rank);
    }
    auto sub_context = distributed_context->create_sub_context(ranks);
    sub_context->barrier();
}

[[maybe_unused]] void validate_device_ownership(
    multihost::Rank global_sender_rank,
    multihost::Rank global_receiver_rank,
    const SocketConfig& config,
    const tt_fabric::ControlPlane& control_plane) {
    const auto& global_distributed_context = DistributedContext::get_current_world();
    const auto& topology_mapper = control_plane.get_topology_mapper();
    const auto& global_logical_bindings = control_plane.get_global_logical_bindings();

    bool is_sender = global_distributed_context->rank() == global_sender_rank;
    bool is_receiver = global_distributed_context->rank() == global_receiver_rank;

    if (!is_sender && !is_receiver) {
        return;
    }

    TT_FATAL(
        global_logical_bindings.contains(global_sender_rank) && global_logical_bindings.contains(global_receiver_rank),
        "Invalid socket sender rank {} or receiver rank {} specified.",
        *global_sender_rank,
        *global_receiver_rank);

    const auto expected_sender_host_rank = std::get<1>(global_logical_bindings.at(global_sender_rank));
    const auto expected_receiver_host_rank = std::get<1>(global_logical_bindings.at(global_receiver_rank));

    for (const auto& connection : config.socket_connection_config) {
        if (is_sender) {
            auto actual_sender_host_rank = topology_mapper.get_host_rank_for_coord(
                config.sender_mesh_id.value(), connection.sender_core.device_coord);
            TT_FATAL(
                actual_sender_host_rank.has_value(),
                "Sender core coordinate {} does not map to any host rank on mesh id {}",
                connection.sender_core.device_coord,
                *config.sender_mesh_id);
            TT_FATAL(
                actual_sender_host_rank.value() == expected_sender_host_rank,
                "Sender core coordinate {} is owned by mesh host rank {}, expected {} for rank {} on mesh id {}",
                connection.sender_core.device_coord,
                *actual_sender_host_rank,
                *expected_sender_host_rank,
                *global_sender_rank,
                *config.sender_mesh_id);
        }
        if (is_receiver) {
            auto actual_receiver_host_rank = topology_mapper.get_host_rank_for_coord(
                config.receiver_mesh_id.value(), connection.receiver_core.device_coord);
            TT_FATAL(
                actual_receiver_host_rank.has_value(),
                "Receiver core coordinate {} does not map to any host rank on mesh id {}",
                connection.receiver_core.device_coord,
                *config.receiver_mesh_id);
            TT_FATAL(
                actual_receiver_host_rank.value() == expected_receiver_host_rank,
                "Receiver core coordinate {} is owned by mesh host rank {}, expected {} for rank {} on mesh id {}",
                connection.receiver_core.device_coord,
                *actual_receiver_host_rank,
                *expected_receiver_host_rank,
                *global_receiver_rank,
                *config.receiver_mesh_id);
        }
    }
}

}  // namespace

void MeshSocket::process_host_ranks(const tt_fabric::ControlPlane& control_plane) {
    multihost::Rank sender_rank = config_.sender_rank;
    multihost::Rank receiver_rank = config_.receiver_rank;
    if (config_.distributed_context) {
        std::array<int, 2> socket_ranks = {*sender_rank, *receiver_rank};
        std::array<int, 2> translated_socket_ranks = {-1, -1};
        config_.distributed_context->translate_ranks_to_other_ctx(
            socket_ranks, DistributedContext::get_current_world(), translated_socket_ranks);
        sender_rank = Rank{translated_socket_ranks[0]};
        receiver_rank = Rank{translated_socket_ranks[1]};
        rank_translation_table_[sender_rank] = config_.sender_rank;
        rank_translation_table_[receiver_rank] = config_.receiver_rank;

    } else {
        rank_translation_table_[config_.sender_rank] = config_.sender_rank;
        rank_translation_table_[config_.receiver_rank] = config_.receiver_rank;
    }
    const auto& global_logical_bindings = control_plane.get_global_logical_bindings();
    TT_FATAL(
        global_logical_bindings.contains(sender_rank) && global_logical_bindings.contains(receiver_rank),
        "Invalid socket sender rank {} or receiver rank {} specified.",
        *sender_rank,
        *receiver_rank);

    config_.sender_mesh_id = std::get<0>(global_logical_bindings.at(sender_rank));
    config_.receiver_mesh_id = std::get<0>(global_logical_bindings.at(receiver_rank));
    // Skip coordinate validation for rank-addressed sockets (this path): the socket cores are
    // expressed in submesh-local space, which doesn't match the parent-mesh coord range that
    // validate_device_ownership / get_coord_range expect. This holds for cross-mesh rank-
    // addressed sockets too — they use the same submesh-local cores. Role correctness is
    // enforced by the rank-based check in the constructor.
}

void MeshSocket::process_mesh_ids(const tt_fabric::ControlPlane& control_plane) {
    const auto& global_logical_bindings = control_plane.get_global_logical_bindings();

    for (const auto& [rank, mesh_id_and_host_rank] : global_logical_bindings) {
        if (std::get<0>(mesh_id_and_host_rank) == config_.sender_mesh_id.value() ||
            std::get<0>(mesh_id_and_host_rank) == config_.receiver_mesh_id.value()) {
            if (config_.distributed_context) {
                std::array<int, 1> socket_ranks = {*rank};
                std::array<int, 1> translated_socket_ranks = {-1};
                DistributedContext::get_current_world()->translate_ranks_to_other_ctx(
                    socket_ranks, config_.distributed_context, translated_socket_ranks);
                // Only add to translation table if the global rank is part of the subcontext
                // i.e. the translated rank is valid (positive and less than the size of the subcontext)
                if (translated_socket_ranks[0] >= 0 &&
                    translated_socket_ranks[0] < *config_.distributed_context->size()) {
                    rank_translation_table_[rank] = Rank{translated_socket_ranks[0]};
                }
            } else {
                rank_translation_table_[rank] = rank;
            }
        }
    }
}

SocketConfig MeshSocket::populate_mesh_ids(
    const std::shared_ptr<MeshDevice>& sender,
    const std::shared_ptr<MeshDevice>& receiver,
    const SocketConfig& base_config) {
    auto config = base_config;
    std::optional<tt_fabric::MeshId> sender_mesh_id = std::nullopt;
    std::optional<tt_fabric::MeshId> receiver_mesh_id = std::nullopt;
    for (const auto& conn : config.socket_connection_config) {
        auto sender_coord = conn.sender_core.device_coord;
        auto receiver_coord = conn.receiver_core.device_coord;

        if (!sender_mesh_id.has_value()) {
            sender_mesh_id = sender->get_fabric_node_id(sender_coord).mesh_id;
        } else {
            TT_FATAL(
                sender_mesh_id.value() == sender->get_fabric_node_id(sender_coord).mesh_id,
                "Expected Mesh IDs for all Sender devices to be identical.");
        }
        if (!receiver_mesh_id.has_value()) {
            receiver_mesh_id = receiver->get_fabric_node_id(receiver_coord).mesh_id;
        } else {
            TT_FATAL(
                receiver_mesh_id.value() == receiver->get_fabric_node_id(receiver_coord).mesh_id,
                "Expected Mesh IDs for all Receiver devices to be identical.");
        }
    }

    config.sender_mesh_id = sender_mesh_id;
    config.receiver_mesh_id = receiver_mesh_id;

    return config;
}

MeshSocket::MeshSocket(const std::shared_ptr<MeshDevice>& device, const SocketConfig& config) :
    mesh_device_(device), config_(config) {
    auto context = config_.distributed_context ? config_.distributed_context : DistributedContext::get_current_world();
    const auto& control_plane = device->impl().metal_env().get_control_plane();

    TT_FATAL(!config_.socket_connection_config.empty(), "Socket connection config cannot be empty.");
    TT_FATAL(
        config_.sender_mesh_id.has_value() == config_.receiver_mesh_id.has_value(),
        "SocketConfig must specify both sender and receiver mesh IDs or neither.");
    rank_scoped_socket_ = socket_uses_rank_scoped_semantics(config_);

    if (config_.sender_mesh_id.has_value()) {
        TT_FATAL(
            config.receiver_mesh_id.has_value(), "Expected receiver mesh id to be set when sender mesh id is set.");
        this->process_mesh_ids(control_plane);
    } else {
        this->process_host_ranks(control_plane);
    }
    TT_FATAL(
        config_.sender_mesh_id.has_value() && config_.receiver_mesh_id.has_value(),
        "Unable to determine mesh ids for socket.");
    auto local_mesh_binding = control_plane.get_local_mesh_id_bindings();
    TT_FATAL(local_mesh_binding.size() == 1, "Local mesh binding must be exactly one.");

    bool same_mesh = config_.sender_mesh_id.value() == config_.receiver_mesh_id.value();
    bool is_sender;

    if (rank_scoped_socket_ || same_mesh) {
        auto current_rank = *context->rank();
        auto sender_rank_val = *config_.sender_rank;
        auto receiver_rank_val = *config_.receiver_rank;
        if (current_rank != sender_rank_val && current_rank != receiver_rank_val) {
            log_warning(
                LogMetal,
                "Creating a null rank-scoped socket on rank {} (sender={}, receiver={}).",
                current_rank,
                sender_rank_val,
                receiver_rank_val);
            return;
        }
        is_sender = (current_rank == sender_rank_val);
    } else {
        if (!(local_mesh_binding[0] == config_.sender_mesh_id.value() ||
              local_mesh_binding[0] == config_.receiver_mesh_id.value())) {
            log_warning(
                LogMetal,
                "Creating a null socket on Mesh ID {} with sender Mesh ID {} and receiver Mesh ID {}.",
                *local_mesh_binding[0],
                *config_.sender_mesh_id.value(),
                *config_.receiver_mesh_id.value());
            return;
        }
        is_sender = local_mesh_binding[0] == config_.sender_mesh_id.value();
    }

    // Ranks that are neither endpoint took the early return above and allocate nothing, including
    // ranks co-owning this submesh. That is only safe when every socket buffer is per-core and so
    // stays on the endpoint cores: a lockstep buffer is replicated across the submesh and would
    // occupy L1 on co-owners that never reserved it, whose next allocation lands on top. Reject
    // it before allocating rather than corrupting a peer's L1.
    //
    // create_socket_pair and mesh-scoped sockets are built by every co-owner, so lockstep buffers
    // remain correct there and are not checked.
    // TT_METAL_SOCKET_COOWNERS_MIRROR=1: every rank co-owning the mesh builds a matching socket of the same shape in
    // the same order (a [RING,RING] seam stage's two hosts each build one row-block D2D receiver and sender over their
    // own rows), so lockstep socket buffers land at the same address on every co-owner and nothing is left
    // unreserved; the caller vouches for that, and the per-core requirement below does not apply.
    const bool coowners_mirror = device->impl().metal_env().get_rtoptions().get_socket_coowners_mirror();
    if ((rank_scoped_socket_ || same_mesh) && mesh_is_coowned(*device) && !coowners_mirror) {
        const auto sender_cores = socket_endpoint_cores(config_, SocketEndpoint::SENDER).size();
        const auto receiver_cores = socket_endpoint_cores(config_, SocketEndpoint::RECEIVER).size();
        TT_FATAL(
            socket_is_fully_per_core(config_),
            "A rank-scoped socket on a submesh co-owned by several ranks requires every socket buffer to be "
            "per-core, so that it occupies L1 only on its two endpoint cores and the co-owners -- which build "
            "nothing for this socket -- have nothing to reserve. Got per_core_allocation={} (needs "
            "TT_METAL_ALLOCATOR_MODE_HYBRID=1 before the device is opened), storage={}, {} distinct sender "
            "(device, core) pair(s) and {} receiver (needs exactly 1 each). Fix whichever of those is wrong, "
            "or place the stage on a submesh a single rank drives.",
            config_.socket_mem_config.per_core_allocation,
            config_.socket_mem_config.socket_storage_type,
            sender_cores,
            receiver_cores);
    }

    socket_endpoint_type_ = is_sender ? SocketEndpoint::SENDER : SocketEndpoint::RECEIVER;
    this->allocate_buffers(device);
    this->connect_with_peer(context);
    Inspector::mesh_socket_created(this);
}

MeshSocket::MeshSocket(
    const std::shared_ptr<MeshDevice>& device,
    const SocketConfig& config,
    SocketEndpoint socket_endpoint_type,
    const MeshSocket* fifo_of) :
    mesh_device_(device), config_(config), socket_endpoint_type_(socket_endpoint_type) {
    this->allocate_buffers(device, fifo_of);
}

void MeshSocket::allocate_buffers(const std::shared_ptr<MeshDevice>& device, const MeshSocket* fifo_of) {
    const bool is_receiver = socket_endpoint_type_ == SocketEndpoint::RECEIVER;
    TT_FATAL(is_receiver || fifo_of == nullptr, "Only a receiver socket can reuse another socket's FIFO.");
    if (fifo_of != nullptr) {
        this->share_fifo(*device, *fifo_of);
    }
    if (socket_endpoint_on_idle_eth(config_, socket_endpoint_type_)) {
        const MeshCoreCoord endpoint = *socket_endpoint_cores(config_, socket_endpoint_type_).begin();
        idle_eth_config_ = allocate_idle_eth_socket_l1(
            *device, endpoint, socket_config_buffer_size(*device, config_, socket_endpoint_type_));
        if (is_receiver && fifo_of == nullptr) {
            idle_eth_data_ = allocate_idle_eth_socket_l1(*device, endpoint, config_.socket_mem_config.fifo_size);
        }
        return;
    }
    config_buffer_ = create_socket_config_buffer(device, config_, socket_endpoint_type_);
    if (is_receiver && fifo_of == nullptr) {
        data_buffer_ = create_socket_data_buffer(device, config_);
    }
}

void MeshSocket::share_fifo(const MeshDevice& device, const MeshSocket& fifo_of) {
    const auto& owner_mem_config = fifo_of.config_.socket_mem_config;
    const auto& mem_config = config_.socket_mem_config;
    TT_FATAL(
        fifo_of.socket_endpoint_type_ == SocketEndpoint::RECEIVER && (fifo_of.data_buffer_ || fifo_of.idle_eth_data_),
        "fifo_of must be a receiver socket that holds a FIFO.");
    TT_FATAL(fifo_of.mesh_device_.lock().get() == &device, "fifo_of must be on the receiver's mesh device.");
    TT_FATAL(
        socket_endpoint_cores(fifo_of.config_, SocketEndpoint::RECEIVER) ==
            socket_endpoint_cores(config_, SocketEndpoint::RECEIVER),
        "fifo_of must have the same receiver cores.");
    TT_FATAL(
        owner_mem_config.socket_storage_type == mem_config.socket_storage_type &&
            owner_mem_config.per_core_allocation == mem_config.per_core_allocation,
        "fifo_of must use the same socket storage and per-core allocation.");
    TT_FATAL(
        mem_config.fifo_size <= owner_mem_config.fifo_size,
        "A {} B FIFO does not fit in fifo_of's {} B FIFO.",
        mem_config.fifo_size,
        owner_mem_config.fifo_size);
    data_buffer_ = fifo_of.data_buffer_;
    idle_eth_data_ = fifo_of.idle_eth_data_;
}

void MeshSocket::connect_with_peer(const std::shared_ptr<multihost::DistributedContext>& context) {
    const auto& control_plane = get_mesh_device()->impl().metal_env().get_control_plane();
    bool same_mesh = config_.sender_mesh_id.value() == config_.receiver_mesh_id.value();
    auto local_endpoint_desc = generate_local_endpoint_descriptor(*this, context->id());
    SocketPeerDescriptor remote_endpoint_desc;

    // Explicit sender/receiver ranks define a point-to-point socket between the
    // owning ranks, even when the owners sit on different meshes.
    if (rank_scoped_socket_ || same_mesh) {
        Rank peer_rank =
            (socket_endpoint_type_ == SocketEndpoint::SENDER) ? config_.receiver_rank : config_.sender_rank;

        if (socket_endpoint_type_ == SocketEndpoint::SENDER) {
            forward_descriptor_to_peer(local_endpoint_desc, peer_rank, context);
            remote_endpoint_desc = receive_and_verify_descriptor_from_peer(local_endpoint_desc, peer_rank, context);
            fabric_node_id_map_ = generate_fabric_node_id_map(
                config_,
                control_plane,
                /*sender_device=*/nullptr,
                /*receiver_device=*/nullptr,
                /*peer_sender_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::RECEIVER ? remote_endpoint_desc.local_chip_ids
                                                                  : std::vector<uint32_t>{},
                /*peer_receiver_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::SENDER ? remote_endpoint_desc.local_chip_ids
                                                                : std::vector<uint32_t>{});
        } else {
            remote_endpoint_desc = receive_and_verify_descriptor_from_peer(local_endpoint_desc, peer_rank, context);
            forward_descriptor_to_peer(local_endpoint_desc, peer_rank, context);
            fabric_node_id_map_ = generate_fabric_node_id_map(
                config_,
                control_plane,
                /*sender_device=*/nullptr,
                /*receiver_device=*/nullptr,
                /*peer_sender_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::RECEIVER ? remote_endpoint_desc.local_chip_ids
                                                                  : std::vector<uint32_t>{},
                /*peer_receiver_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::SENDER ? remote_endpoint_desc.local_chip_ids
                                                                : std::vector<uint32_t>{});
        }
        write_socket_configs(*this, local_endpoint_desc, remote_endpoint_desc);
        execute_with_timeout(
            [&]() { barrier_across_send_recv_ranks({config_.sender_rank}, {config_.receiver_rank}, context); });
    } else {
        // Cross-mesh socket: use the existing multi-rank handshake protocol
        if (socket_endpoint_type_ == SocketEndpoint::SENDER) {
            forward_descriptor_to_peer(
                local_endpoint_desc, socket_endpoint_type_, context, rank_translation_table_, control_plane);
            remote_endpoint_desc = receive_and_verify_descriptor_from_peer(
                local_endpoint_desc, socket_endpoint_type_, context, rank_translation_table_, control_plane);
            fabric_node_id_map_ = generate_fabric_node_id_map(
                config_,
                control_plane,
                /*sender_device=*/nullptr,
                /*receiver_device=*/nullptr,
                /*peer_sender_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::RECEIVER ? remote_endpoint_desc.local_chip_ids
                                                                  : std::vector<uint32_t>{},
                /*peer_receiver_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::SENDER ? remote_endpoint_desc.local_chip_ids
                                                                : std::vector<uint32_t>{});
        } else {
            remote_endpoint_desc = receive_and_verify_descriptor_from_peer(
                local_endpoint_desc, socket_endpoint_type_, context, rank_translation_table_, control_plane);
            forward_descriptor_to_peer(
                local_endpoint_desc, socket_endpoint_type_, context, rank_translation_table_, control_plane);
            fabric_node_id_map_ = generate_fabric_node_id_map(
                config_,
                control_plane,
                /*sender_device=*/nullptr,
                /*receiver_device=*/nullptr,
                /*peer_sender_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::RECEIVER ? remote_endpoint_desc.local_chip_ids
                                                                  : std::vector<uint32_t>{},
                /*peer_receiver_chip_ids=*/
                socket_endpoint_type_ == SocketEndpoint::SENDER ? remote_endpoint_desc.local_chip_ids
                                                                : std::vector<uint32_t>{});
        }
        write_socket_configs(*this, local_endpoint_desc, remote_endpoint_desc);

        std::vector<Rank> sender_ranks =
            get_ranks_for_mesh_id(control_plane, config_.sender_mesh_id.value(), rank_translation_table_);
        std::vector<Rank> recv_ranks =
            get_ranks_for_mesh_id(control_plane, config_.receiver_mesh_id.value(), rank_translation_table_);
        execute_with_timeout([&]() { barrier_across_send_recv_ranks(sender_ranks, recv_ranks, context); });
    }
}

std::pair<MeshSocket, MeshSocket> MeshSocket::create_socket_pair(
    const std::shared_ptr<MeshDevice>& sender,
    const std::shared_ptr<MeshDevice>& receiver,
    const SocketConfig& base_config,
    const MeshSocket* fifo_of) {
    TT_FATAL(!base_config.socket_connection_config.empty(), "Socket connection config cannot be empty.");
    TT_FATAL(
        &sender->impl().metal_env() == &receiver->impl().metal_env(),
        "create_socket_pair requires sender and receiver to share a MetalEnv; the pair is in-process and both "
        "meshes must see the same control plane.");

    auto config = populate_mesh_ids(sender, receiver, base_config);
    auto sender_socket = MeshSocket(sender, config, SocketEndpoint::SENDER);
    auto receiver_socket = MeshSocket(receiver, config, SocketEndpoint::RECEIVER, fifo_of);

    auto send_peer_descriptor = generate_local_endpoint_descriptor(sender_socket);
    auto recv_peer_descriptor = generate_local_endpoint_descriptor(receiver_socket);

    write_socket_configs(sender_socket, send_peer_descriptor, recv_peer_descriptor, receiver);
    write_socket_configs(receiver_socket, recv_peer_descriptor, send_peer_descriptor, sender);

    auto fabric_node_id_map =
        generate_fabric_node_id_map(config, sender->impl().metal_env().get_control_plane(), sender, receiver);

    sender_socket.fabric_node_id_map_ = fabric_node_id_map;
    receiver_socket.fabric_node_id_map_ = fabric_node_id_map;

    Inspector::mesh_socket_created(&sender_socket);
    Inspector::mesh_socket_created(&receiver_socket);

    return {sender_socket, receiver_socket};
}

std::shared_ptr<MeshBuffer> MeshSocket::get_data_buffer() const {
    TT_FATAL(
        data_buffer_,
        "Socket has no data MeshBuffer: it is a sender, or its receiver is on an idle Ethernet core (use "
        "get_data_buffer_address).");
    return data_buffer_;
};

std::shared_ptr<MeshBuffer> MeshSocket::get_config_buffer() const { return config_buffer_; }

MeshDevice* MeshSocket::get_mesh_device() const {
    auto device = mesh_device_.lock();
    TT_FATAL(device, "Can't get device from mesh socket, its MeshDevice is closed");
    return device.get();
}

DeviceAddr MeshSocket::get_data_buffer_address() const {
    if (idle_eth_data_) {
        return idle_eth_data_->addr();
    }
    const auto& data_buffer = *get_data_buffer();
    if (!config_.socket_mem_config.per_core_allocation) {
        return data_buffer.address();
    }
    TT_FATAL(
        !config_.socket_connection_config.empty(),
        "Per-core socket has no connections; cannot resolve receiver data buffer address.");
    // Per-core: one receiver core holds the FIFO.
    const auto& receiver_core = config_.socket_connection_config.front().receiver_core;
    return experimental::per_core_allocation::get_per_core_address(
        data_buffer, receiver_core.device_coord, receiver_core.core_coord);
}

DeviceAddr MeshSocket::get_config_buffer_address() const {
    if (idle_eth_config_) {
        return idle_eth_config_->addr();
    }
    TT_FATAL(config_buffer_, "Socket has no config buffer; it was never allocated on this rank.");
    if (!socket_endpoint_uses_per_core_allocation(config_, socket_endpoint_type_)) {
        return config_buffer_->address();
    }
    // Per-core requires a single (device, core) for the endpoint, so read the buffer's address there.
    const auto cores = socket_endpoint_cores(config_, socket_endpoint_type_);
    const auto& core = *cores.begin();
    return experimental::per_core_allocation::get_per_core_address(*config_buffer_, core.device_coord, core.core_coord);
}

uint32_t MeshSocket::sender_bytes_acked_offset(uint32_t l1_alignment) {
    return SocketSenderSize(l1_alignment).md_size_bytes;
}

const SocketConfig& MeshSocket::get_config() const { return config_; }

tt::tt_fabric::FabricNodeId MeshSocket::get_fabric_node_id(SocketEndpoint endpoint, const MeshCoordinate& coord) const {
    return fabric_node_id_map_[static_cast<std::underlying_type_t<SocketEndpoint>>(endpoint)].at(coord);
}

std::vector<MeshCoreCoord> MeshSocket::get_active_cores() const {
    std::vector<MeshCoreCoord> active_cores;
    active_cores.reserve(config_.socket_connection_config.size());
    if (socket_endpoint_type_ == SocketEndpoint::SENDER) {
        for (const auto& connection : config_.socket_connection_config) {
            active_cores.push_back(connection.sender_core);
        }
    } else {
        for (const auto& connection : config_.socket_connection_config) {
            active_cores.push_back(connection.receiver_core);
        }
    }
    return active_cores;
}

}  // namespace tt::tt_metal::distributed

namespace std {

std::size_t hash<tt::tt_metal::distributed::SocketConnection>::operator()(
    const tt::tt_metal::distributed::SocketConnection& conn) const noexcept {
    return ttsl::hash::hash_objects_with_default_seed(conn.sender_core, conn.receiver_core);
}

std::size_t hash<tt::tt_metal::distributed::MeshCoreCoord>::operator()(
    const tt::tt_metal::distributed::MeshCoreCoord& coord) const noexcept {
    return ttsl::hash::hash_objects_with_default_seed(coord.device_coord, coord.core_coord, coord.core_type);
}

std::size_t hash<tt::tt_metal::distributed::SocketConfig>::operator()(
    const tt::tt_metal::distributed::SocketConfig& config) const noexcept {
    std::optional<tt::tt_metal::distributed::multihost::Rank> distributed_context_rank = std::nullopt;
    std::optional<tt::tt_metal::distributed::multihost::Size> distributed_context_size = std::nullopt;
    if (config.distributed_context) {
        distributed_context_rank = config.distributed_context->rank();
        distributed_context_size = config.distributed_context->size();
    }
    return ttsl::hash::hash_objects_with_default_seed(
        config.socket_connection_config,
        config.socket_mem_config,
        config.sender_rank,
        config.receiver_rank,
        distributed_context_rank,
        distributed_context_size);
}

std::size_t hash<tt::tt_metal::distributed::MeshSocket>::operator()(
    const tt::tt_metal::distributed::MeshSocket& socket) const noexcept {
    return ttsl::hash::hash_objects_with_default_seed(socket.attribute_values());
}

}  // namespace std
