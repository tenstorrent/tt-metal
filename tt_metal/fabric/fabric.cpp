// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include <cstdint>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "erisc_datamover_builder.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/fabric.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph_descriptor.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include <optional>
#include <vector>

#include "impl/buffers/semaphore.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "distributed/mesh_device_impl.hpp"

#include "fabric_host_utils.hpp"
#include "fabric_context.hpp"
#include "fabric_builder_context.hpp"

namespace tt::tt_metal {
class Program;
}  // namespace tt::tt_metal

namespace {

bool is_neighbor_in_direction(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const tt::tt_fabric::FabricNodeId& dst_fabric_node_id,
    tt::tt_fabric::RoutingDirection direction) {
    const auto neighbors = control_plane.get_intra_chip_neighbors(src_fabric_node_id, direction);
    return std::find(neighbors.begin(), neighbors.end(), dst_fabric_node_id.chip_id) != neighbors.end();
}

}  // namespace

namespace tt::tt_fabric {

size_t get_tt_fabric_channel_buffer_size_bytes(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    return control_plane.get_fabric_context().get_fabric_channel_buffer_size_bytes();
}

size_t get_tt_fabric_packet_header_size_bytes() {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    return control_plane.get_fabric_context().get_fabric_packet_header_size_bytes();
}

size_t get_tt_fabric_max_payload_size_bytes() {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    return control_plane.get_fabric_context().get_fabric_max_payload_size_bytes();
}

std::unordered_map<MeshId, MeshShape> get_physical_mesh_shapes() {
    std::unordered_map<MeshId, MeshShape> mesh_shapes;
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    for (auto mesh_id : control_plane.get_user_physical_mesh_ids()) {
        mesh_shapes[mesh_id] = control_plane.get_physical_mesh_shape(mesh_id);
    }
    return mesh_shapes;
}

std::vector<FabricType> get_all_mgd_fabric_types() {
    const auto& mesh_graph = tt::tt_metal::MetalContext::instance().get_control_plane().get_mesh_graph();
    const auto& mgd = mesh_graph.get_mesh_graph_descriptor();
    std::vector<FabricType> fabric_types;
    for (const auto mesh : mgd.all_meshes()) {
        const auto& instance = mgd.get_instance(mesh);
        const auto* mesh_desc = std::get<const proto::MeshDescriptor*>(instance.desc);
        fabric_types.push_back(MeshGraphDescriptor::infer_fabric_type_from_dim_types(mesh_desc));
    }
    return fabric_types;
}
#if defined(TT_METAL_USE_EMULE)
// emule has no fabric router, so the device-L1 connection table is never populated. Record the
// fwd/bwd-to-neighbor binding host-side for the teleport's 1D dst resolution. Defined in the emule runner.
extern "C" void __emule_fabric_record_conn(uint32_t src, uint32_t wx, uint32_t wy, uint32_t dir, uint32_t neighbor);
extern "C" int __emule_gchip_for_node(uint32_t mesh_id, uint32_t chip_id);
#endif

void record_worker_fabric_connection_for_emule(
    [[maybe_unused]] const FabricNodeId& src_fabric_node_id,
    [[maybe_unused]] const FabricNodeId& dst_fabric_node_id,
    [[maybe_unused]] const tt::tt_metal::CoreCoord& worker_core,
    [[maybe_unused]] RoutingDirection forwarding_direction) {
#if defined(TT_METAL_USE_EMULE)
    // Record (src_chip, worker_core, forwarding_direction, neighbor_chip) for the emule teleport's 1D
    // dst resolution. Called per connection in fwd-then-bwd order (matches the kernel's read order).
    // Resolved through emule's registry, not the control plane: under multi-rank the DESTINATION
    // is routinely a node on a peer rank's mesh, which has no local physical chip id.
    const int emule_src = __emule_gchip_for_node(*src_fabric_node_id.mesh_id, src_fabric_node_id.chip_id);
    const int emule_dst = __emule_gchip_for_node(*dst_fabric_node_id.mesh_id, dst_fabric_node_id.chip_id);
    TT_FATAL(
        emule_src >= 0 && emule_dst >= 0,
        "emule could not name a fabric connection's endpoints globally. Src: {} -> {}, Dst: {} -> {}",
        src_fabric_node_id,
        emule_src,
        dst_fabric_node_id,
        emule_dst);
    __emule_fabric_record_conn(
        static_cast<uint32_t>(emule_src),
        static_cast<uint32_t>(worker_core.x),
        static_cast<uint32_t>(worker_core.y),
        static_cast<uint32_t>(forwarding_direction),
        static_cast<uint32_t>(emule_dst));
#endif
}

chan_id_t get_worker_fabric_router_channel(
    const ControlPlane& control_plane,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    RoutingDirection forwarding_direction,
    uint32_t link_idx) {
    const auto candidate_eth_chans =
        control_plane.get_active_fabric_eth_channels_in_direction(src_fabric_node_id, forwarding_direction);
    TT_FATAL(
        link_idx < candidate_eth_chans.size(),
        "Requested link index {} is out of bounds. {} ethernet channels available to forward b/w src {} and dst {}",
        link_idx,
        candidate_eth_chans.size(),
        src_fabric_node_id,
        dst_fabric_node_id);

    const auto forwarding_links = get_forwarding_link_indices_in_direction(
        control_plane, src_fabric_node_id, dst_fabric_node_id, forwarding_direction);
    TT_FATAL(
        std::find(forwarding_links.begin(), forwarding_links.end(), link_idx) != forwarding_links.end(),
        "Requested link index {} cannot be used for forwarding b/w src {} and dst {}. Valid forwarding links are {}",
        link_idx,
        src_fabric_node_id,
        dst_fabric_node_id,
        forwarding_links);

    return candidate_eth_chans[link_idx];
}

template <typename ProgramOrDescriptor>
void append_fabric_connection_rt_args(
    const FabricContext& fabric_context,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    const uint32_t link_idx,
    ProgramOrDescriptor& worker_program_or_desc,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    CoreType core_type) {
    TT_FATAL(
        src_fabric_node_id != dst_fabric_node_id,
        "Expected different src and dst chip ids but got same, Src: {}, Dst: {}",
        src_fabric_node_id,
        dst_fabric_node_id);

    const auto& control_plane = fabric_context.get_control_plane();
    const bool is_2d_fabric = fabric_context.is_2D_routing_enabled();

    if (!is_2d_fabric) {
        TT_FATAL(
            src_fabric_node_id.mesh_id == dst_fabric_node_id.mesh_id,
            "Currently only the chips on the same mesh are supported for 1D fabric. Src: {}, Dst: {}",
            src_fabric_node_id,
            dst_fabric_node_id);
    }

    // get the direction in which the data will be forwarded from the src_fabric_node_id
    std::optional<RoutingDirection> forwarding_direction;
    if (is_2d_fabric) {
        forwarding_direction = control_plane.get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
    } else {
        // TODO: Workaround for #22524 routing tables not having wraparound links
        // for 1D fabric, we loop to match the dst chip since we need to ensure src and dst are on the same line
        // remove this once control plane has row/col info/view
        for (const auto& direction : FabricContext::routing_directions) {
            // This assumes all neighbor chips to the dst mesh are the same
            auto neighbors = control_plane.get_chip_neighbors(src_fabric_node_id, direction);
            auto neighbor_mesh_chips = neighbors.find(dst_fabric_node_id.mesh_id);
            if (neighbor_mesh_chips == neighbors.end() ||
                (std::find(
                     neighbor_mesh_chips->second.begin(),
                     neighbor_mesh_chips->second.end(),
                     dst_fabric_node_id.chip_id) == neighbor_mesh_chips->second.end())) {
                continue;
            }

            forwarding_direction = direction;
            break;
        }
    }
    TT_FATAL(
        forwarding_direction.has_value(),
        "Could not find any forwarding direction from src {} to dst {}",
        src_fabric_node_id,
        dst_fabric_node_id);

    const auto fabric_router_channel = get_worker_fabric_router_channel(
        control_plane, src_fabric_node_id, dst_fabric_node_id, forwarding_direction.value(), link_idx);

    uint32_t worker_teardown_semaphore_id;
    uint32_t worker_buffer_index_semaphore_id;
    uint32_t worker_flow_control_semaphore_id;

    if constexpr (std::is_same_v<ProgramOrDescriptor, tt::tt_metal::ProgramDescriptor>) {
        auto teardown_sem_id_opt = worker_program_or_desc.find_available_semaphore_id(worker_core, core_type);
        TT_FATAL(teardown_sem_id_opt.has_value(), "No available semaphore ID for teardown semaphore");
        worker_teardown_semaphore_id = teardown_sem_id_opt.value();
        worker_program_or_desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = worker_teardown_semaphore_id,
            .core_type = core_type,
            .core_ranges = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(worker_core, worker_core)),
            .initial_value = 0});

        auto buffer_index_sem_id_opt = worker_program_or_desc.find_available_semaphore_id(worker_core, core_type);
        TT_FATAL(buffer_index_sem_id_opt.has_value(), "No available semaphore ID for buffer index semaphore");
        worker_buffer_index_semaphore_id = buffer_index_sem_id_opt.value();
        worker_program_or_desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = worker_buffer_index_semaphore_id,
            .core_type = core_type,
            .core_ranges = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(worker_core, worker_core)),
            .initial_value = 0});
    } else {
        worker_teardown_semaphore_id = tt_metal::CreateSemaphore(worker_program_or_desc, {worker_core}, 0, core_type);
        worker_buffer_index_semaphore_id =
            tt_metal::CreateSemaphore(worker_program_or_desc, {worker_core}, 0, core_type);
    }

    if (core_type == CoreType::WORKER) {
        append_worker_to_fabric_edm_sender_rt_args(
            fabric_router_channel, worker_teardown_semaphore_id, worker_buffer_index_semaphore_id, worker_args);
        record_worker_fabric_connection_for_emule(
            src_fabric_node_id, dst_fabric_node_id, worker_core, forwarding_direction.value());
    } else {
        // TODO: will be deprecated. currently for ethernet dispatch case
        //       ethernet core need to have same memory mapping as worker
        const auto router_direction = control_plane.routing_direction_to_eth_direction(forwarding_direction.value());

        // src_chip_id is still required to get the fabric_router_virtual_core from tt_cluster
        ChipId src_chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(src_fabric_node_id);

        tt::tt_metal::CoreCoord fabric_router_virtual_core =
            fabric_context.get_cluster().get_virtual_eth_core_from_channel(src_chip_id, fabric_router_channel);

        const auto& edm_config = fabric_context.get_builder_context().get_fabric_router_config();
        auto* channel_allocator = edm_config.channel_allocator.get();
        auto* const static_channel_allocator =
            dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(channel_allocator);
        TT_FATAL(
            static_channel_allocator != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator.");
        // Sender channel 0 is always for local worker in the new design
        const auto sender_channel = 0;
        tt::tt_fabric::SenderWorkerAdapterSpec edm_connection = {
            .edm_noc_x = fabric_router_virtual_core.x,
            .edm_noc_y = fabric_router_virtual_core.y,
            .edm_buffer_base_addr = static_channel_allocator->get_sender_channel_base_address(sender_channel),
            .num_buffers_per_channel = static_channel_allocator->get_sender_channel_number_of_slots(sender_channel),
            .edm_l1_sem_addr = edm_config.sender_channels_local_flow_control_semaphore_address[sender_channel],
            .edm_connection_handshake_addr = edm_config.sender_channels_connection_semaphore_address[sender_channel],
            .edm_worker_location_info_addr = edm_config.sender_channels_worker_conn_info_base_address[sender_channel],
            .buffer_size_bytes = edm_config.channel_buffer_size_bytes,
            .buffer_index_semaphore_id = edm_config.sender_channels_buffer_index_semaphore_address[sender_channel],
            .edm_direction = router_direction};

        if constexpr (std::is_same_v<ProgramOrDescriptor, tt::tt_metal::ProgramDescriptor>) {
            auto flow_control_sem_id_opt = worker_program_or_desc.find_available_semaphore_id(worker_core, core_type);
            TT_FATAL(flow_control_sem_id_opt.has_value(), "No available semaphore ID for flow control semaphore");
            worker_flow_control_semaphore_id = flow_control_sem_id_opt.value();

            worker_program_or_desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
                .id = worker_flow_control_semaphore_id,
                .core_type = core_type,
                .core_ranges = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(worker_core, worker_core)),
                .initial_value = 0});
        } else {
            worker_flow_control_semaphore_id =
                tt_metal::CreateSemaphore(worker_program_or_desc, {worker_core}, 0, core_type);
        }

        append_worker_to_fabric_edm_sender_rt_args(
            edm_connection,
            worker_flow_control_semaphore_id,
            worker_teardown_semaphore_id,
            worker_buffer_index_semaphore_id,
            worker_args);
    }
}

template <typename ProgramOrDescriptor>
void append_fabric_connection_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    const uint32_t link_idx,
    ProgramOrDescriptor& worker_program_or_desc,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    CoreType core_type) {
    const auto& fabric_context = mesh_device.impl().metal_env().get_control_plane().get_fabric_context();
    append_fabric_connection_rt_args<ProgramOrDescriptor>(
        fabric_context,
        src_fabric_node_id,
        dst_fabric_node_id,
        link_idx,
        worker_program_or_desc,
        worker_core,
        worker_args,
        core_type);
}

bool are_intra_mesh_neighbors(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, const FabricNodeId& node_a, const FabricNodeId& node_b) {
    if (node_a.mesh_id != node_b.mesh_id) {
        return false;
    }
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    const auto& directions = FabricContext::routing_directions;
    return std::any_of(directions.begin(), directions.end(), [&](const auto direction) {
        return is_neighbor_in_direction(control_plane, node_a, node_b, direction);
    });
}

std::vector<eth_chan_directions> get_neighbor_eth_directions(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id) {
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    std::vector<eth_chan_directions> directions;
    directions.reserve(FabricContext::routing_directions.size());
    for (const auto& direction : FabricContext::routing_directions) {
        if (is_neighbor_in_direction(control_plane, src_fabric_node_id, dst_fabric_node_id, direction)) {
            directions.push_back(control_plane.routing_direction_to_eth_direction(direction));
        }
    }
    return directions;
}

// append runtime parameter for RoutingPlaneConnectionManager
// convenience function using RoutingDirection's
template <typename ProgramOrDescriptor>
uint32_t append_routing_plane_connection_manager_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<eth_chan_directions>& attempted_directionss,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    FabricApiType api_type,
    CoreType core_type) {
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();

    std::vector<FabricNodeId> dst_nodes;
    dst_nodes.reserve(attempted_directionss.size());
    std::unordered_set<RoutingDirection> used_directions;
    for (auto dir : attempted_directionss) {
        auto routing_direction = control_plane.eth_direction_to_routing_direction(dir);
        TT_FATAL(
            !used_directions.contains(routing_direction),
            "Multiple ethernet cores in the same direction ({}) are not currently supported. "
            "This restriction will be removed in a future update when proper multi-core routing is implemented.",
            routing_direction);
        used_directions.insert(routing_direction);
        auto neighbors = control_plane.get_intra_chip_neighbors(src_fabric_node_id, routing_direction);

        if (!neighbors.empty()) {
            dst_nodes.push_back(FabricNodeId(src_fabric_node_id.mesh_id, neighbors[0]));
        }
    }

    append_routing_plane_connection_manager_rt_args<ProgramOrDescriptor>(
        mesh_device,
        src_fabric_node_id,
        dst_nodes,
        connection_link_indices,
        worker_program_or_desc,
        kernel_id,
        worker_core,
        worker_args,
        api_type,
        core_type);

    return dst_nodes.size();
}

// Inject fabric kernel defines (API_TYPE_*, FABRIC_2D) onto the kernel identified by kernel_id.
// Template: ProgramDescriptor appends to .defines vector; Program calls add_defines().
template <typename ProgramOrDescriptor>
void inject_fabric_kernel_defines(
    const FabricContext& fabric_context,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    FabricApiType api_type) {
    auto add_kernel_defines = [&, kernel_ref = [&]() {
        if constexpr (std::is_same_v<std::decay_t<ProgramOrDescriptor>, tt::tt_metal::ProgramDescriptor>) {
            return &worker_program_or_desc.kernels[kernel_id];
        } else {
            return worker_program_or_desc.impl().get_kernel(kernel_id);
        }
    }()](std::initializer_list<std::pair<std::string, std::string>> defines) {
        if constexpr (std::is_same_v<std::decay_t<ProgramOrDescriptor>, tt::tt_metal::ProgramDescriptor>) {
            for (const auto& define : defines) {
                kernel_ref->defines.push_back(define);
            }
        } else {
            kernel_ref->add_defines(std::map<std::string, std::string>(defines.begin(), defines.end()));
        }
    };

    switch (api_type) {
        case FabricApiType::Linear: add_kernel_defines({{"API_TYPE_Linear", "1"}}); break;
        case FabricApiType::Mesh: add_kernel_defines({{"API_TYPE_Mesh", "1"}}); break;
        default: TT_FATAL(false, "Unsupported FabricApiType: {}", static_cast<int>(api_type));
    }
    if (fabric_context.is_2D_routing_enabled()) {
        add_kernel_defines({{"FABRIC_2D", "1"}});
    }
}

// Core: append connection manager RT args for one or more routes (no kernel defines).
// Use inject_fabric_kernel_defines() separately when defines are needed on the kernel.
template <typename ProgramOrDescriptor>
void append_routing_plane_connection_manager_rt_args_impl(
    const ControlPlane& control_plane,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    CoreType core_type) {
    // 1) append tag (like direction) and fabric connection info for each route
    TT_FATAL(
        connection_link_indices.empty() ||
            (connection_link_indices.size() == 1 || connection_link_indices.size() == dst_nodes.size()),
        "connection_link_indices must be empty or have size 1 or the same size as dst_nodes");

    const auto& fabric_context = control_plane.get_fabric_context();
    const auto get_eth_direction = [&](const FabricNodeId& dst_node) -> std::optional<eth_chan_directions> {
        const auto routing_direction = control_plane.get_forwarding_direction(src_fabric_node_id, dst_node);
        if (!routing_direction.has_value()) {
            return std::nullopt;
        }
        return control_plane.routing_direction_to_eth_direction(routing_direction.value());
    };

    // TODO: Remove this restriction once multiple ethernet cores per direction are supported
    // https://github.com/tenstorrent/tt-metal/issues/27221
    // Check for duplicate directions in dst_nodes to prevent using multiple ethernet cores in same
    // direction
    std::unordered_set<eth_chan_directions> used_directions;
    for (const auto& dst_node : dst_nodes) {
        auto dir_opt = get_eth_direction(dst_node);
        if (dir_opt.has_value()) {
            TT_FATAL(
                !used_directions.contains(dir_opt.value()),
                "Multiple ethernet cores in the same direction ({}) are not currently supported. "
                "This restriction will be removed in a future update when proper multi-core routing is implemented.",
                dir_opt.value());
            used_directions.insert(dir_opt.value());
        }
    }

    for (size_t i = 0; i < dst_nodes.size(); i++) {
        const auto& dst_node = dst_nodes[i];
        auto dir_opt = get_eth_direction(dst_node);
        TT_FATAL(
            dir_opt.has_value(),
            "Could not determine forwarding direction from src {} to first hop {}",
            src_fabric_node_id,
            dst_node);
        // Use direction as tag for ConnectionSlot
        worker_args.push_back(static_cast<uint32_t>(dir_opt.value()));

        uint32_t link_idx = 0;
        if (!connection_link_indices.empty()) {
            if (connection_link_indices.size() == 1) {
                link_idx = connection_link_indices[0];
            } else {
                link_idx = connection_link_indices[i];
            }
        } else {
            const auto links = get_forwarding_link_indices(control_plane, src_fabric_node_id, dst_node);
            TT_FATAL(!links.empty(), "No forwarding links available from {} to {}", src_fabric_node_id, dst_node);
            link_idx = links[0];
        }

        append_fabric_connection_rt_args<ProgramOrDescriptor>(
            fabric_context,
            src_fabric_node_id,
            dst_node,
            link_idx,
            worker_program_or_desc,
            worker_core,
            worker_args,
            core_type);
    }

    // 2) Append additional info for 2D Mesh
    if (fabric_context.is_2D_routing_enabled()) {
        worker_args.push_back(src_fabric_node_id.chip_id);        // my_chip_id
        worker_args.push_back(src_fabric_node_id.mesh_id.get());  // my_mesh_id

        // For each target, append dst_dev_id and dst_mesh_id (per-header)
        for (const auto& dst_node : dst_nodes) {
            // dst_dev_id
            worker_args.push_back(static_cast<uint16_t>(dst_node.chip_id));
            // dst_mesh_id
            worker_args.push_back(static_cast<uint16_t>(*dst_node.mesh_id));
        }
    }
}

// append runtime parameter for RoutingPlaneConnectionManager
// Original API — injects defines + semaphores + RT args into the PD.
template <typename ProgramOrDescriptor>
void append_routing_plane_connection_manager_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    FabricApiType api_type,
    CoreType core_type) {
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    append_routing_plane_connection_manager_rt_args_impl(
        control_plane,
        src_fabric_node_id,
        dst_nodes,
        connection_link_indices,
        worker_program_or_desc,
        worker_core,
        worker_args,
        core_type);
    inject_fabric_kernel_defines(control_plane.get_fabric_context(), worker_program_or_desc, kernel_id, api_type);
}

static void append_routing_plane_connection_manager_rt_args_flat_addr_impl(
    const FabricContext& fabric_context,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<FabricNodeId>& dst_nodes,
    std::vector<uint32_t>& worker_args) {
    // Per-slot: tag, eth_channel, teardown_sem, buffer_index_sem (all unused in flat-addressing).
    // Push zeros so build_from_args reads them without fault.
    for (size_t i = 0; i < dst_nodes.size(); ++i) {
        worker_args.push_back(0u);
        worker_args.push_back(0u);
        worker_args.push_back(0u);
        worker_args.push_back(0u);
    }
    // FABRIC_2D suffix -- the only fields Horizon's impl actually uses.
    if (fabric_context.is_2D_routing_enabled()) {
        worker_args.push_back(src_fabric_node_id.chip_id);
        worker_args.push_back(src_fabric_node_id.mesh_id.get());
        for (const auto& dst_node : dst_nodes) {
            worker_args.push_back(static_cast<uint16_t>(dst_node.chip_id));
            worker_args.push_back(static_cast<uint16_t>(*dst_node.mesh_id));
        }
    }
}

void append_routing_plane_connection_manager_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    tt::tt_metal::KernelSpec& kernel_spec,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    FabricApiType api_type,
    CoreType core_type) {
    (void)connection_link_indices;
    (void)worker_core;
    (void)core_type;
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    TT_FATAL(
        control_plane.fabric_uses_flat_addressing(),
        "KernelSpec overload of append_routing_plane_connection_manager_rt_args requires a "
        "flat-addressing architecture (Horizon). Use the Program or ProgramDescriptor overload "
        "for EDM-based architectures.");
    const auto& fabric_context = control_plane.get_fabric_context();
    append_routing_plane_connection_manager_rt_args_flat_addr_impl(
        fabric_context, src_fabric_node_id, dst_nodes, worker_args);
    switch (api_type) {
        case FabricApiType::Linear: kernel_spec.compiler_options.defines.emplace("API_TYPE_Linear", "1"); break;
        case FabricApiType::Mesh: kernel_spec.compiler_options.defines.emplace("API_TYPE_Mesh", "1"); break;
        default: TT_FATAL(false, "Unsupported FabricApiType: {}", static_cast<int>(api_type));
    }
    if (fabric_context.is_2D_routing_enabled()) {
        kernel_spec.compiler_options.defines.emplace("FABRIC_2D", "1");
    }
}

std::vector<uint32_t> get_forwarding_link_indices(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id) {
    return get_forwarding_link_indices(
        mesh_device.impl().metal_env().get_control_plane(), src_fabric_node_id, dst_fabric_node_id);
}

tt::tt_metal::CoreCoord get_forwarding_eth_core(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx) {
    auto& metal_env = mesh_device.impl().metal_env();
    const auto& control_plane = metal_env.get_control_plane();
    const auto forwarding_direction = control_plane.get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
    TT_FATAL(
        forwarding_direction.has_value(),
        "Could not determine forwarding direction from src {} to dst {}",
        src_fabric_node_id,
        dst_fabric_node_id);

    const auto eth_chans =
        control_plane.get_active_fabric_eth_channels_in_direction(src_fabric_node_id, forwarding_direction.value());
    TT_FATAL(
        link_idx < eth_chans.size(),
        "Requested link index {} is out of bounds. {} ethernet channels available to forward b/w src {} and dst {}",
        link_idx,
        eth_chans.size(),
        src_fabric_node_id,
        dst_fabric_node_id);

    const auto& cluster = metal_env.get_cluster();
    const auto physical_chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(src_fabric_node_id);
    return cluster.get_logical_ethernet_core_from_virtual(
        physical_chip_id, cluster.get_virtual_eth_core_from_channel(physical_chip_id, eth_chans[link_idx]));
}

tt::tt_fabric::Topology get_fabric_topology(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    return control_plane.get_fabric_context().get_fabric_topology();
}

bool is_intermesh_vc_disabled(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& fabric_context = mesh_device.impl().metal_env().get_control_plane().get_fabric_context();
    return fabric_context.has_builder_context() &&
           fabric_context.get_builder_context().get_intermesh_vc_config().intermesh_vc_disabled;
}

FabricConfig GetFabricConfig(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    return mesh_device.impl().metal_env().get_fabric_config();
}

FabricConfig GetFabricConfig() {
    // TODO(#52020): resolves the default context; deprecated in favour of the MeshDevice form.
    return tt::tt_metal::MetalContext::instance().get_fabric_config();
}

void SetFabricConfig(
    FabricConfig fabric_config,
    FabricReliabilityMode reliability_mode,
    std::optional<uint8_t> num_routing_planes,
    FabricTensixConfig fabric_tensix_config,
    FabricUDMMode fabric_udm_mode,
    FabricManagerMode fabric_manager,
    FabricRouterConfig router_config) {
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config,
        reliability_mode,
        num_routing_planes,
        fabric_tensix_config,
        fabric_udm_mode,
        fabric_manager,
        router_config);
}

namespace {

std::optional<eth_chan_directions> eth_forwarding_direction(
    const ControlPlane& control_plane, FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id) {
    auto routing_direction = control_plane.get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
    if (!routing_direction.has_value()) {
        return std::nullopt;
    }
    return control_plane.routing_direction_to_eth_direction(routing_direction.value());
}

}  // namespace

std::optional<eth_chan_directions> get_eth_forwarding_direction(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    FabricNodeId src_fabric_node_id,
    FabricNodeId dst_fabric_node_id) {
    return eth_forwarding_direction(
        mesh_device.impl().metal_env().get_control_plane(), src_fabric_node_id, dst_fabric_node_id);
}

std::optional<eth_chan_directions> get_eth_forwarding_direction(
    FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id) {
    // TODO(#52020): resolves the default context; deprecated in favour of the MeshDevice form.
    return eth_forwarding_direction(
        tt::tt_metal::MetalContext::instance().get_control_plane(), src_fabric_node_id, dst_fabric_node_id);
}

bool is_1d_fabric_config(tt::tt_fabric::FabricConfig fabric_config) {
    return fabric_config == tt::tt_fabric::FabricConfig::FABRIC_1D ||
           fabric_config == tt::tt_fabric::FabricConfig::FABRIC_1D_RING ||
           fabric_config == tt::tt_fabric::FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE;
}

bool is_2d_fabric_config(tt::tt_fabric::FabricConfig fabric_config) {
    return fabric_config == tt::tt_fabric::FabricConfig::FABRIC_2D ||
           fabric_config == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X ||
           fabric_config == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y ||
           fabric_config == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY ||
           // dim_types defaults are always FABRIC_2D or a 2D torus.
           fabric_config == tt::tt_fabric::FabricConfig::MGD_DEFAULT;
}

namespace experimental {

size_t get_number_of_available_routing_planes(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, size_t cluster_axis, size_t row_or_col) {
    TT_FATAL(cluster_axis < 2, "Invalid cluster axis {}. Must be 0 or 1", cluster_axis);
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    const auto& mesh_view = mesh_device.get_view();

    // Axis 0 runs down a column, axis 1 along a row.
    const auto nodes = cluster_axis == 0 ? mesh_view.get_fabric_node_ids_on_column(row_or_col)
                                         : mesh_view.get_fabric_node_ids_on_row(row_or_col);

    auto usable_planes = [&](const FabricNodeId& src, const FabricNodeId& dst) -> size_t {
        const auto directions = get_neighbor_eth_directions(mesh_device, src, dst);
        if (directions.empty()) {
            return 0;  // the two chips are not wired together
        }
        return control_plane.get_num_usable_routing_planes(
            src, control_plane.eth_direction_to_routing_direction(directions.front()));
    };

    std::optional<size_t> num_planes;
    // Both ends describe the same link, so take the lower count. Never report more links than one
    // side can open.
    auto measure_link = [&](const FabricNodeId& a, const FabricNodeId& b) {
        for (const size_t planes : {usable_planes(a, b), usable_planes(b, a)}) {
            // Zero means the pair is not wired, or every plane is reserved for dispatch, or the
            // chip belongs to another host. None of those say anything about what this row or
            // column can open, so skip it instead of pulling the min down to zero.
            if (planes > 0) {
                num_planes = num_planes.has_value() ? std::min(*num_planes, planes) : planes;
            }
        }
    };

    for (size_t i = 1; i < nodes.size(); i++) {
        measure_link(nodes[i - 1], nodes[i]);
    }
    if (nodes.size() > 2) {
        measure_link(nodes.back(), nodes.front());  // the closing link of a ring, if it is wired
    }
    return num_planes.value_or(0);
}

}  // namespace experimental

template void append_fabric_connection_rt_args<tt::tt_metal::Program>(
    const FabricContext&,
    const FabricNodeId&,
    const FabricNodeId&,
    const uint32_t,
    tt::tt_metal::Program&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    CoreType);

template void append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
    const FabricContext&,
    const FabricNodeId&,
    const FabricNodeId&,
    const uint32_t,
    tt::tt_metal::ProgramDescriptor&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    CoreType);

template void append_fabric_connection_rt_args<tt::tt_metal::Program>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const FabricNodeId&,
    const uint32_t,
    tt::tt_metal::Program&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    CoreType);

template void append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const FabricNodeId&,
    const uint32_t,
    tt::tt_metal::ProgramDescriptor&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    CoreType);

template uint32_t append_routing_plane_connection_manager_rt_args<tt::tt_metal::ProgramDescriptor>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const std::vector<eth_chan_directions>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::ProgramDescriptor&,
    tt::tt_metal::KernelHandle&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    FabricApiType,
    CoreType);

template uint32_t append_routing_plane_connection_manager_rt_args<tt::tt_metal::Program>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const std::vector<eth_chan_directions>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::Program&,
    tt::tt_metal::KernelHandle&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    FabricApiType,
    CoreType);

template void append_routing_plane_connection_manager_rt_args<tt::tt_metal::ProgramDescriptor>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const std::vector<FabricNodeId>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::ProgramDescriptor&,
    tt::tt_metal::KernelHandle&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    FabricApiType,
    CoreType);

template void append_routing_plane_connection_manager_rt_args<tt::tt_metal::Program>(
    const tt::tt_metal::distributed::MeshDevice&,
    const FabricNodeId&,
    const std::vector<FabricNodeId>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::Program&,
    tt::tt_metal::KernelHandle&,
    const tt::tt_metal::CoreCoord&,
    std::vector<uint32_t>&,
    FabricApiType,
    CoreType);

}  // namespace tt::tt_fabric

namespace tt::tt_metal::internal {

std::vector<tt::tt_fabric::MeshId> get_all_fabric_mesh_ids() {
    return tt::tt_metal::MetalContext::instance().get_control_plane().get_mesh_graph().get_mesh_ids();
}

namespace {

std::vector<std::pair<std::string, std::string>> fabric_kernel_defines(
    const tt::tt_fabric::ControlPlane& control_plane, tt::tt_fabric::FabricApiType api_type) {
    const auto& fabric_context = control_plane.get_fabric_context();

    std::vector<std::pair<std::string, std::string>> defines;
    defines.reserve(2);
    switch (api_type) {
        case tt::tt_fabric::FabricApiType::Linear: defines.push_back({"API_TYPE_Linear", "1"}); break;
        case tt::tt_fabric::FabricApiType::Mesh: defines.push_back({"API_TYPE_Mesh", "1"}); break;
        default: TT_FATAL(false, "Unsupported FabricApiType: {}", static_cast<int>(api_type));
    }
    if (fabric_context.is_2D_routing_enabled()) {
        // `api_type` selects the API *surface* -- Linear (1D) versus Mesh (2D). It is not an ABI
        // choice: there is one 2D codec, so express is a flavour of mesh routing rather than a third
        // api_type. Exact mesh shape is read from routing_l1_info_t by route-producing workers, while
        // configuration-wide header sizing and express capacity are injected by CreateKernel.
        defines.push_back({"FABRIC_2D", "1"});
    }
    return defines;
}

}  // namespace

// Query the kernel defines required by the current fabric configuration.
// Pure query — no PD mutation, no side effects. Call before kernel compilation.
std::vector<std::pair<std::string, std::string>> get_fabric_kernel_defines(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, tt::tt_fabric::FabricApiType api_type) {
    return fabric_kernel_defines(mesh_device.impl().metal_env().get_control_plane(), api_type);
}

std::vector<std::pair<std::string, std::string>> get_fabric_kernel_defines(tt::tt_fabric::FabricApiType api_type) {
    // TODO(#52020): resolves the default context; deprecated in favour of the MeshDevice form.
    return fabric_kernel_defines(tt::tt_metal::MetalContext::instance().get_control_plane(), api_type);
}

namespace {

size_t fabric_connection_rt_args_size(const tt::tt_fabric::FabricContext& fabric_context, size_t num_connections) {
    // RoutingPlaneConnectionManager consumes four words per connection: direction,
    // ethernet channel, teardown semaphore, and producer cursor. 2D routing also has
    // two shared header words and two destination words per connection. No template
    // option changes this layout.
    constexpr size_t connection_words = 4;
    constexpr size_t routing_2d_header_words = 2;
    constexpr size_t routing_2d_destination_words = 2;
    return num_connections * connection_words +
           (fabric_context.is_2D_routing_enabled()
                ? routing_2d_header_words + num_connections * routing_2d_destination_words
                : 0);
}

}  // namespace

size_t fabric_connection_rt_args_size(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, size_t num_connections) {
    return fabric_connection_rt_args_size(
        mesh_device.impl().metal_env().get_control_plane().get_fabric_context(), num_connections);
}

namespace {

// Compute fabric connection RT args without any PD mutation.
// The two per-connection semaphore values are copied through verbatim; sem_args_are_l1_addresses
// only says what they are, so they can be validated here.
// Returns the flat RT args vector for RoutingPlaneConnectionManager::build_from_args().
//
// Reads the HAL, routing and RT-arg size from `control_plane`, not through the public queries, which
// each do their own lookup.
std::vector<uint32_t> compute_fabric_connection_rt_args_impl(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    const std::vector<uint32_t>& teardown_sem_args,
    const std::vector<uint32_t>& buffer_index_sem_args,
    bool sem_args_are_l1_addresses) {
    TT_FATAL(
        teardown_sem_args.size() == dst_nodes.size(),
        "teardown_sem_args size ({}) must match dst_nodes size ({})",
        teardown_sem_args.size(),
        dst_nodes.size());
    TT_FATAL(
        buffer_index_sem_args.size() == dst_nodes.size(),
        "buffer_index_sem_args size ({}) must match dst_nodes size ({})",
        buffer_index_sem_args.size(),
        dst_nodes.size());
    TT_FATAL(
        connection_link_indices.empty() ||
            (connection_link_indices.size() == 1 || connection_link_indices.size() == dst_nodes.size()),
        "connection_link_indices must be empty or have size 1 or the same size as dst_nodes");

    const auto& fabric_context = control_plane.get_fabric_context();

    const std::pair<const std::vector<uint32_t>&, const char*> sem_arg_arrays[] = {
        {teardown_sem_args, "teardown_sem_args"}, {buffer_index_sem_args, "buffer_index_sem_args"}};
    if (sem_args_are_l1_addresses) {
        // Both are 16 B NoC targets: the EDM remotely increments the teardown flag and block-reads
        // a 16 B SenderChannelProducerCursor into the buffer-index address.
        constexpr uint32_t k_sem_address_alignment = 16;
        const auto& hal = fabric_context.get_hal();
        // A larger worker_l1_size puts the L1 allocator base below DEFAULT_UNRESERVED, but Device::initialize keeps
        // it at or above the kernel config base, so that is the floor.
        const uint32_t kernel_config_base = hal.get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::KERNEL_CONFIG);
        const uint32_t l1_end =
            hal.get_dev_addr(tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::BASE) +
            hal.get_dev_size(tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::BASE);
        for (const auto& [values, name] : sem_arg_arrays) {
            for (size_t i = 0; i < values.size(); i++) {
                TT_FATAL(
                    values[i] % k_sem_address_alignment == 0,
                    "{}[{}] ({:#x}) must be {} B aligned",
                    name,
                    i,
                    values[i],
                    k_sem_address_alignment);
                TT_FATAL(
                    values[i] >= kernel_config_base,
                    "{}[{}] ({:#x}) is below the kernel config base ({:#x}); sem_args_are_l1_addresses says these are "
                    "L1 addresses, not program semaphore ids",
                    name,
                    i,
                    values[i],
                    kernel_config_base);
                TT_FATAL(
                    values[i] <= l1_end - k_sem_address_alignment,
                    "{}[{}] ({:#x}) must leave its {} B landing zone below the Tensix L1 end ({:#x})",
                    name,
                    i,
                    values[i],
                    k_sem_address_alignment,
                    l1_end);
            }
        }
    } else {
        for (const auto& [values, name] : sem_arg_arrays) {
            for (size_t i = 0; i < values.size(); i++) {
                TT_FATAL(
                    values[i] < tt::tt_metal::NUM_SEMAPHORES,
                    "{}[{}] ({}) exceeds the maximum program semaphore id ({})",
                    name,
                    i,
                    values[i],
                    tt::tt_metal::NUM_SEMAPHORES - 1);
            }
        }
    }

    std::vector<uint32_t> worker_args;
    const size_t expected_size = fabric_connection_rt_args_size(fabric_context, dst_nodes.size());
    worker_args.reserve(expected_size);

    for (size_t i = 0; i < dst_nodes.size(); i++) {
        const auto& dst_node = dst_nodes[i];

        // Direction tag
        const auto forwarding_direction = control_plane.get_forwarding_direction(src_fabric_node_id, dst_node);
        TT_FATAL(
            forwarding_direction.has_value(),
            "Could not determine forwarding direction from src {} to first hop {}",
            src_fabric_node_id,
            dst_node);
        worker_args.push_back(
            static_cast<uint32_t>(control_plane.routing_direction_to_eth_direction(forwarding_direction.value())));

        // ETH channel
        uint32_t link_idx = 0;
        if (!connection_link_indices.empty()) {
            link_idx = (connection_link_indices.size() == 1) ? connection_link_indices[0] : connection_link_indices[i];
        } else {
            const auto links = tt::tt_fabric::get_forwarding_link_indices_in_direction(
                control_plane, src_fabric_node_id, dst_node, forwarding_direction.value());
            TT_FATAL(!links.empty(), "No forwarding links available from {} to {}", src_fabric_node_id, dst_node);
            link_idx = links[0];
        }

        const auto candidate_eth_chans =
            control_plane.get_active_fabric_eth_channels_in_direction(src_fabric_node_id, forwarding_direction.value());
        TT_FATAL(link_idx < candidate_eth_chans.size(), "Link index {} out of bounds", link_idx);
        const auto fabric_router_channel = candidate_eth_chans[link_idx];

        // Per-connection RT args: [eth_channel, teardown_sem, buffer_idx_sem]
        worker_args.push_back(fabric_router_channel);
        worker_args.push_back(teardown_sem_args[i]);
        worker_args.push_back(buffer_index_sem_args[i]);
    }

    // 2D metadata
    if (fabric_context.is_2D_routing_enabled()) {
        worker_args.push_back(src_fabric_node_id.chip_id);        // my_chip_id
        worker_args.push_back(src_fabric_node_id.mesh_id.get());  // my_mesh_id

        for (const auto& dst_node : dst_nodes) {
            worker_args.push_back(static_cast<uint16_t>(dst_node.chip_id));
            worker_args.push_back(static_cast<uint16_t>(*dst_node.mesh_id));
        }
    }

    TT_FATAL(
        worker_args.size() == expected_size,
        "Fabric connection RT-arg layout emitted {} words, expected {} for {} connections",
        worker_args.size(),
        expected_size,
        dst_nodes.size());

    return worker_args;
}

}  // namespace

std::vector<uint32_t> compute_fabric_connection_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    const std::vector<uint32_t>& teardown_sem_args,
    const std::vector<uint32_t>& buffer_index_sem_args,
    bool sem_args_are_l1_addresses) {
    return compute_fabric_connection_rt_args_impl(
        mesh_device.impl().metal_env().get_control_plane(),
        src_fabric_node_id,
        dst_nodes,
        connection_link_indices,
        teardown_sem_args,
        buffer_index_sem_args,
        sem_args_are_l1_addresses);
}

std::vector<uint32_t> compute_fabric_connection_rt_args(
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    const std::vector<uint32_t>& teardown_sem_args,
    const std::vector<uint32_t>& buffer_index_sem_args,
    bool sem_args_are_l1_addresses) {
    // TODO(#52020): resolves the default context; deprecated in favour of the MeshDevice form.
    return compute_fabric_connection_rt_args_impl(
        tt::tt_metal::MetalContext::instance().get_control_plane(),
        src_fabric_node_id,
        dst_nodes,
        connection_link_indices,
        teardown_sem_args,
        buffer_index_sem_args,
        sem_args_are_l1_addresses);
}

// No-defines variant: allocates semaphores + computes RT args, but does NOT inject kernel defines.
// Use with get_fabric_kernel_defines() when defines must be set before kernel compilation.
template <typename ProgramOrDescriptor>
void append_routing_plane_connection_rt_args_no_defines(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    tt::tt_fabric::FabricApiType api_type,
    CoreType core_type) {
    (void)kernel_id;
    (void)api_type;
    tt::tt_fabric::append_routing_plane_connection_manager_rt_args_impl(
        mesh_device.impl().metal_env().get_control_plane(),
        src_fabric_node_id,
        dst_nodes,
        connection_link_indices,
        worker_program_or_desc,
        worker_core,
        worker_args,
        core_type);
}

template void append_routing_plane_connection_rt_args_no_defines<tt::tt_metal::ProgramDescriptor>(
    const tt::tt_metal::distributed::MeshDevice&,
    const tt::tt_fabric::FabricNodeId&,
    const std::vector<tt::tt_fabric::FabricNodeId>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::ProgramDescriptor&,
    tt::tt_metal::KernelHandle&,
    const CoreCoord&,
    std::vector<uint32_t>&,
    tt::tt_fabric::FabricApiType,
    CoreType);

template void append_routing_plane_connection_rt_args_no_defines<tt::tt_metal::Program>(
    const tt::tt_metal::distributed::MeshDevice&,
    const tt::tt_fabric::FabricNodeId&,
    const std::vector<tt::tt_fabric::FabricNodeId>&,
    const std::vector<uint32_t>&,
    tt::tt_metal::Program&,
    tt::tt_metal::KernelHandle&,
    const CoreCoord&,
    std::vector<uint32_t>&,
    tt::tt_fabric::FabricApiType,
    CoreType);

}  // namespace tt::tt_metal::internal
