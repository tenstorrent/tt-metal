// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <mutex>
#include <unordered_map>
#include <vector>
#include <map>
#include <optional>
#include <ostream>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include "tt_metal/fabric/topology_mapper.hpp"
#include <tt_stl/assert.hpp>
#include <enchantum/enchantum.hpp>
#include <tt_stl/reflection.hpp>
#include "erisc_datamover_builder.hpp"
#include "tt_metal/fabric/axis_route_topology.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/packet_header_types.hpp"
#include "fabric/hw/inc/fabric_routing_mode.h"
#include "llrt/hal.hpp"

namespace tt::tt_fabric {

std::ostream& operator<<(std::ostream& os, const tt::tt_fabric::Topology& topology) {
    ttsl::reflection::operator<<(os, topology);
    return os;
}

std::unordered_map<MeshId, bool> FabricContext::check_for_wrap_around_mesh(const ControlPlane& control_plane) const {
    std::unordered_map<MeshId, bool> wrap_around_mesh;

    auto mesh_ids = control_plane.get_user_physical_mesh_ids();
    for (const auto& mesh_id : mesh_ids) {
        // We can wrap around mesh if the corner chip (logical chip 0) has exactly 2 connections
        const uint32_t corner_chip_id = 0;
        uint32_t corner_chip_connections = 0;
        for (const auto& direction : FabricContext::routing_directions) {
            if (!control_plane.get_intra_chip_neighbors(FabricNodeId(mesh_id, corner_chip_id), direction).empty()) {
                corner_chip_connections++;
            }
        }

        wrap_around_mesh[mesh_id] = (corner_chip_connections == 2);
    }
    return wrap_around_mesh;
}

uint32_t FabricContext::get_max_1d_hops_from_topology(const ControlPlane& control_plane) const {
    const auto& mesh_graph = control_plane.get_mesh_graph();

    // Extract mesh shapes from topology
    std::vector<MeshShape> mesh_shapes;
    auto mesh_ids = mesh_graph.get_mesh_ids();
    mesh_shapes.reserve(mesh_ids.size());
    for (const auto& mesh_id : mesh_ids) {
        mesh_shapes.push_back(mesh_graph.get_mesh_shape(mesh_id));
    }

    // Use helper function for hop calculation
    return compute_max_1d_hops(mesh_shapes);
}

uint32_t FabricContext::get_max_2d_action_map_bytes_from_topology(const ControlPlane& control_plane) const {
    const auto& mesh_graph = control_plane.get_mesh_graph();

    uint32_t max_bytes = 0;
    for (const auto& mesh_id : mesh_graph.get_mesh_ids()) {
        // Must match the GLOBAL shape embedded in routing_l1_info_t, since that is what worker
        // kernels widen against and routers use for their named compile-time shape.
        const auto shape = control_plane.get_physical_mesh_shape(mesh_id, MeshScope::GLOBAL);
        max_bytes = std::max(max_bytes, static_cast<uint32_t>(shape[0]) + static_cast<uint32_t>(shape[1]));
    }
    if (inter_domain_mesh_) {
        const auto shape = inter_domain_mesh_->shape();
        max_bytes = std::max(max_bytes, static_cast<uint32_t>(shape[0]) + static_cast<uint32_t>(shape[1]));
    }
    return max_bytes;
}

void FabricContext::compute_packet_specifications(
    const ControlPlane& control_plane, const tt_metal::Hal& hal, tt::ARCH arch) {
    // Query topology to determine optimal header sizes
    if (is_2D_routing_enabled_) {
        uint32_t required_action_map_bytes = get_max_2d_action_map_bytes_from_topology(control_plane);

        if (required_action_map_bytes == 0) {
            log_warning(
                tt::LogFabric,
                "2D action-map size was determined as 0, check mesh topology before running fabric workloads, "
                "defaulting to: {}",
                Limits::MAX_2D_ACTION_MAP_BYTES);
            // NOTE: Default to a non-zero value as we might be running tests in a simulated/mock environment
            required_action_map_bytes = Limits::MAX_2D_ACTION_MAP_BYTES;
        }

        TT_FATAL(
            required_action_map_bytes <= Limits::MAX_2D_ACTION_MAP_BYTES,
            "2D routing requires a {}B packet action map, exceeding the maximum of {}B.",
            required_action_map_bytes,
            Limits::MAX_2D_ACTION_MAP_BYTES);

        routing_2d_buffer_size_ = compute_2d_pkt_hdr_route_buffer_size(required_action_map_bytes);
    } else if (is_all_to_all_routing_enabled_) {
        // All-to-all: single-hop crossbar, no topology query needed
        max_1d_hops_ = 1;
        routing_1d_extension_words_ = compute_1d_pkt_hdr_extension_words(max_1d_hops_);
    } else {
        // 1D mode: query topology and validate against limits
        max_1d_hops_ = get_max_1d_hops_from_topology(control_plane);

        if (max_1d_hops_ == 0) {
            log_warning(
                tt::LogFabric,
                "Max 1D routing hops were determined as 0, check mesh topology before running fabric workloads, "
                "defaulting to: {}",
                Limits::MAX_1D_HOPS);
            // NOTE: Default to a non-zero value as we might be running tests in a simulated/mock environment
            max_1d_hops_ = Limits::MAX_1D_HOPS;
        }

        // Validate 1D topology against memory map limits
        // ROUTING_PATH_SIZE_1D = 1024 bytes / 16 bytes per entry = 64 chips max (63 hops)
        TT_FATAL(
            max_1d_hops_ <= Limits::MAX_1D_HOPS,
            "1D routing with {} hops exceeds maximum {} hops (ROUTING_PATH_SIZE_1D = 1024 bytes limit).",
            max_1d_hops_,
            Limits::MAX_1D_HOPS);

        static_assert(
            compute_1d_pkt_hdr_extension_words(Limits::MAX_1D_HOPS) <= PKT_HDR_1D_EXTENSION_WORDS.back(),
            "a 1D header must have enough extension words for the most hops the memory map allows");
        routing_1d_extension_words_ = compute_1d_pkt_hdr_extension_words(max_1d_hops_);
    }

    // Compute actual packet sizes based on topology
    packet_header_size_bytes_ = compute_packet_header_size_bytes(control_plane);
    max_payload_size_bytes_ = compute_max_payload_size_bytes(hal, arch);
    channel_buffer_size_bytes_ = packet_header_size_bytes_ + max_payload_size_bytes_;
}

tt::tt_fabric::Topology FabricContext::get_topology_from_config(tt::tt_fabric::FabricConfig fabric_config) {
    switch (fabric_config) {
        case tt::tt_fabric::FabricConfig::FABRIC_1D: return tt::tt_fabric::Topology::Linear;
        case tt::tt_fabric::FabricConfig::FABRIC_1D_RING: return tt::tt_fabric::Topology::Ring;
        case tt::tt_fabric::FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE: return tt::tt_fabric::Topology::NeighborExchange;
        case tt::tt_fabric::FabricConfig::FABRIC_2D: return tt::tt_fabric::Topology::Mesh;
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X:
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y:
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY: return tt::tt_fabric::Topology::Torus;
        case tt::tt_fabric::FabricConfig::FABRIC_ALL_TO_ALL: return tt::tt_fabric::Topology::AllToAll;
        case tt::tt_fabric::FabricConfig::DISABLED:
        case tt::tt_fabric::FabricConfig::CUSTOM:
        case tt::tt_fabric::FabricConfig::MGD_DEFAULT:
            TT_THROW("Unsupported fabric config: {}", enchantum::to_string(fabric_config));
    }
    return tt::tt_fabric::Topology::Linear;
}

PacketHeaderConfig FabricContext::get_packet_header_config() const {
    return {
        .is_2d = is_2D_routing_enabled_,
        .is_all_to_all = is_all_to_all_routing_enabled_,
        .extension_words = routing_1d_extension_words_,
        .route_buffer_size = routing_2d_buffer_size_};
}

size_t FabricContext::compute_packet_header_size_bytes(const ControlPlane& control_plane) const {
    const PacketHeaderConfig config = get_packet_header_config();
    const size_t header_size =
        visit_packet_header_type(config, []<typename Header>(std::type_identity<Header>) { return sizeof(Header); });

    if (control_plane.get_fabric_udm_mode() == tt::tt_fabric::FabricUDMMode::ENABLED) {
        TT_FATAL(is_2D_routing_enabled_, "UDM mode only supports 2D routing");
        // The UDM header is the 2D header followed by its control fields
        return header_size + sizeof(tt::tt_fabric::UDMControlFields);
    }
    return header_size;
}

size_t FabricContext::compute_max_payload_size_bytes(const tt_metal::Hal& hal, tt::ARCH arch) const {
    // If user provided override, validate and use it
    if (router_config_.max_packet_payload_size_bytes.has_value()) {
        return validate_and_apply_packet_size(hal, arch, router_config_.max_packet_payload_size_bytes.value());
    }
    // Default behavior
    if (is_2D_routing_enabled_) {
        return tt::tt_fabric::FabricEriscDatamoverBuilder::default_mesh_packet_payload_size_bytes;
    }
    return tt::tt_fabric::FabricEriscDatamoverBuilder::default_packet_payload_size_bytes;
}

FabricContext::FabricContext(
    ControlPlane& control_plane,
    const tt_metal::Hal& hal,
    const tt::Cluster& cluster,
    const llrt::RunTimeOptions& rtoptions,
    tt::tt_fabric::FabricConfig fabric_config,
    const FabricRouterConfig& router_config) :
    control_plane_(control_plane),
    hal_(hal),
    cluster_(cluster),
    rtoptions_(rtoptions),
    router_config_(router_config),
    is_ubb_galaxy_(cluster.is_ubb_galaxy()) {
    // === Initialization order critical - dependencies flow downward ===
    // fabric_config_ → topology_ → routing flags → packet specs

    // Step 1: Validate and store base configuration
    TT_FATAL(
        fabric_config != tt::tt_fabric::FabricConfig::DISABLED,
        "Trying to initialize fabric context for disabled fabric config");
    this->fabric_config_ = fabric_config;

    // Step 2: Derive topology (depends on: fabric_config_)
    this->topology_ = FabricContext::get_topology_from_config(fabric_config);
    this->wrap_around_mesh_ = this->check_for_wrap_around_mesh(control_plane);

    // Step 3: Compute routing flags (depends on: topology_)
    this->is_2D_routing_enabled_ = is_2D_topology(this->topology_);
    this->is_all_to_all_routing_enabled_ = (this->topology_ == tt::tt_fabric::Topology::AllToAll);
    this->bubble_flow_control_enabled_ = is_ring_or_torus(this->topology_);

    // Step 4: Compute and validate routing mode (depends on: topology_)
    this->compute_routing_mode();

    if (rtoptions_.get_fabric_inter_domain() && this->is_2D_routing_enabled_) {
        const auto& mesh_graph = control_plane.get_mesh_graph();
        const auto& psd = control_plane.get_physical_system_descriptor();
        std::vector<DomainLink> physical;
        for (MeshId mesh : mesh_graph.get_mesh_ids()) {
            for (ChipId chip = 0; chip < mesh_graph.get_mesh_shape(mesh).mesh_size(); ++chip) {
                const FabricNodeId a(mesh, chip);
                const auto asic = control_plane.get_asic_id_from_fabric_node_id(a);
                for (const auto& [peer_asic, link] : psd.get_eth_links(asic)) {
                    const auto id = psd.find_physical_node_id(peer_asic);
                    const auto b =
                        id ? control_plane.get_topology_mapper().find_fabric_node_id_from_physical_node_id(*id)
                           : std::nullopt;
                    if (b && a < *b) {
                        physical.push_back(
                            DomainLink{.a = a, .a_chan = link.src_chan, .b = *b, .b_chan = link.dst_chan});
                    }
                }
            }
        }
        this->inter_domain_mesh_ = make_inter_domain_mesh(mesh_graph, physical);
    }

    // Step 5: Compute packet specifications (depends on: routing flags)
    this->compute_packet_specifications(control_plane, hal, cluster.arch());

    // Step 6: Additional independent configs
    this->fabric_tensix_config_ = control_plane.get_fabric_tensix_config();

    // Compute intermesh VC configuration (requires ControlPlane to be initialized)
    // this->intermesh_vc_config_ = this->compute_intermesh_vc_config();

    builder_context_ = nullptr;
}

bool FabricContext::sizes_channels_per_router() const {
    const bool trims_channels = rtoptions_.has_fabric_trimming_profile() || rtoptions_.has_fabric_trimming_override() ||
                                rtoptions_.get_enable_channel_trimming_capture();
    return rtoptions_.get_fabric_graph_builder() && cluster_.arch() == tt::ARCH::BLACKHOLE &&
           !this->is_tensix_enabled() && !trims_channels;
}

// Destructor needed because of unique_ptr with forward-declared FabricBuilderContext
FabricContext::~FabricContext() = default;

// Used to check whether a physical mesh has external torus connections, to enable Ring topology.
// Note: is_wrap_around_mesh is true if the mesh does NOT have external torus connections.
// Returning true tells the fabric code that it must fold the internal connections on the corner chips in order to form
// a "torus mesh"
bool FabricContext::is_wrap_around_mesh(MeshId mesh_id) const {
    auto it = this->wrap_around_mesh_.find(mesh_id);
    TT_FATAL(it != this->wrap_around_mesh_.end(), "Querying wrap around mesh for an unknown mesh id");
    return it->second;
}

void FabricContext::keep_vc2_links_on_planes() {
    if (!this->inter_domain_mesh_) {
        return;
    }
    const auto planes = this->control_plane_.get_domain_routing_plane_count();
    if (!planes) {
        return;
    }
    auto& vc2_links = this->inter_domain_mesh_->vc2_links;
    const auto all = vc2_links.size();
    vc2_links = links_on_planes(vc2_links, *planes);
    if (vc2_links.size() < all) {
        log_info(
            tt::LogFabric,
            "inter-domain: VC2-only links on {} routing planes, {} of {} left unused",
            *planes,
            all - vc2_links.size(),
            all);
    }
}

bool FabricContext::is_switch_mesh(MeshId mesh_id) const {
    // Stub: returns false for now (all meshes are compute meshes)
    // TODO: Implement when switch mesh support lands - delegate to ControlPlane
    (void)mesh_id;  // Unused for now
    return false;
}

// ============ Builder Context Access ============

FabricBuilderContext& FabricContext::get_builder_context() {
    // Builder context is lazily initialized on first access. Wrap in std::call_once to prevent race conditions when
    // this function is called by multiple threads.
    std::call_once(
        builder_context_init_flag_, [this]() { builder_context_ = std::make_unique<FabricBuilderContext>(*this); });
    return *builder_context_;
}

const FabricBuilderContext& FabricContext::get_builder_context() const {
    // Builder context is lazily initialized on first access. Wrap in std::call_once to prevent race conditions when
    // this function is called by multiple threads.
    std::call_once(
        builder_context_init_flag_, [this]() { builder_context_ = std::make_unique<FabricBuilderContext>(*this); });
    return *builder_context_;
}

bool FabricContext::router_needs_deadlock_avoidance(
    const ControlPlane& control_plane,
    const FabricNodeId& fabric_node_id,
    eth_chan_directions direction,
    EdgeCapability capability) const {
    return link_is_on_ring(capability) && axis_has_protected_ring(control_plane, fabric_node_id, direction);
}

bool FabricContext::axis_has_protected_ring(
    const ControlPlane& control_plane, const FabricNodeId& fabric_node_id, eth_chan_directions direction) const {
    // The topology token cannot answer this under express routing: express chords can close a protected
    // ring on an axis the descriptor advertises as a line, so Topology::Torus would drop the bubble on a
    // ring that needs it. Asked per axis rather than per chip, since a per-node answer would elide the
    // guard on leaf chips and this flag also selects first-level ACK and the upstream credit path.
    if (control_plane.express_routing_enabled(fabric_node_id.mesh_id)) {
        return control_plane.mesh_has_protected_ring_in_axis_of(
            fabric_node_id.mesh_id, control_plane.eth_direction_to_routing_direction(direction));
    }

    if (topology_ == Topology::Ring) {
        return true;
    }
    if (topology_ == Topology::Torus) {
        // Express meshes returned above, so Z is no axis here: it closes no ring.
        if (direction == eth_chan_directions::Z) {
            return false;
        }
        const auto fabric_type = get_fabric_type(fabric_config_, is_ubb_galaxy_);
        // if we are not torused along a dimension, we dont need deadlock avoidance for that direction
        const bool is_north_south =
            (direction == eth_chan_directions::NORTH || direction == eth_chan_directions::SOUTH);
        const bool is_east_west = (direction == eth_chan_directions::EAST || direction == eth_chan_directions::WEST);

        const bool torus_mismatch = (fabric_type == FabricType::TORUS_X && is_north_south) ||
                                    (fabric_type == FabricType::TORUS_Y && is_east_west);

        return !torus_mismatch;
    }

    return false;
}

std::map<std::string, std::string> FabricContext::get_fabric_kernel_defines(const ControlPlane& control_plane) const {
    std::map<std::string, std::string> defines;

    // Only emit defines if routing mode has been computed
    if (routing_mode_ == ROUTING_MODE_UNDEFINED) {
        return defines;  // Return empty map
    }

    // Add routing mode define
    defines["ROUTING_MODE"] = std::to_string(routing_mode_);

    // Add UDM mode define - only define it when enabled (not "0"), since header checks with #ifdef
    bool udm_enabled = control_plane.get_fabric_udm_mode() == tt::tt_fabric::FabricUDMMode::ENABLED;
    if (udm_enabled) {
        defines["UDM_MODE"] = "1";
    }

    // Add dynamic packet header sizing defines based on topology
    if (is_2D_routing_enabled_) {
        // 2D routing: inject route buffer size
        defines["FABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE"] = std::to_string(routing_2d_buffer_size_);

        // Express routing is a compile-time choice on the device. When any locally bound mesh uses
        // express routing, compile every local kernel for it: FABRIC_EXPRESS_ENABLED gates express
        // support (e.g. worker connection-manager capacity), and FABRIC_EXPRESS_AXIS names the axis the
        // chords run along (RoutingDimension::Y = N/S, RoutingDimension::X = E/W) for
        // Fabric2DRoutingConfig. The defines serve the whole configuration, so the local meshes must
        // agree on the axis; exact mesh shape remains per-device runtime metadata in
        // routing_l1_info_t.
        std::optional<RoutingDimension> express_axis;
        for (const auto mesh_id : control_plane.get_local_mesh_id_bindings()) {
            if (!control_plane.express_routing_enabled(mesh_id)) {
                continue;
            }
            const auto* express_rings = control_plane.ring_for_direction(mesh_id, RoutingDirection::Z);
            TT_FATAL(express_rings != nullptr, "Mesh {} reports express routing but has no express rings", *mesh_id);
            // axis_dim numbers the axes Y = 0, X = 1.
            TT_FATAL(
                express_rings->axis_dim == 0 || express_rings->axis_dim == 1,
                "Mesh {} express rings have axis_dim {}, expected 0 (Y) or 1 (X)",
                *mesh_id,
                express_rings->axis_dim);
            const auto mesh_axis = express_rings->axis_dim == 0 ? RoutingDimension::Y : RoutingDimension::X;
            if (express_axis.has_value() && *express_axis != mesh_axis) {
                TT_FATAL(
                    false,
                    "FABRIC_EXPRESS_AXIS is configuration-wide: mesh {} runs express links along {} but another "
                    "locally bound mesh uses {}",
                    *mesh_id,
                    enchantum::to_string(mesh_axis),
                    enchantum::to_string(*express_axis));
            }
            express_axis = mesh_axis;
        }
        if (express_axis.has_value()) {
            defines["FABRIC_EXPRESS_ENABLED"] = "1";
            defines["FABRIC_EXPRESS_AXIS"] = *express_axis == RoutingDimension::Y ? "0" : "1";
        }
    } else {
        // 1D routing: inject extension words
        defines["FABRIC_1D_PKT_HDR_EXTENSION_WORDS"] = std::to_string(routing_1d_extension_words_);
    }

    return defines;
}

void FabricContext::compute_routing_mode() {
    // Compute routing mode from topology configuration
    // This consolidates the logic from fabric_host_utils.cpp's set_routing_mode functions

    // Determine dimension based on topology
    uint32_t dimension = is_2D_routing_enabled_ ? 2 : 1;
    TT_FATAL(dimension == 1 || dimension == 2, "Invalid dimension {}. Supported dimensions are 1 or 2", dimension);

    // Build routing mode from topology flags
    uint16_t mode = 0;
    if (topology_ == Topology::Ring) {
        mode |= (ROUTING_MODE_1D | ROUTING_MODE_RING);
    } else if (topology_ == Topology::Linear) {
        mode |= (ROUTING_MODE_1D | ROUTING_MODE_LINE);
    } else if (topology_ == Topology::NeighborExchange) {
        mode |= (ROUTING_MODE_1D | ROUTING_MODE_NEIGHBOR_EXCHANGE);
    } else if (topology_ == Topology::Mesh) {
        mode |= (ROUTING_MODE_2D | ROUTING_MODE_MESH);
    } else if (topology_ == Topology::Torus) {
        mode |= (ROUTING_MODE_2D | ROUTING_MODE_TORUS);
    } else if (topology_ == Topology::AllToAll) {
        mode |= (ROUTING_MODE_1D | ROUTING_MODE_ALL_TO_ALL);
    }

    mode |= ROUTING_MODE_LOW_LATENCY;

    // Validate dimension flags are orthogonal (only one can be set)
    TT_FATAL(
        __builtin_popcount(mode & (ROUTING_MODE_1D | ROUTING_MODE_2D | ROUTING_MODE_3D)) == 1,
        "Only one dimension mode (1D, 2D, 3D) can be active at once");

    // Validate topology flags are orthogonal
    TT_FATAL(
        __builtin_popcount(
            mode & (ROUTING_MODE_RING | ROUTING_MODE_LINE | ROUTING_MODE_NEIGHBOR_EXCHANGE | ROUTING_MODE_MESH |
                    ROUTING_MODE_TORUS | ROUTING_MODE_ALL_TO_ALL)) == 1,
        "Only one topology mode (RING, LINE, NEIGHBOR_EXCHANGE, MESH, TORUS, ALL_TO_ALL) can be active at once");

    // Validate 1D can't be used with MESH or TORUS
    TT_FATAL(
        !(mode & ROUTING_MODE_1D) || !(mode & (ROUTING_MODE_MESH | ROUTING_MODE_TORUS)),
        "1D routing mode cannot be combined with MESH or TORUS topology");

    // Validate 2D can't be used with LINE or RING
    TT_FATAL(
        !(mode & ROUTING_MODE_2D) || !(mode & (ROUTING_MODE_LINE | ROUTING_MODE_RING | ROUTING_MODE_NEIGHBOR_EXCHANGE)),
        "2D routing mode cannot be combined with LINE or RING or NEIGHBOR_EXCHANGE topology");

    routing_mode_ = mode;
}

size_t FabricContext::validate_and_apply_packet_size(
    const tt_metal::Hal& hal, tt::ARCH arch, size_t requested_size) const {
    // Get architecture-specific limit from single source of truth
    size_t max_allowed = FabricEriscDatamoverBuilder::get_max_packet_payload_size_for_arch(arch);

    TT_FATAL(
        requested_size <= max_allowed,
        "Requested packet size {} exceeds maximum {} for {}",
        requested_size,
        max_allowed,
        tt::arch_to_str(arch));

    TT_FATAL(requested_size > 0, "Packet size must be greater than 0");

    // Validate alignment (must be L1-aligned for NOC transfers)
    const auto alignment = hal.get_alignment(tt::tt_metal::HalMemType::L1);
    TT_FATAL(requested_size % alignment == 0, "Packet size {} must be {}-byte aligned", requested_size, alignment);

    return requested_size;
}

}  // namespace tt::tt_fabric
