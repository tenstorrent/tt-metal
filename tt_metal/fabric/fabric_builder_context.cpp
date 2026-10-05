// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/channel_trimming_import.hpp"
#include "tt_metal/fabric/channel_trimming_io.hpp"
#include "tt_metal/fabric/channel_trimming_report.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/llrt/hal.hpp"
#include "tt_metal/llrt/rtoptions.hpp"
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <cstdint>
#include <vector>

namespace tt::tt_fabric {

namespace {

// Does any intermesh edge in this fabric sit on a Z direction?
//
// Only such an edge produces the Z-facing intermesh boundary shape, whose channel counts the
// fabric-wide maximum below has to cover. Deliberately local to that maximum: no router's shape is
// derived from it -- each is derived from its own facing and edge capability -- so it is a property
// of the fabric being sized, not a configuration fact worth carrying in IntermeshVCConfig.
bool fabric_has_intermesh_z_edge(const MeshGraph& mesh_graph) {
    for (const auto& mesh_connections : mesh_graph.get_inter_mesh_connectivity()) {
        for (const auto& chip_connections : mesh_connections) {
            for (const auto& [dst_mesh_id, router_edge] : chip_connections) {
                if (router_edge.port_direction == RoutingDirection::Z) {
                    return true;
                }
            }
        }
    }
    return false;
}

const char* intermesh_vc_mode_name(IntermeshVCMode mode) {
    switch (mode) {
        case IntermeshVCMode::DISABLED: return "DISABLED";
        case IntermeshVCMode::EDGE_ONLY: return "EDGE_ONLY";
        case IntermeshVCMode::FULL_MESH: return "FULL_MESH";
        case IntermeshVCMode::FULL_MESH_WITH_PASS_THROUGH: return "FULL_MESH_WITH_PASS_THROUGH";
    }
    return "unknown";
}

}  // namespace

bool intermesh_graph_exceeds_one_hop(const InterMeshConnectivity& connectivity) {
    const auto mesh_count = static_cast<uint32_t>(connectivity.size());
    std::vector<std::vector<uint32_t>> neighbors(mesh_count);
    for (uint32_t src = 0; src < mesh_count; ++src) {
        for (const auto& chip_connections : connectivity[src]) {
            for (const auto& [dst_mesh_id, _] : chip_connections) {
                const auto dst = static_cast<uint32_t>(*dst_mesh_id);
                if (dst < mesh_count && dst != src) {
                    neighbors[src].push_back(dst);
                    neighbors[dst].push_back(src);
                }
            }
        }
    }
    for (uint32_t src = 0; src < mesh_count; ++src) {
        std::vector<uint8_t> visited(mesh_count, 0);
        visited[src] = 1;
        struct Hop {
            uint32_t mesh = 0;
            uint32_t distance = 0;
        };
        std::vector<Hop> pending{{src, 0}};
        for (size_t i = 0; i < pending.size(); ++i) {
            const Hop hop = pending[i];
            for (uint32_t next : neighbors[hop.mesh]) {
                if (visited[next] != 0) {
                    continue;
                }
                const uint32_t distance = hop.distance + 1;
                if (distance > 1) {
                    return true;
                }
                visited[next] = 1;
                pending.push_back(Hop{next, distance});
            }
        }
    }
    return false;
}

StreamAssignment FabricBuilderContext::compute_stream_assignment([[maybe_unused]] MeshId mesh_id) const {
    // The router takes the credits of every VC through L1 counters, on two TX queues or on a single-ERISC router's one
    // (it zeroes the counter blocks itself there), so the credit plan is the same for every mesh.
    const CreditTransportPlan plan{
        .vc0_uses_counters = true,
        .vc1_uses_counters = true,
        // VC2 has no completion register to fall back on -- the completed table stops at flat
        // position 8 and VC2's sender is position 9 -- so it rides counters wherever it exists.
        .vc2_uses_counters = intermesh_vc_config_.requires_vc2};

    std::array<uint32_t, builder_config::MAX_NUM_VCS> max_senders{};
    std::array<uint32_t, builder_config::MAX_NUM_VCS> max_receivers{};
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        max_senders[vc] = static_cast<uint32_t>(max_sender_channels_per_vc_[vc]);
        max_receivers[vc] = static_cast<uint32_t>(max_receiver_channels_per_vc_[vc]);
    }
    const StreamPlacementInputs placement{
        .max_sender_counts = max_senders,
        .max_receiver_counts = max_receivers,
        .vc2_present = intermesh_vc_config_.requires_vc2,
        .tensix_relay_present = fabric_context_.get_fabric_tensix_config() == tt::tt_fabric::FabricTensixConfig::UDM,
        .vc2_forwards = intermesh_vc_config_.vc2_forwards};
    return make_stream_assignment(stream_requirements(placement, plan));
}

const StreamAssignment& FabricBuilderContext::get_stream_assignment(MeshId mesh_id) const {
    const auto it = stream_assignments_.find(mesh_id);
    TT_FATAL(
        it != stream_assignments_.end(),
        "No stream assignment for mesh M{}: the map is filled at construction for the meshes bound to this host, "
        "and every caller asks about its own router's mesh",
        *mesh_id);
    return it->second;
}

void FabricBuilderContext::compute_max_channel_counts() {
    // Derive the shape of every router family present in this fabric. These are archetype
    // queries -- "what shape would a router with these facts have" -- so no router or layout
    // object is constructed; the derivation is a function call per family.
    const auto topology = fabric_context_.get_fabric_topology();

    std::vector<RouterVcShape> possible_shapes;

    // An express mesh router's VC0 is five wide, so the fabric-wide maximum has to account for it or
    // the shared router config would report fewer sender channels than a router actually maps -- the
    // variant-to-router channel lookup would then index past its end. Asked across every local mesh
    const auto& control_plane = fabric_context_.get_control_plane();
    ExpressAxis fabric_express_axis = ExpressAxis::NONE;
    for (const auto mesh_id : control_plane.get_local_mesh_id_bindings()) {
        const ExpressAxis mesh_express_axis = express_axis_of(control_plane, mesh_id);
        if (mesh_express_axis != ExpressAxis::NONE) {
            fabric_express_axis = mesh_express_axis;
        }
    }

    // The families are named by the one chip fact that distinguishes them: what the Z port is for.
    // Every cardinal is an ordinary same-mesh edge in all of them, and the shape reads only this
    // router's own capability and the Z role off the set.
    const auto chip_with_z = [](std::optional<EdgeCapability> z_capability) {
        PerDirectionCapabilities caps;
        for (const auto direction :
             {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
            caps.at(direction) = EdgeCapability::INTRAMESH_CARDINAL;
        }
        caps.at(RoutingDirection::Z) = z_capability;
        return caps;
    };

    // Always have MESH routers
    bool intermesh_vc_config_active = intermesh_vc_config_.requires_vc1 || intermesh_vc_config_.requires_vc2 ||
                                      intermesh_vc_config_.requires_host_rdma ||
                                      intermesh_vc_config_.intermesh_vc_disabled;
    possible_shapes.push_back(router_vc_shape(
        topology,
        RoutingDirection::N,
        chip_with_z(std::nullopt),
        fabric_express_axis,
        intermesh_vc_config_active ? &intermesh_vc_config_ : nullptr));

    // A Z-facing intermesh boundary introduces the boundary family (5 VC0 / 4 VC1) and mesh routers
    // on the same chips (4 VC0 / 4 VC1 when non-express); enumerate both. VC1 is required because
    // the boundary shape is defined by its from-boundary VC1 fanout (on VC0 with intermesh_vc_disabled).
    const bool has_intermesh_z_boundary =
        (intermesh_vc_config_.requires_vc1 || intermesh_vc_config_.intermesh_vc_disabled) &&
        fabric_has_intermesh_z_edge(control_plane.get_mesh_graph());
    if (has_intermesh_z_boundary) {
        const auto boundary_chip = chip_with_z(EdgeCapability::INTERMESH);
        possible_shapes.push_back(router_vc_shape(
            topology,
            RoutingDirection::Z,
            boundary_chip,
            fabric_express_axis,  // inert for the boundary family, but this is the fabric's state
            &intermesh_vc_config_));
        // Mesh routers on boundary chips carry the from-Z slot.
        possible_shapes.push_back(router_vc_shape(
            topology,
            RoutingDirection::N,
            boundary_chip,
            fabric_express_axis,
            intermesh_vc_config_active ? &intermesh_vc_config_ : nullptr));
    }

    // An inter-domain router may sit on a Z port (perimeter ports are found after this): VC0 from the worker and every
    // cardinal, VC1 from every cardinal; and its landings are one more VC2 producer for each router beside it.
    if (intermesh_vc_config_.vc2_forwards) {
        RouterVcShape perimeter = possible_shapes.front();
        perimeter.sender_counts[0] = boundary_vc0_sender_count();
        perimeter.sender_counts[1] = intermesh_vc_config_.requires_vc1 ? boundary_vc1_sender_count() : 0;
        perimeter.sender_counts[2] = builder_config::num_sender_channels_vc2_forwarding;
        possible_shapes.push_back(perimeter);
    }

    // Compute max channel counts across all router families in this fabric
    max_sender_channels_per_vc_.fill(0);
    max_receiver_channels_per_vc_.fill(0);

    for (const auto& shape : possible_shapes) {
        for (uint32_t vc = 0; vc < shape.num_vcs; ++vc) {
            max_sender_channels_per_vc_[vc] =
                std::max(max_sender_channels_per_vc_[vc], static_cast<std::size_t>(shape.sender_counts[vc]));
            max_receiver_channels_per_vc_[vc] =
                std::max(max_receiver_channels_per_vc_[vc], static_cast<std::size_t>(shape.receiver_counts[vc]));
        }
    }

    // An inter-domain router that takes a relay (a down link on its side, scenario 1) or a split (an aux router,
    // scenario 3) has one more VC0 sender, its relay sender. This is the fabric's capacity only: each router is laid
    // out from its own channels (the graph's counts), so a router without a relay sender has no slots for one.
    if (fabric_context_.get_rtoptions().get_fabric_inter_domain() &&
        is_2D_topology(fabric_context_.get_fabric_topology())) {
        max_sender_channels_per_vc_[0] =
            std::max(max_sender_channels_per_vc_[0], builder_config::num_sender_channels_2d_vc0_inter_domain);
    }
}

FabricBuilderContext::FabricBuilderContext(const FabricContext& fabric_context) : fabric_context_(fabric_context) {
    // Load channel trimming overrides from profile if specified
    const auto& rtoptions = fabric_context.get_rtoptions();
    TT_FATAL(
        !(rtoptions.has_fabric_trimming_profile() && rtoptions.get_enable_channel_trimming_capture()),
        "TT_METAL_FABRIC_TRIMMING_PROFILE and TT_METAL_ENABLE_CHANNEL_TRIMMING_CAPTURE are mutually exclusive. "
        "Capture mode instruments routers to record usage; import mode applies a previously captured profile to "
        "optimize router construction. Enable only one at a time.");
    TT_FATAL(
        !(rtoptions.has_fabric_trimming_override() && rtoptions.get_enable_channel_trimming_capture()),
        "TT_METAL_FABRIC_TRIMMING_OVERRIDE and TT_METAL_ENABLE_CHANNEL_TRIMMING_CAPTURE are mutually exclusive. "
        "Capture mode instruments routers to record usage; override mode applies forced channel settings. "
        "Enable only one at a time.");
    TT_FATAL(
        !(rtoptions.get_fabric_inter_domain() &&
          (rtoptions.has_fabric_trimming_profile() || rtoptions.has_fabric_trimming_override() ||
           rtoptions.get_enable_channel_trimming_capture())),
        "Channel trimming isn't supported with TT_METAL_FABRIC_INTER_DOMAIN yet: its routers have more sender channels "
        "than the trimming records hold.");
    if (rtoptions.has_fabric_trimming_profile()) {
        // Multi-rank: the profile path may be a directory of per-rank captures; each rank
        // resolves and loads only its own file (override lookups are per-local-router).
        const auto resolved_path = resolve_channel_trimming_profile_path(rtoptions.get_fabric_trimming_profile_path());
        log_info(tt::LogFabric, "Loading channel trimming profile: {}", resolved_path);
        channel_trimming_overrides_ = load_channel_trimming_overrides(resolved_path.string());
    }

    // Load global overrides from override file if specified
    if (rtoptions.has_fabric_trimming_override()) {
        const auto& override_path = rtoptions.get_fabric_trimming_override_path();
        log_info(tt::LogFabric, "Loading channel trimming global overrides: {}", override_path);
        channel_trimming_global_overrides_ = load_channel_trimming_global_overrides(override_path);
    }

    this->intermesh_vc_config_ = this->compute_intermesh_vc_config();

    // Log trimming report after intermesh config is known (VC1 affects expected channel counts)
    if (rtoptions.has_fabric_trimming_profile()) {
        const auto resolved_path = resolve_channel_trimming_profile_path(rtoptions.get_fabric_trimming_profile_path());
        generate_and_log_channel_trimming_report(
            resolved_path.string(), fabric_context.get_fabric_topology(), intermesh_vc_config_.requires_vc1);
    }

    // Compute max channel counts for this fabric instance
    compute_max_channel_counts();

    tensix_config_ = nullptr;

    if (!fabric_context.get_control_plane().fabric_uses_flat_addressing()) {
        router_config_ = create_edm_config();
        for (size_t direction = 0; direction < eth_chan_directions::COUNT; direction++) {
            router_with_mux_config_[direction] =
                create_edm_config(FabricTensixConfig::MUX, static_cast<eth_chan_directions>(direction));
        }

        // Populate immutable per-mesh assignments before concurrent per-device kernel creation reads them.
        const auto& control_plane = fabric_context.get_control_plane();
        for (const auto mesh_id : control_plane.get_local_mesh_id_bindings()) {
            stream_assignments_.emplace(mesh_id, compute_stream_assignment(mesh_id));
        }
    }

    // Initialize per-device build state
    const auto& cluster = fabric_context.get_cluster();
    num_devices_ = cluster.number_of_user_devices();
    auto num_pcie_devices = cluster.number_of_pci_devices();
    if (num_devices_ != 4 && num_pcie_devices == 4) {
        num_devices_ += num_pcie_devices;
    }
    master_router_chans_.resize(num_devices_, UNINITIALIZED_MASTER_ROUTER_CHAN);
    num_initialized_routers_.resize(num_devices_, UNINITIALIZED_ROUTERS);
    manifest_chips_.resize(num_devices_);
}

std::unique_ptr<FabricEriscDatamoverConfig> FabricBuilderContext::create_edm_config(
    FabricTensixConfig fabric_tensix_config, eth_chan_directions direction) const {
    auto edm_options = FabricEriscDatamoverOptions{
        .fabric_tensix_config = fabric_tensix_config,
        .direction = direction,
        .arch = fabric_context_.get_hal().get_arch(),
        .vc2_forwards = intermesh_vc_config_.vc2_forwards,
    };

    // MUX/UDM modes are mutually exclusive with VC2 — zero out VC2 channels
    auto sender_channels = max_sender_channels_per_vc_;
    auto receiver_channels = max_receiver_channels_per_vc_;
    if (fabric_tensix_config == FabricTensixConfig::MUX || fabric_tensix_config == FabricTensixConfig::UDM) {
        sender_channels[2] = 0;
        receiver_channels[2] = 0;
    }

    return std::make_unique<FabricEriscDatamoverConfig>(
        fabric_context_,
        fabric_context_.get_fabric_channel_buffer_size_bytes(),
        fabric_context_.get_fabric_topology(),
        edm_options,
        sender_channels,
        receiver_channels);
}

FabricEriscDatamoverConfig& FabricBuilderContext::get_fabric_router_config(
    FabricTensixConfig fabric_tensix_config, eth_chan_directions direction) const {
    switch (fabric_tensix_config) {
        case FabricTensixConfig::DISABLED:
        case FabricTensixConfig::UDM:
            TT_FATAL(router_config_ != nullptr, "Error, fabric router config is uninitialized");
            return *router_config_;
        case FabricTensixConfig::MUX:
            TT_FATAL(
                router_with_mux_config_[direction] != nullptr,
                "Error, fabric router config with mux extension is uninitialized for direction {}",
                direction);
            return *router_with_mux_config_[direction].get();
        default: TT_FATAL(false, "Error, invalid fabric_tensix_config: {}", fabric_tensix_config);
    }
}

void FabricBuilderContext::set_num_fabric_initialized_routers(ChipId chip_id, size_t num_routers) {
    TT_FATAL(chip_id < num_devices_, "Device ID {} exceeds maximum supported devices {}", chip_id, num_devices_);
    TT_FATAL(
        num_initialized_routers_[chip_id] == UNINITIALIZED_ROUTERS,
        "Error, tried to set num initialized routers again for device {}",
        chip_id);
    num_initialized_routers_[chip_id] = num_routers;
}

uint32_t FabricBuilderContext::get_num_fabric_initialized_routers(ChipId chip_id) const {
    TT_FATAL(chip_id < num_devices_, "Device ID {} exceeds maximum supported devices {}", chip_id, num_devices_);
    TT_FATAL(
        num_initialized_routers_[chip_id] != UNINITIALIZED_ROUTERS,
        "Error, querying num initialized routers for an unknown device {}",
        chip_id);
    return num_initialized_routers_[chip_id];
}

void FabricBuilderContext::set_fabric_master_router_chan(ChipId chip_id, chan_id_t chan_id) {
    TT_FATAL(chip_id < num_devices_, "Device ID {} exceeds maximum supported devices {}", chip_id, num_devices_);
    TT_FATAL(
        master_router_chans_[chip_id] == UNINITIALIZED_MASTER_ROUTER_CHAN,
        "Error, tried to set master router channel again for the same device {}",
        chip_id);
    master_router_chans_[chip_id] = chan_id;
}

chan_id_t FabricBuilderContext::get_fabric_master_router_chan(ChipId chip_id) const {
    TT_FATAL(chip_id < num_devices_, "Device ID {} exceeds maximum supported devices {}", chip_id, num_devices_);
    TT_FATAL(
        master_router_chans_[chip_id] != UNINITIALIZED_MASTER_ROUTER_CHAN,
        "Error, querying master router channel for an unknown device {}",
        chip_id);
    return master_router_chans_[chip_id];
}

void FabricBuilderContext::publish_manifest_chip(ChipId chip_id, manifest::Chip chip) {
    TT_FATAL(chip_id < num_devices_, "Device ID {} exceeds maximum supported devices {}", chip_id, num_devices_);
    TT_FATAL(!manifest_chips_[chip_id].has_value(), "Fabric manifest: chip {} was already published", chip_id);
    TT_FATAL(
        num_initialized_routers_[chip_id] != UNINITIALIZED_ROUTERS &&
            chip.routers.size() == num_initialized_routers_[chip_id],
        "Fabric manifest: chip {} published {} routers, but the builder initialized {}",
        chip_id,
        chip.routers.size(),
        num_initialized_routers_[chip_id]);
    manifest_chips_[chip_id] = std::move(chip);
}

bool FabricBuilderContext::has_manifest_chip(ChipId chip_id) const {
    return chip_id < num_devices_ && manifest_chips_[chip_id].has_value();
}

const manifest::Chip& FabricBuilderContext::get_manifest_chip(ChipId chip_id) const {
    TT_FATAL(has_manifest_chip(chip_id), "Fabric manifest: chip {} was not published", chip_id);
    return *manifest_chips_[chip_id];
}

std::vector<size_t> FabricBuilderContext::get_fabric_router_addresses_to_clear() const {
    std::vector<size_t> addresses_to_clear = {
        router_config_->edm_local_sync_address,
        router_config_->edm_local_tensix_sync_address,
        router_config_->termination_signal_address};

    if (router_config_->multi_txq_enabled()) {
        addresses_to_clear.push_back(router_config_->to_sender_channel_remote_ack_counters_base_addr);
        addresses_to_clear.push_back(router_config_->to_sender_channel_remote_completion_counters_base_addr);
        addresses_to_clear.push_back(router_config_->receiver_channel_remote_ack_counters_base_addr);
        addresses_to_clear.push_back(router_config_->receiver_channel_remote_completion_counters_base_addr);
    }

    return addresses_to_clear;
}

std::pair<uint32_t, uint32_t> FabricBuilderContext::get_fabric_router_sync_address_and_status() const {
    return std::make_pair(router_config_->edm_status_address, EDMStatus::LOCAL_HANDSHAKE_COMPLETE);
}

std::optional<std::pair<uint32_t, EDMStatus>> FabricBuilderContext::get_fabric_router_ready_address_and_signal() const {
    return std::make_pair(router_config_->edm_status_address, EDMStatus::READY_FOR_TRAFFIC);
}

std::pair<uint32_t, uint32_t> FabricBuilderContext::get_fabric_router_termination_address_and_signal() const {
    return std::make_pair(router_config_->termination_signal_address, TerminationSignal::IMMEDIATELY_TERMINATE);
}

FabricTensixDatamoverConfig& FabricBuilderContext::get_tensix_config() const {
    TT_FATAL(tensix_config_ != nullptr, "Error, fabric tensix config is uninitialized");
    return *tensix_config_;
}

void FabricBuilderContext::initialize_tensix_config(const FabricTensixSessionInputs& inputs) {
    TT_FATAL(tensix_config_ == nullptr, "Trying to re-initialize fabric tensix config");

    if (fabric_context_.is_tensix_enabled()) {
        // Now it's safe to call get_active_fabric_eth_channels() because
        // configure_routing_tables_for_fabric_ethernet_channels() has already run
        tensix_config_ = std::make_unique<FabricTensixDatamoverConfig>(fabric_context_, inputs);
    }
}

IntermeshVCConfig FabricBuilderContext::compute_intermesh_vc_config() const {
    const auto& control_plane = fabric_context_.get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();

    auto config = IntermeshVCConfig::disabled();

    // Check if multiple meshes exist — needed for VC1 (intermesh traffic)
    const auto& mesh_ids = mesh_graph.get_mesh_ids();
    constexpr size_t single_mesh_count = 1;
    bool is_multi_mesh = mesh_ids.size() > single_mesh_count;

    if (is_multi_mesh) {
        // Check if intermesh connections exist (use inter_mesh_connectivity which has actual parsed connections)
        const auto& inter_mesh_connectivity = mesh_graph.get_inter_mesh_connectivity();

        // Count total intermesh connections across all meshes
        size_t total_intermesh_connections = 0;
        for (const auto& mesh_connections : inter_mesh_connectivity) {
            for (const auto& chip_connections : mesh_connections) {
                total_intermesh_connections += chip_connections.size();
            }
        }

        if (total_intermesh_connections > 0) {
            // Pass-through (A->B->C) reuses VC1 for in-mesh delivery and for leaving the mesh again, and is
            // not deadlock-free in general. The env var forces it. Inter-domain also selects it when some
            // mesh is more than one hop from another: VC1 then only carries packets toward a cable that
            // sinks into the peer domain's VC2. Two-mesh domains stay on FULL_MESH.
            const bool env_mesh_pass_through = fabric_context_.get_rtoptions().get_enable_fabric_mesh_pass_through();
            const bool inter_domain_spans_meshes = fabric_context_.get_rtoptions().get_fabric_inter_domain() &&
                                                   intermesh_graph_exceeds_one_hop(inter_mesh_connectivity);
            const bool needs_mesh_pass_through = env_mesh_pass_through || inter_domain_spans_meshes;

            config = needs_mesh_pass_through ? IntermeshVCConfig::full_mesh_with_pass_through()
                                             : IntermeshVCConfig::full_mesh();

            if (fabric_context_.get_rtoptions().get_disable_fabric_intermesh_vc() && needs_mesh_pass_through) {
                log_warning(
                    tt::LogFabric, "TT_METAL_FABRIC_DISABLE_INTERMESH_VC is ignored: mesh pass-through needs VC1");
            } else if (fabric_context_.get_rtoptions().get_disable_fabric_intermesh_vc()) {
                config = IntermeshVCConfig::disabled();
                config.mode = IntermeshVCMode::FULL_MESH;
                config.intermesh_vc_disabled = true;
                log_info(
                    tt::LogFabric,
                    "Intermesh VC disabled (TT_METAL_FABRIC_DISABLE_INTERMESH_VC): inter-mesh traffic lands on VC0");
            }
            if (inter_domain_spans_meshes && !env_mesh_pass_through) {
                log_info(
                    tt::LogFabric,
                    "Inter-domain mesh graph spans more than one inter-mesh hop: VC1 pass-through is enabled");
            }
            log_info(
                tt::LogFabric,
                "Intermesh VC mode: {}{}",
                intermesh_vc_mode_name(config.mode),
                config.intermesh_vc_disabled ? " (inter-mesh VC disabled)" : "");
        }
    }

    // VC2 is independent of VC1 — only requires: RT option + Blackhole + no UDM/mux + 2D topology
    // (2D topology check happens in initialize_vc2_mappings, not here)
    if (fabric_context_.get_rtoptions().get_enable_fabric_vc2() ||
        fabric_context_.get_rtoptions().get_fabric_inter_domain()) {
        auto arch = fabric_context_.get_hal().get_arch();
        auto tensix_config = fabric_context_.get_fabric_tensix_config();
        bool is_blackhole = (arch == tt::ARCH::BLACKHOLE);
        bool is_udm_mode = (tensix_config == FabricTensixConfig::UDM);
        bool is_mux_extension = (tensix_config == FabricTensixConfig::MUX);
        config.requires_vc2 = is_blackhole && !is_udm_mode && !is_mux_extension;
    }
    if (fabric_context_.get_rtoptions().get_fabric_inter_domain()) {
        TT_FATAL(config.requires_vc2, "inter-domain fabric needs VC2: Blackhole, no UDM or mux");
        config.vc2_forwards = true;
    }

    if (fabric_context_.get_rtoptions().get_enable_fabric_host_rdma()) {
        TT_FATAL(
            fabric_context_.get_hal().get_arch() == tt::ARCH::BLACKHOLE,
            "TT_METAL_ENABLE_FABRIC_HOST_RDMA is supported on Blackhole only");
        TT_FATAL(
            fabric_context_.is_2D_routing_enabled(),
            "TT_METAL_ENABLE_FABRIC_HOST_RDMA is supported on 2D fabrics only");
        TT_FATAL(
            !fabric_context_.get_rtoptions().get_fabric_graph_builder(),
            "TT_METAL_ENABLE_FABRIC_HOST_RDMA is not supported with TT_METAL_FABRIC_GRAPH_BUILDER");
        const auto tensix_config = fabric_context_.get_fabric_tensix_config();
        TT_FATAL(
            tensix_config == FabricTensixConfig::DISABLED,
            "TT_METAL_ENABLE_FABRIC_HOST_RDMA is not supported with the Tensix {} extension",
            tensix_config == FabricTensixConfig::UDM ? "UDM" : "mux");
        config.requires_host_rdma = true;
    }

    // The fabric router runs neither Tensix extension (mux, UDM) with an inter-mesh VC.
    const auto tensix_config = fabric_context_.get_fabric_tensix_config();
    TT_FATAL(
        !config.requires_vc1 || tensix_config == FabricTensixConfig::DISABLED,
        "The fabric router does not support the Tensix {} extension on a multi-mesh fabric with an inter-mesh VC (VC1)",
        tensix_config == FabricTensixConfig::UDM ? "UDM" : "mux");

    return config;
}

}  // namespace tt::tt_fabric
