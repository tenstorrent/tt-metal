// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "graph_fabric_build_session.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <tt-logger/tt-logger.hpp>
#include "tt_metal/fabric/channel_trimming_io.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>

#include "channel_allocator.hpp"
#include "channel_targets.hpp"
#include "channel_inventory.hpp"
#include "channel_layout.hpp"
#include "channel_trimming.hpp"
#include "fabric_graph_inputs.hpp"
#include "fabric_wiring_rules.hpp"
#include "graph_fabric_builder.hpp"
#include "logical_graph_lowering.hpp"
#include "logical_graph_validation.hpp"
#include "physical_graph_lowering.hpp"
#include "ring_lowering.hpp"
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"

namespace tt::tt_fabric::graph {

namespace {

const FabricStaticSizedChannelsAllocator& stock_allocator(const FabricContext& fabric_context) {
    const auto& cfg = fabric_context.get_builder_context().get_fabric_router_config();
    const auto* allocator = dynamic_cast<const FabricStaticSizedChannelsAllocator*>(cfg.channel_allocator.get());
    TT_FATAL(allocator != nullptr, "fabric graph: stock router config has no static-sized channel allocator");
    return *allocator;
}

void throw_if_any(const char* what, const std::vector<std::string>& problems) {
    if (problems.empty()) {
        return;
    }
    std::string all;
    for (const auto& p : problems) {
        all += "\n  " + p;
    }
    TT_THROW("fabric graph: {} {} problem(s):{}", problems.size(), what, all);
}

std::map<MeshId, ExpressAxis> express_axes(const ControlPlane& control_plane) {
    std::map<MeshId, ExpressAxis> axes;
    for (MeshId mesh : control_plane.get_mesh_graph().get_mesh_ids()) {
        if (const ExpressAxis axis = express_axis_of(control_plane, mesh); axis != ExpressAxis::NONE) {
            axes[mesh] = axis;
        }
    }
    return axes;
}

std::set<MeshId> local_meshes(const ControlPlane& control_plane) {
    const auto bound = control_plane.get_local_mesh_id_bindings();
    return {bound.begin(), bound.end()};
}

// The routers this host owns, each sized from the channels its wiring gives it
struct SizedRouters {
    std::map<RouterKey, SizedRouter> routers;
    std::set<ChannelIndex> without_storage;  // their receivers that nothing can reach
};

// Discovers the fabric's channels, then sizes the owned routers' and lays them out.
SizedRouters size_routers(
    const FabricContext& fabric_context,
    const LogicalGraph& logical,
    const WiringOptions& options,
    const std::function<bool(const FabricNodeId&)>& owns,
    const std::function<bool(const LogicalRouter&, uint32_t vc)>& runs_bubble_flow_control) {
    const auto& builder = fabric_context.get_builder_context();
    const auto& cfg = builder.get_fabric_router_config();
    const auto& region = cfg.available_buffer_memory_regions.at(0);
    const auto inventory = build_inventory(
        logical,
        InventoryOptions{
            .vc2_forwards = options.vc_config.vc2_forwards,
            .owns = owns,
            .runs_bubble_flow_control = runs_bubble_flow_control});
    const RouterBudget budget{
        .buffer_base = static_cast<uint32_t>(region.get_start_address()),
        .buffer_end = static_cast<uint32_t>(region.get_start_address() + region.get_size()),
        .slot_bytes = static_cast<uint32_t>(cfg.channel_buffer_size_bytes)};

    SizedRouters sized;
    for (const auto& f : inventory.channels) {
        if (f.owned && !f.needs_storage) {
            sized.without_storage.insert(f.channel);
        }
    }
    const TargetConditions conditions{
        .max_payload_bytes = static_cast<uint32_t>(fabric_context.get_fabric_max_payload_size_bytes()),
        .is_2d = is_2D_topology(fabric_context.get_fabric_topology()),
        .has_rings = is_ring_or_torus(fabric_context.get_fabric_topology())};
    const auto allocated = allocate_routers(inventory, depth_needs(inventory, conditions), budget.slots());
    for (const auto& [router, allocation] : allocated) {
        const auto& registers = builder.get_stream_assignment(router.node.mesh_id);
        sized.routers.emplace(router, lay_out(allocation, inventory.wire, budget, registers));
    }
    log_info(
        tt::LogFabric,
        "fabric graph: {} routers sized per router, {} slots of {} B each; {}; {}",
        sized.routers.size(),
        budget.slots(),
        budget.slot_bytes,
        describe_targets(conditions),
        describe_shortfall(allocated));
    return sized;
}

// Puts the sized routers' senders where their layouts have them, instead of at stock's positions among its spare slots.
void take_sender_positions(ChannelGraph& g, const std::map<RouterKey, SizedRouter>& sized) {
    for (RouterIndex r = 0; r < g.logical.routers.size(); ++r) {
        const auto it = sized.find(router_key(g.logical.routers[r]));
        if (it == sized.end()) {
            continue;
        }
        for (uint32_t vc = 0; vc < g.sender_counts[r].size(); ++vc) {
            g.sender_counts[r][vc] = static_cast<uint32_t>(it->second.layout.senders[vc].size());
        }
        for (ChannelIndex c : g.logical.channels_of(r, ChannelKind::Sender)) {
            g.index_in_vc[c] = it->second.sender_index.at(channel_key(g.logical, c));
        }
    }
    std::erase_if(g.legacy_slots, [&](const LegacySlot& slot) {
        return sized.contains(router_key(g.logical.routers[slot.router]));
    });
}

TrimmingProfile trimming_profile(const FabricContext& fabric_context) {
    const auto& rtoptions = fabric_context.get_rtoptions();
    const auto& builder = fabric_context.get_builder_context();
    TrimmingProfile profile{
        .rows = builder.get_channel_trimming_overrides(), .overrides = builder.get_channel_trimming_global_overrides()};
    if (profile.rows) {
        profile.routers = load_captured_routers(
            resolve_channel_trimming_profile_path(rtoptions.get_fabric_trimming_profile_path()).string());
    }
    return profile;
}

// What the router builders and the capture's export need once the channels have their numbers: each owned router's row
// in its own numbers, and for a capture its senders' names and ids.
void publish_trimming(
    FabricContext& fabric_context,
    const ChannelGraph& g,
    const std::map<RouterIndex, ChannelTrimmingOverrides>& trimming,
    const RowKeyOf& row_key,
    const WiringOptions& options) {
    const bool captures = fabric_context.get_rtoptions().get_enable_channel_trimming_capture();
    if (trimming.empty() && !captures) {
        return;
    }
    RouterTrimmingRows rows;
    CapturedRouterMap captured;
    for (RouterIndex r = 0; r < g.logical.routers.size(); ++r) {
        const auto key = row_key(r);
        if (!key) {
            continue;
        }
        auto router = captured_router(g.logical, r, options);
        const auto senders = g.logical.channels_of(r, ChannelKind::Sender);
        for (size_t i = 0; i < senders.size(); ++i) {
            const uint32_t vc = g.logical.channels[senders[i]].vc;
            router.senders[i].channel =
                std::accumulate(g.sender_counts[r].begin(), g.sender_counts[r].begin() + vc, 0u) +
                g.index_in_vc[senders[i]];
        }
        if (const auto row = trimming.find(r); row != trimming.end()) {
            std::vector<uint32_t> forwarding_vcs;
            for (const auto& e : g.logical.edges) {
                const auto& from = g.logical.channels[e.from];
                if (e.transport == Transport::Noc && from.router == r) {
                    forwarding_vcs.push_back(from.vc);
                }
            }
            rows.emplace(
                *key,
                RouterTrimmingRow{
                    .row = in_own_channels(row->second, router, forwarding_vcs),
                    .vc0_senders = g.sender_counts[r].at(0)});
        }
        captured.emplace(*key, std::move(router));
    }
    auto& builder = fabric_context.get_builder_context();
    builder.set_router_trimming_rows(std::move(rows));
    if (captures) {
        builder.set_captured_routers(std::move(captured));
    }
}

// the graph's link peers are the control plane's, down to the eth channel
void check_link_peers(const PhysicalGraph& graph, const ControlPlane& control_plane) {
    const auto& g = graph.logical;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto peer = g.routers[r].peer;
        const auto live = control_plane.try_get_connected_mesh_chip_chan_ids(g.routers[r].port.node, graph.eth_chans[r]);
        if (!peer || !live) {
            continue;
        }
        TT_FATAL(
            live->first == g.routers[*peer].port.node && live->second == graph.eth_chans[*peer],
            "fabric graph: router {} on eth channel {} links to {} channel {}, the control plane says {} channel {}",
            g.routers[r].id,
            graph.eth_chans[r],
            g.routers[*peer].port.node,
            graph.eth_chans[*peer],
            live->first,
            live->second);
    }
}

// Each inter-domain port's plane ownership, and for an aux router taking a split, the router splitting onto it: the host
// enables a split only once the aux router connects to a peer whose end owns a plane (inter_domain.cpp).
void record_planes_and_splits(FabricContext& fabric_context, const LogicalGraph& g) {
    std::set<std::pair<FabricNodeId, uint32_t>> domain_planes;
    std::set<FabricNodeId> with_domain_routers;
    for (const auto& r : g.routers) {
        if (r.port.capability != EdgeCapability::INTERDOMAIN) {
            domain_planes.emplace(r.port.node, r.port.plane);
            with_domain_routers.insert(r.port.node);
        }
    }
    // (node, direction, aux plane) -> the owner's plane
    std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, uint32_t> split_owner;
    for (const auto& e : g.edges) {
        const auto& from = g.channels[e.from];
        const auto& up = g.routers[from.router].port;
        if (e.transport != Transport::Noc || from.kind != ChannelKind::Sender ||
            up.capability != EdgeCapability::INTERDOMAIN || up.relay_plane) {
            continue;
        }
        const auto& down = g.routers[g.channels[e.to].router].port;
        split_owner[{down.node, *down.direction, down.plane}] = up.plane;
    }
    auto& builder_context = fabric_context.get_builder_context();
    auto ports = builder_context.get_inter_domain_ports();
    std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, chan_id_t> chan_of;
    for (const auto& p : ports) {
        chan_of[{p.node, p.direction, p.plane}] = p.eth_chan;
    }
    for (auto& p : ports) {
        // a chip without domain routers is its whole domain: every landing there delivers
        p.owns_plane = domain_planes.contains({p.node, p.plane}) || !with_domain_routers.contains(p.node);
        if (const auto it = split_owner.find({p.node, p.direction, p.plane}); it != split_owner.end()) {
            p.split_owner_chan = chan_of.at({p.node, p.direction, it->second});
        }
    }
    builder_context.set_inter_domain_ports(std::move(ports));
}

// The fabric's inter-domain perimeter ports (unused links leaving the domain), with the planes
// TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES takes down marked untrained. Where VC2 forwards, the domain's VC2-only
// links are not perimeter.
std::vector<PerimeterPort> fabric_perimeter(const FabricContext& fabric_context, bool vc2_forwards) {
    const auto& rtoptions = fabric_context.get_rtoptions();
    const auto& control_plane = fabric_context.get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    // the mesh graph's ports and, where VC2 forwards, the domain's VC2-only links are not perimeter
    auto taken = ports_from_mesh_graph(mesh_graph, express_axes(control_plane));
    if (vc2_forwards) {
        for (const auto& p : ports_from_domain_links(fabric_context.get_inter_domain_mesh().vc2_links, taken, mesh_graph)) {
            taken.push_back(p.port);
        }
    }
    auto perimeter = perimeter_ports(
        unused_links(
            control_plane,
            fabric_context.get_cluster(),
            rtoptions.has_factory_system_descriptor_path() ? rtoptions.get_factory_system_descriptor_path() : ""),
        taken,
        mesh_graph,
        fabric_context.get_fabric_topology());
    const auto& down_planes = rtoptions.get_fabric_inter_domain_down_planes();
    for (auto& p : perimeter) {
        if (p.link_trained && down_planes.contains(p.plane)) {
            log_warning(
                tt::LogFabric, "fabric graph: perimeter link {} chan {} plane {} taken down", p.node, p.eth_chan, p.plane);
            p.link_trained = false;
        }
    }
    // the links taken down move past the live ones
    number_live_planes_first(perimeter);
    return perimeter;
}

}  // namespace

GraphFabricBuildSession::GraphFabricBuildSession(FabricContext& fabric_context) {
    const auto& rtoptions = fabric_context.get_rtoptions();
    const bool inter_domain = rtoptions.get_fabric_inter_domain();
    if (fabric_context.is_tensix_enabled()) {
        TT_FATAL(!inter_domain, "fabric graph: inter-domain doesn't support tensix fabrics");
        log_info(tt::LogFabric, "fabric graph: tensix fabric, using the stock builder");
        return;
    }
    const Topology topology = fabric_context.get_fabric_topology();
    const auto& control_plane = fabric_context.get_control_plane();
    const auto express_axis = express_axes(control_plane);
    // corners fold only in 1D, which is single-mesh
    std::set<MeshId> wrap_around_meshes;
    if (!is_2D_topology(topology)) {
        for (MeshId mesh : control_plane.get_mesh_graph().get_mesh_ids()) {
            if (fabric_context.is_wrap_around_mesh(mesh)) {
                wrap_around_meshes.insert(mesh);
            }
        }
    }

    // logical: topology and turns
    const auto mgd_ports = ports_from_mesh_graph(control_plane.get_mesh_graph(), express_axis);
    auto ports = with_live_planes(mgd_ports, control_plane);
    std::vector<ChannelPort> domain_ports;
    if (inter_domain) {
        TT_FATAL(
            is_2D_topology(topology),
            "fabric graph: inter-domain needs a 2D fabric, got {}",
            enchantum::to_string(topology));
        const bool vc2_forwards = fabric_context.get_builder_context().get_intermesh_vc_config().vc2_forwards;
        if (vc2_forwards) {
            const auto& domain = fabric_context.get_inter_domain_mesh();
            domain_ports = ports_from_domain_links(domain.vc2_links, mgd_ports, control_plane.get_mesh_graph());
            for (const auto& p : domain_ports) {
                ports.push_back(p.port);
            }
            ports = on_vc2_planes(ports, domain, control_plane.get_domain_routing_plane_count());
        }
        perimeter_ = fabric_perimeter(fabric_context, vc2_forwards);
        const auto down =
            std::count_if(perimeter_.begin(), perimeter_.end(), [](const auto& p) { return !p.link_trained; });
        log_info(
            tt::LogFabric,
            "fabric graph: {} perimeter ports, {} untrained, {} VC2-only ports",
            perimeter_.size(),
            down,
            domain_ports.size());
        // every live perimeter port gets its router: one landing on a plane without routers on its chip is an aux
        // router, which an owning router on the side splits onto (#65598). A down one relays (#65596) where its chip
        // routes its plane (ports_from_perimeter).
        const auto open_ports = ports_from_perimeter(perimeter_, ports);
        std::set<std::tuple<FabricNodeId, RoutingDirection, uint32_t>> routed;
        for (const auto& p : open_ports) {
            // an inter-domain router on Z is its own router family (router_vc_shape), which the express turn rules
            // don't model next to a chord; an express mesh's chord takes the chip's Z, so none is expected there. A Z
            // cable that gets no router (down, with no live link to relay through) builds nothing, so it is fine.
            TT_FATAL(
                *p.direction != RoutingDirection::Z || !express_axis.contains(p.node.mesh_id),
                "fabric graph: perimeter port {} plane {} is on Z of an express mesh, which inter-domain doesn't "
                "support",
                p.node,
                p.plane);
            routed.emplace(p.node, *p.direction, p.plane);
        }
        ports.insert(ports.end(), open_ports.begin(), open_ports.end());
        std::vector<internal::InterDomainPort> api_ports;
        api_ports.reserve(perimeter_.size());
        for (const auto& p : perimeter_) {
            api_ports.push_back(internal::InterDomainPort{
                .node = p.node,
                .eth_chan = p.eth_chan,
                .direction = *p.direction,
                .plane = p.plane,
                .link_trained = p.link_trained,
                .has_router = routed.contains({p.node, *p.direction, p.plane}),
                .peer_asic = p.peer_asic,
                .peer_chan = p.peer_chan});
        }
        fabric_context.get_builder_context().set_inter_domain_ports(std::move(api_ports));
    }
    const bool per_router = fabric_context.sizes_channels_per_router();
    log_info(
        tt::LogFabric,
        "fabric graph: channels sized {}",
        per_router ? "per router" : "by the stock allocator (not Blackhole)");
    WiringOptions options{
        .topology = topology,
        .vc_config = fabric_context.get_builder_context().get_intermesh_vc_config(),
        .express_axis = express_axis,
        .wrap_around_meshes = wrap_around_meshes,
        .only_turns_routes_take = per_router,
        .ring_queries = [&control_plane](const FabricNodeId& node) {
            return make_protected_ring_queries(control_plane, node);
        }};
    if (options.vc_config.vc2_forwards) {
        const auto& domain = fabric_context.get_inter_domain_mesh();
        check_vc2_planes(ports, domain, control_plane.get_domain_routing_plane_count());
        options.vc2_directions = vc2_directions(ports, domain);
        for (const auto& [node, chip] : domain.domain_chip) {
            log_info(tt::LogFabric, "fabric graph: VC2 domain chip {} is {}", chip, node);
        }
        for (const auto& p : domain_ports) {
            log_info(
                tt::LogFabric,
                "fabric graph: VC2-only {} {} plane {} chan {} to {}",
                p.port.node,
                enchantum::to_string(*p.port.direction),
                p.port.plane,
                p.eth_chan,
                p.port.peer);
        }
    }
    const auto rules = stock_wiring_rules(ports, options);
    auto logical = lower_to_logical(ports, *rules);
    validate(logical, *rules, ValidationLimits{});
    add_rings(logical, control_plane.get_mesh_graph(), [&control_plane](MeshId mesh, int axis) {
        return control_plane.axis_topology(mesh, axis);
    });
    if (inter_domain) {
        record_planes_and_splits(fabric_context, logical);
    }
    // where the builder runs bubble flow control: deadlock avoidance on the router's port, on the VCs that use it
    const auto runs_deadlock_avoidance = [&](const LogicalRouter& router) {
        const auto& port = router.port;
        return fabric_context.router_needs_deadlock_avoidance(
            control_plane,
            port.node,
            control_plane.routing_direction_to_eth_direction(*port.direction),
            port.capability);
    };
    std::map<std::pair<FabricNodeId, RoutingDirection>, std::vector<chan_id_t>> perimeter_chans;
    for (const auto& p : perimeter_) {
        perimeter_chans[{p.node, *p.direction}].push_back(p.eth_chan);
    }
    for (const auto& p : domain_ports) {
        perimeter_chans[{p.port.node, *p.port.direction}].push_back(p.eth_chan);
    }
    const auto live_eth_chans = [&](const FabricNodeId& node, RoutingDirection d) {
        const auto it = perimeter_chans.find({node, d});
        return it != perimeter_chans.end() ? it->second
                                           : control_plane.get_active_fabric_eth_routing_planes_in_direction(node, d);
    };
    // this host's chips: its meshes, and of a mesh split across hosts only the chips of its host rank
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto host_rank = control_plane.get_local_host_rank_id_binding();
    const auto owns = [local = local_meshes(control_plane), &mesh_graph, host_rank](const FabricNodeId& node) {
        if (!local.contains(node.mesh_id)) {
            return false;
        }
        const auto rank = mesh_graph.get_host_rank_for_chip(node.mesh_id, node.chip_id);
        return !rank.has_value() || *rank == host_rank;
    };

    // trim: the senders a workload's profile shows unused
    const auto eth_chans = bind_eth_channels(logical, live_eth_chans);
    std::vector<std::optional<uint64_t>> row_keys(logical.routers.size());
    for (RouterIndex r = 0; r < logical.routers.size(); ++r) {
        if (const auto& node = logical.routers[r].port.node; owns(node)) {
            row_keys[r] = make_override_key(control_plane.get_physical_chip_id_from_fabric_node_id(node), eth_chans[r]);
        }
    }
    const auto row_key = [&row_keys](RouterIndex r) { return row_keys.at(r); };
    std::map<RouterIndex, ChannelTrimmingOverrides> trimming;
    if (const auto profile = per_router ? trimming_profile(fabric_context) : TrimmingProfile{};
        profile.rows.has_value() || profile.overrides.has_any_override()) {
        trimming = trimming_rows(logical, profile, row_key, options);
        const auto trimmed = trim(logical, trimming, options);
        log_info(
            tt::LogFabric,
            "fabric graph: trimmed {} channels the profile shows unused, on {} routers with a row; traffic that needs "
            "one stalls",
            trimmed.size(),
            trimming.size());
        log_debug(tt::LogFabric, "fabric graph: trimmed {}", fmt::join(trimmed, ", "));
    }

    SizedRouters sized;
    if (per_router) {
        sized = size_routers(fabric_context, logical, options, owns, [&](const LogicalRouter& router, uint32_t vc) {
            return builder_config::bubble_flow_control_enabled_on_vc(vc, topology) && runs_deadlock_avoidance(router);
        });
    }

    // channel graph: each router's slots, and which senders enter a protected ring
    auto channels = lower_to_channels(std::move(logical), topology);
    legacy_stock_sender_counts(channels, options);  // for the routers that keep stock's sizes
    take_sender_positions(channels, sized.routers);
    mark_ring_entries(channels, options);
    const auto deadlock_avoidance = [&](RouterIndex r) { return runs_deadlock_avoidance(channels.logical.routers[r]); };
    const auto runs_bubble_flow_control = [&](RouterIndex r, uint32_t vc) {
        return deadlock_avoidance(r) && builder_config::bubble_flow_control_enabled_on_vc(vc, topology);
    };
    // first-level ACKs run exactly where bubble flow control does (ENABLE_FIRST_LEVEL_ACK_VC0 / _VC1)
    mark_first_level_acks(channels.logical, runs_bubble_flow_control);
    const auto vc_runs_bubble_flow_control = [&](uint32_t vc) {
        return builder_config::bubble_flow_control_enabled_on_vc(vc, topology);
    };
    throw_if_any(
        "first-level ACK",
        first_level_ack_problems(
            channels.logical, channels.enters_ring, runs_bubble_flow_control, vc_runs_bubble_flow_control));
    throw_if_any(
        "bubble flow control",
        bubble_flow_control_problems(channels.logical, channels.enters_ring, vc_runs_bubble_flow_control));

    if (per_router) {
        publish_trimming(fabric_context, channels, trimming, row_key, options);
    }

    // physical: addresses from each router's own layout, else from the stock allocator; then the legacy link pairings
    const auto& reference = stock_allocator(fabric_context);
    // only this host's meshes: the reference is sized for them, and other hosts' receivers come from the exchange
    graph_ = lower_to_physical(
        std::move(channels),
        [&](const LogicalRouter& router, const auto& sender_counts) {
            if (const auto own = sized.routers.find(router_key(router)); own != sized.routers.end()) {
                return own->second.layout;
            }
            auto layout = FabricStaticSizedChannelsAllocator(reference, sender_counts).get_layout();
            assign_registers_by_position(
                layout, fabric_context.get_builder_context().get_stream_assignment(router.port.node.mesh_id));
            return layout;
        },
        [local = local_meshes(control_plane)](const FabricNodeId& node) { return local.contains(node.mesh_id); },
        sized.without_storage);
    throw_if_any(
        "channel buffer",
        buffer_overlaps(
            *graph_, fabric_context.get_builder_context().get_fabric_router_config().channel_buffer_size_bytes));
    graph_->eth_chans = eth_chans;
    check_link_peers(*graph_, control_plane);
    graph_->links = legacy_link_pairings(graph_->logical, topology, wrap_around_meshes);
    graph_->handshake_masters = legacy_handshake_masters(graph_->logical, graph_->eth_chans);

    log_info(
        tt::LogFabric,
        "fabric graph: {} routers, {} channels, {} edges, {} rings, {} VCs, {} link pairings",
        graph_->logical.routers.size(),
        graph_->logical.channels.size(),
        graph_->logical.edges.size(),
        graph_->logical.rings.size(),
        graph_->logical.vcs.size(),
        graph_->links.size());
}

std::unique_ptr<FabricBuilder> GraphFabricBuildSession::make_device_builder(
    tt::tt_metal::IDevice* device,
    tt::tt_metal::Program& program,
    FabricContext& fabric_context,
    CoreType dispatch_core_type) const {
    if (!graph_) {
        return std::make_unique<FabricBuilder>(device, program, fabric_context, dispatch_core_type);
    }
    return std::make_unique<GraphFabricBuilder>(device, program, fabric_context, dispatch_core_type, *graph_);
}

}  // namespace tt::tt_fabric::graph
