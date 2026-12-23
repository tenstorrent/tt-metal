// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// What the fabric graph tests share: graphs lowered from real mesh graph descriptors (no devices, no mock cluster), and
// what is built from them.

#pragma once

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <array>
#include <cstring>
#include <sstream>
#include <string>
#include <tuple>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <internal/fabric/inter_domain.hpp>
#include "tt_metal/fabric/axis_route_topology.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/graph/channel_allocator.hpp"
#include "tt_metal/fabric/graph/channel_graph_lowering.hpp"
#include "tt_metal/fabric/graph/channel_inventory.hpp"
#include "tt_metal/fabric/graph/channel_layout.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include <hostdevcommon/fabric_inter_domain_peer.h>
#include "tt_metal/fabric/graph/channel_placement.hpp"
#include "tt_metal/fabric/graph/channel_targets.hpp"
#include "tt_metal/fabric/graph/fabric_graph_inputs.hpp"
#include "tt_metal/fabric/graph/fabric_wiring_rules.hpp"
#include "tt_metal/fabric/graph/logical_graph_lowering.hpp"
#include "tt_metal/fabric/graph/logical_graph_validation.hpp"
#include "tt_metal/fabric/graph/physical_graph_lowering.hpp"
#include "tt_metal/fabric/graph/ring_lowering.hpp"

namespace tt::tt_fabric::graph {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

inline std::filesystem::path metal_path(const std::string& rel) {
    const char* home = std::getenv("TT_METAL_HOME");
    EXPECT_NE(home, nullptr) << "TT_METAL_HOME must point at the tt-metal checkout";
    return std::filesystem::path(home ? home : ".") / rel;
}

inline std::filesystem::path metal_mgd(const std::string& name) {
    return metal_path("tt_metal/fabric/mesh_graph_descriptors/" + name);
}

const PortDirection kE{RoutingDirection::E};
const PortDirection kS{RoutingDirection::S};

// packet comes in on `ingress` and leaves on `egress`
struct Transit {
    PortDirection ingress;
    PortDirection egress;
    auto operator<=>(const Transit&) const = default;
};

// Next direction a packet at `at` takes toward `dst`. On device: ControlPlane::get_forwarding_direction.
class RouteOracle {
public:
    virtual ~RouteOracle() = default;
    virtual std::optional<PortDirection> next_hop(const FabricNodeId& at, const FabricNodeId& dst) const = 0;
};

// `rules` minus the VC0 transits between cardinals no route takes.
class NarrowedRules : public WiringRules {
public:
    NarrowedRules(std::unique_ptr<WiringRules> base, std::set<Transit> used) :
        base_(std::move(base)), used_(std::move(used)) {}

    std::vector<Vc> vcs() const override { return base_->vcs(); }
    bool carries(const Port& port, uint32_t vc) const override { return base_->carries(port, vc); }
    bool has_worker(const Port& port, uint32_t vc) const override { return base_->has_worker(port, vc); }
    bool folds_corners(MeshId mesh) const override { return base_->folds_corners(mesh); }
    bool wires(const Port& in, const Port& out, uint32_t vc) const override {
        const bool cardinals =
            in.capability == EdgeCapability::INTRAMESH_CARDINAL && out.capability == EdgeCapability::INTRAMESH_CARDINAL;
        return base_->wires(in, out, vc) &&
               (vc != 0 || !cardinals || used_.contains(Transit{.ingress = in.direction, .egress = out.direction}));
    }

private:
    std::unique_ptr<WiringRules> base_;
    std::set<Transit> used_;
};

inline std::set<Transit> transits_from_routes(const std::vector<Port>& ports, const RouteOracle& oracle) {
    std::map<std::pair<FabricNodeId, PortDirection>, FabricNodeId> link;
    std::map<MeshId, std::set<FabricNodeId>> nodes;
    for (const auto& p : ports) {
        if (p.capability != EdgeCapability::INTRAMESH_CARDINAL) {
            continue;
        }
        nodes[p.node.mesh_id].insert(p.node);
        if (p.plane == 0) {
            link.emplace(std::pair{p.node, p.direction}, p.peer);
        }
    }

    std::set<Transit> transits;
    for (const auto& [mesh, members] : nodes) {
        for (const auto& src : members) {
            for (const auto& dst : members) {
                FabricNodeId at = src;
                std::optional<PortDirection> arrived;
                for (size_t hops = 0; at != dst; ++hops) {
                    TT_FATAL(hops <= members.size(), "fabric graph: route {} -> {} does not converge", src, dst);
                    const auto leave = oracle.next_hop(at, dst);
                    TT_FATAL(leave.has_value(), "fabric graph: no next hop at {} toward {}", at, dst);
                    if (arrived) {
                        transits.insert(Transit{.ingress = *arrived, .egress = *leave});
                    }
                    const auto it = link.find({at, *leave});
                    TT_FATAL(it != link.end(), "fabric graph: route leaves {} by a direction with no port", at);
                    at = it->second;
                    arrived = PortDirection{get_opposite_direction(**leave)};
                }
            }
        }
    }
    return transits;
}

inline std::unique_ptr<WiringRules> narrowed_to_routes(std::unique_ptr<WiringRules> rules, std::set<Transit> used) {
    return std::make_unique<NarrowedRules>(std::move(rules), std::move(used));
}

// Test fixture only: dimension-order routing (dim 0 before dim 1, the shorter way round a wrapped
// axis), the rule RoutingTableGenerator applies. Product code takes routes from the control plane.
class DimensionOrderOracle : public RouteOracle {
public:
    DimensionOrderOracle(const MeshGraph& mesh_graph, const std::vector<Port>& ports) : mesh_graph_(mesh_graph) {
        for (const auto& p : ports) {
            directions_[p.node].insert(p.direction);
        }
    }

    std::optional<PortDirection> next_hop(const FabricNodeId& at, const FabricNodeId& dst) const override {
        const auto a = mesh_graph_.chip_to_coordinate(at.mesh_id, at.chip_id);
        const auto d = mesh_graph_.chip_to_coordinate(dst.mesh_id, dst.chip_id);
        const auto shape = mesh_graph_.get_mesh_shape(at.mesh_id);
        for (uint32_t axis = 0; axis < 2; ++axis) {
            if (a[axis] == d[axis]) {
                continue;
            }
            const PortDirection up = axis == 0 ? kS : kE;  // increasing coordinate
            const PortDirection down{get_opposite_direction(*up)};
            const int n = static_cast<int>(shape[axis]);
            const int fwd = (static_cast<int>(d[axis]) - static_cast<int>(a[axis]) + n) % n;
            const auto edge = mesh_graph_.coordinate_to_chip(
                at.mesh_id, axis == 0 ? MeshCoordinate(0, a[1]) : MeshCoordinate(a[0], 0));
            const bool wraps = directions_.at(FabricNodeId(at.mesh_id, edge)).contains(down);
            if (!wraps) {
                return d[axis] > a[axis] ? up : down;
            }
            return fwd <= n - fwd ? up : down;
        }
        return std::nullopt;
    }

private:
    const MeshGraph& mesh_graph_;
    std::map<FabricNodeId, std::set<PortDirection>> directions_;
};

struct Lowered {
    std::vector<Port> ports;
    LogicalGraph graph;
    std::shared_ptr<WiringRules> rules;
};

inline uint32_t planes(const std::vector<Port>& ports) {
    uint32_t n = 0;
    for (const auto& p : ports) {
        n = std::max(n, p.plane + 1);
    }
    return n;
}

// MeshGraph puts an express chord on plane 0 only. Put it on the first `n`, as with_live_planes does on a Galaxy cabled
// for express.
inline std::vector<Port> with_chord_planes(std::vector<Port> ports, uint32_t n) {
    const size_t declared = ports.size();
    for (size_t i = 0; i < declared; ++i) {
        if (ports[i].capability != EdgeCapability::INTRAMESH_EXPRESS) {
            continue;
        }
        for (uint32_t plane = 1; plane < n; ++plane) {
            Port copy = ports[i];
            copy.plane = plane;
            ports.push_back(copy);
        }
    }
    std::sort(ports.begin(), ports.end(), [](const Port& a, const Port& b) {
        return std::tie(a.node, a.direction, a.plane) < std::tie(b.node, b.direction, b.plane);
    });
    return ports;
}

// The mesh graph's axis layouts, as RoutingTableGenerator derives them for ControlPlane::axis_topology.
inline AxisTopology axis_topology_of(const MeshGraph& mesh_graph) {
    auto topologies = std::make_shared<std::map<std::pair<MeshId, int>, AxisRouteTopology>>();
    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        for (const int axis : {0, 1}) {
            topologies->emplace(std::pair{mesh, axis}, derive_axis_topology(mesh_graph, mesh, axis));
        }
    }
    return [topologies](MeshId mesh, int axis) { return &topologies->at({mesh, axis}); };
}

inline Lowered lower_mesh_graph(const MeshGraph& mesh_graph, const WiringOptions& options, bool narrow = false) {
    auto ports = ports_from_mesh_graph(mesh_graph, options.express_axis);
    ports = with_chord_planes(ports, planes(ports));
    std::shared_ptr<WiringRules> rules = stock_wiring_rules(ports, options);
    if (narrow) {
        rules = narrowed_to_routes(
            stock_wiring_rules(ports, options), transits_from_routes(ports, DimensionOrderOracle(mesh_graph, ports)));
    }
    auto graph = lower_to_logical(ports, *rules);
    validate(graph, *rules, ValidationLimits{});
    add_rings(graph, mesh_graph, axis_topology_of(mesh_graph));
    return Lowered{std::move(ports), std::move(graph), std::move(rules)};
}

inline Lowered lower(
    const std::filesystem::path& mgd,
    const WiringOptions& options,
    bool narrow = false,
    tt::tt_metal::ClusterType cluster = tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
    MeshGraph mesh_graph(cluster, mgd.string());
    return lower_mesh_graph(mesh_graph, options, narrow);
}

const WiringOptions k2D{.topology = Topology::Mesh};
const WiringOptions k1D{.topology = Topology::Linear};
const WiringOptions kInterMesh{.topology = Topology::Mesh, .vc_config = IntermeshVCConfig::full_mesh()};

inline std::filesystem::path express_mgd(const std::string& name) {
    return metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/" + name + "_mesh_graph_descriptor.textproto");
}

inline MeshGraph express_mesh_graph(const std::string& name) {
    return MeshGraph(tt::tt_metal::ClusterType::BLACKHOLE_GALAXY, express_mgd(name).string());
}

inline IntermeshVCConfig vc2_only() {
    auto config = IntermeshVCConfig::disabled();
    config.requires_vc2 = true;
    return config;
}

inline std::set<std::string> forwarding(const LogicalGraph& g, const std::string& router, uint32_t vc = 0) {
    std::set<std::string> names;
    for (ChannelIndex c : g.channels_of(*g.find_router(router), ChannelKind::Sender)) {
        if (!g.channels[c].injection && g.channels[c].vc == vc) {
            names.insert(channel_name(g.channels[c]));
        }
    }
    return names;
}

using Names = std::set<std::string>;

// ---------------------------------------------------------------- inter-mesh

// Two 2x4 meshes stacked: mesh 0's south edge (chips 4..7) to mesh 1's north edge (chips 0..3),
// two ports per chip. `dir` is the port direction both ends use: S/N (borrowed) or Z.
inline MeshGraph dual_2x4(bool z) {
    MeshGraph mesh_graph(
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY,
        metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/bh_galaxy_dual_2x4_intermesh.textproto").string());
    AnnotatedIntermeshConnections connections;
    for (uint32_t k = 0; k < 8; ++k) {
        // Z ports are numbered per chip from chip 0 (2 per chip): mesh 0 chips 4..7 = Z 8..15.
        const port_id_t src = z ? port_id_t{RoutingDirection::Z, 8 + k} : port_id_t{RoutingDirection::S, k};
        const port_id_t dst = z ? port_id_t{RoutingDirection::Z, k} : port_id_t{RoutingDirection::N, k};
        connections.emplace_back(std::pair{MeshId{0}, src}, std::pair{MeshId{1}, dst}, k);
        connections.emplace_back(std::pair{MeshId{1}, dst}, std::pair{MeshId{0}, src}, k);
    }
    mesh_graph.load_intermesh_connections(connections);
    return mesh_graph;
}

const VcPredicate kProtectedVcs = [](uint32_t vc) { return vc <= 1; };

// Every chip's protected-ring queries, as the control plane answers them. `mesh_graph` must outlive it.
inline RingQueries ring_queries_of(const MeshGraph& mesh_graph, ExpressAxis axis) {
    const int express_dim = axis == ExpressAxis::Y ? 0 : 1;
    return [&mesh_graph, express_dim, axis_topology = axis_topology_of(mesh_graph)](const FabricNodeId& node) {
        const auto* other = axis_topology(node.mesh_id, 1 - express_dim);
        const ExpressMeshRings rings(
            mesh_graph, node.mesh_id, axis_topology(node.mesh_id, express_dim), other->wraps ? other : nullptr);
        return make_protected_ring_queries(rings, node.chip_id);
    };
}

// ---------------------------------------------------------------- inter-domain perimeter

inline UnusedLink unused(uint32_t chip, chan_id_t chan, uint64_t peer, bool in_domain = false, bool trained = true) {
    return UnusedLink{
        .node = FabricNodeId(MeshId{0}, chip),
        .chan = chan,
        .peer_asic = peer,
        .peer_in_domain = in_domain,
        .trained = trained};
}

const auto kGalaxy = tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;

// ---------------------------------------------------------------- inter-domain lowering

const auto kP300 = tt::tt_metal::ClusterType::P300;

struct PerimeterSetup {
    std::vector<Port> ports;
    WiringOptions options;
};

// with_vc1: the fabric also carries VC1 (a domain of several meshes). domain_planes: the domain routes on its first
// planes only (fewer routing planes than its chips have links). down_past_chip_planes: keep down links on planes the
// chip doesn't route on, as on a chip routing more planes than this model's two (relay chains need one). host_rdma:
// the routers get the host_rdma channel.
inline PerimeterSetup perimeter_setup_on(
    tt::tt_metal::ClusterType cluster,
    const std::string& descriptor,
    const std::vector<UnusedLink>& links,
    bool with_vc1 = false,
    uint32_t domain_planes = std::numeric_limits<uint32_t>::max(),
    bool down_past_chip_planes = false,
    bool host_rdma = false) {
    MeshGraph mesh_graph(cluster, metal_mgd(descriptor).string());
    auto ports = ports_from_mesh_graph(mesh_graph, {});
    std::erase_if(ports, [&](const Port& p) { return p.plane >= domain_planes; });
    const auto open = ports_from_perimeter(
        perimeter_ports(links, ports, mesh_graph, Topology::Mesh), down_past_chip_planes ? std::vector<Port>{} : ports);
    ports.insert(ports.end(), open.begin(), open.end());
    auto vc_config = vc2_only();
    vc_config.vc2_forwards = true;
    vc_config.requires_vc1 = with_vc1;
    vc_config.requires_host_rdma = host_rdma;
    WiringOptions options{
        .topology = Topology::Mesh,
        .vc_config = vc_config,
        .vc2_directions = vc2_directions(ports, make_inter_domain_mesh(mesh_graph))};
    return PerimeterSetup{std::move(ports), std::move(options)};
}

inline Lowered lower_with_perimeter_on(
    tt::tt_metal::ClusterType cluster,
    const std::string& descriptor,
    const std::vector<UnusedLink>& links,
    bool with_vc1 = false,
    uint32_t domain_planes = std::numeric_limits<uint32_t>::max(),
    bool down_past_chip_planes = false,
    bool host_rdma = false) {
    auto [ports, options] =
        perimeter_setup_on(cluster, descriptor, links, with_vc1, domain_planes, down_past_chip_planes, host_rdma);
    std::shared_ptr<WiringRules> rules = stock_wiring_rules(ports, options);
    auto graph = lower_to_logical(ports, *rules);
    validate(graph, *rules, ValidationLimits{});
    return Lowered{std::move(ports), std::move(graph), std::move(rules)};
}

inline Lowered lower_with_perimeter(
    const std::vector<UnusedLink>& links,
    bool with_vc1 = false,
    uint32_t domain_planes = std::numeric_limits<uint32_t>::max(),
    bool down_past_chip_planes = false,
    bool host_rdma = false) {
    return lower_with_perimeter_on(
        kP300,
        "p300_mesh_graph_descriptor.textproto",
        links,
        with_vc1,
        domain_planes,
        down_past_chip_planes,
        host_rdma);
}

// ---------------------------------------------------------------- routing plane mismatch, scenario 1 (#65596)
// More planes in the domain than live links to the peer domain: the down link's router stays and relays.

inline UnusedLink down(uint32_t chip, chan_id_t chan, uint64_t peer) {
    return unused(chip, chan, peer, /*in_domain=*/false, /*trained=*/false);
}

// chip 0's N side: one link per channel from 8, down where `up` is false
inline std::vector<UnusedLink> chip0_north(const std::vector<bool>& up) {
    std::vector<UnusedLink> links;
    for (size_t i = 0; i < up.size(); ++i) {
        const auto chan = static_cast<chan_id_t>(8 + i);
        links.push_back(up[i] ? unused(0, chan, 7) : down(0, chan, 7));
    }
    return links;
}

// Whether some validation problem mentions `text`
inline bool mentions(const std::vector<std::string>& problems, std::string_view text) {
    return std::any_of(
        problems.begin(), problems.end(), [&](const std::string& p) { return p.find(text) != std::string::npos; });
}

// ---------------------------------------------------------------- channel inventory

inline InventoryOptions inventory_options(const WiringOptions& w) {
    return InventoryOptions{.vc2_forwards = w.vc_config.vc2_forwards};
}

inline ChannelKey key_named(const ChannelInventory& inv, const std::string& name) {
    for (const auto& f : inv.channels) {
        if (to_string(f.key) == name) {
            return f.key;
        }
    }
    ADD_FAILURE() << "no channel " << name;
    return ChannelKey{};
}

// A perimeter graph's wiring options (lower_with_perimeter_on's), for the inventory
inline WiringOptions perimeter_options_on(
    tt::tt_metal::ClusterType cluster, const std::string& descriptor, const std::vector<Port>& ports, bool with_vc1) {
    MeshGraph mesh_graph(cluster, metal_mgd(descriptor).string());
    auto vc_config = vc2_only();
    vc_config.vc2_forwards = true;
    vc_config.requires_vc1 = with_vc1;
    return WiringOptions{
        .topology = Topology::Mesh,
        .vc_config = vc_config,
        .vc2_directions = vc2_directions(ports, make_inter_domain_mesh(mesh_graph))};
}

inline WiringOptions perimeter_options(const std::vector<Port>& ports, bool with_vc1) {
    return perimeter_options_on(kP300, "p300_mesh_graph_descriptor.textproto", ports, with_vc1);
}

// ---------------------------------------------------------------- full-rate targets

const RouterKey kSomeRouter{FabricNodeId(MeshId{0}, 5), PortDirection{RoutingDirection::E}, 0};

constexpr TargetConditions kMeshTargets{.max_payload_bytes = 4352, .is_2d = true};

constexpr TargetConditions targets_for(bool is_2d) { return {.max_payload_bytes = 4352, .is_2d = is_2d}; }

// ---------------------------------------------------------------- placement and its validator

inline RouterBudget budget_of(uint32_t slot_bytes, uint32_t slots, uint32_t base = 0x20000) {
    return RouterBudget{.buffer_base = base, .buffer_end = base + slots * slot_bytes, .slot_bytes = slot_bytes};
}

const RouterBudget kSmallBudget = budget_of(4352, 81);

inline std::map<RouterKey, RouterLayout> place_all(
    const ChannelInventory& inv, const RouterBudget& budget = kSmallBudget, bool is_2d = true) {
    std::map<RouterKey, RouterLayout> out;
    for (const auto& [router, a] : allocate_routers(inv, targets_for(is_2d), budget.slots())) {
        out.emplace(router, place(a, inv, budget));
    }
    return out;
}

inline const PlacedChannel* placed(const RouterLayout& layout, const std::string& name) {
    for (const auto& p : layout.channels) {
        if (to_string(p.key) == name) {
            return &p;
        }
    }
    return nullptr;
}

const RouterKey kRelayOwner{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 0};

inline WiringOptions routed(WiringOptions options) {
    options.only_turns_routes_take = true;
    return options;
}

}  // namespace tt::tt_fabric::graph
