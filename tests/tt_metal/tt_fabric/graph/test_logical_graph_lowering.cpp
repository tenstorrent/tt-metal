// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Logical and physical lowering from real MGDs (MeshGraph only: no devices, no mock cluster).
// Expectations follow the stock builder's wiring (builder/router_wiring_rules.cpp) and channel
// indexing (builder/fabric_builder_helpers.hpp).

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>

#include "tt_metal/fabric/axis_route_topology.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/graph/channel_graph_lowering.hpp"
#include "tt_metal/fabric/graph/fabric_graph_inputs.hpp"
#include "tt_metal/fabric/graph/fabric_wiring_rules.hpp"
#include "tt_metal/fabric/graph/logical_graph_lowering.hpp"
#include "tt_metal/fabric/graph/logical_graph_validation.hpp"
#include "tt_metal/fabric/graph/physical_graph_lowering.hpp"
#include "tt_metal/fabric/graph/ring_lowering.hpp"

namespace tt::tt_fabric::graph {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

std::filesystem::path metal_path(const std::string& rel) {
    const char* home = std::getenv("TT_METAL_HOME");
    EXPECT_NE(home, nullptr) << "TT_METAL_HOME must point at the tt-metal checkout";
    return std::filesystem::path(home ? home : ".") / rel;
}

std::filesystem::path metal_mgd(const std::string& name) {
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

std::set<Transit> transits_from_routes(const std::vector<Port>& ports, const RouteOracle& oracle) {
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

std::unique_ptr<WiringRules> narrowed_to_routes(std::unique_ptr<WiringRules> rules, std::set<Transit> used) {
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

uint32_t planes(const std::vector<Port>& ports) {
    uint32_t n = 0;
    for (const auto& p : ports) {
        n = std::max(n, p.plane + 1);
    }
    return n;
}

// MeshGraph puts an express chord on plane 0 only. Put it on the first `n`, as with_live_planes does on a Galaxy cabled
// for express.
std::vector<Port> with_chord_planes(std::vector<Port> ports, uint32_t n) {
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
AxisTopology axis_topology_of(const MeshGraph& mesh_graph) {
    auto topologies = std::make_shared<std::map<std::pair<MeshId, int>, AxisRouteTopology>>();
    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        for (const int axis : {0, 1}) {
            topologies->emplace(std::pair{mesh, axis}, derive_axis_topology(mesh_graph, mesh, axis));
        }
    }
    return [topologies](MeshId mesh, int axis) { return &topologies->at({mesh, axis}); };
}

Lowered lower_mesh_graph(const MeshGraph& mesh_graph, const WiringOptions& options, bool narrow = false) {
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

Lowered lower(
    const std::filesystem::path& mgd,
    const WiringOptions& options,
    bool narrow = false,
    tt::tt_metal::ClusterType cluster = tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
    MeshGraph mesh_graph(cluster, mgd.string());
    return lower_mesh_graph(mesh_graph, options, narrow);
}

const WiringOptions k2D{.topology = Topology::Mesh};
const WiringOptions k1D{.topology = Topology::Linear};
// the express descriptors' chords run along Y
const WiringOptions kExpress{.topology = Topology::Torus, .express_axis = {{MeshId{0}, ExpressAxis::Y}}};
const WiringOptions kInterMesh{.topology = Topology::Mesh, .vc_config = IntermeshVCConfig::full_mesh()};

std::filesystem::path express_mgd(const std::string& name) {
    return metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/" + name + "_mesh_graph_descriptor.textproto");
}

MeshGraph express_mesh_graph(const std::string& name) {
    return MeshGraph(tt::tt_metal::ClusterType::BLACKHOLE_GALAXY, express_mgd(name).string());
}

IntermeshVCConfig vc2_only() {
    auto config = IntermeshVCConfig::disabled();
    config.requires_vc2 = true;
    return config;
}

std::set<std::string> forwarding(const LogicalGraph& g, const std::string& router, uint32_t vc = 0) {
    std::set<std::string> names;
    for (ChannelIndex c : g.channels_of(*g.find_router(router), ChannelKind::Sender)) {
        if (!g.channels[c].injection && g.channels[c].vc == vc) {
            names.insert(channel_name(g.channels[c]));
        }
    }
    return names;
}

using Names = std::set<std::string>;

// ---------------------------------------------------------------- logical, stock wiring

TEST(FabricGraphLowering, Galaxy8x4Mesh2DStockWiring) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const uint32_t p = planes(ports);
    EXPECT_EQ(g.routers.size(), (8 * 3 + 7 * 4) * 2 * p);  // 8*3 + 7*4 links, two ends, per plane
    EXPECT_EQ(g.vcs.size(), 1u);                           // single mesh: no VC1
    EXPECT_TRUE(g.rings.empty());
    // Stock 2D wiring is producer-blind: every other cardinal on the chip feeds this router.
    EXPECT_EQ(forwarding(g, "m0.c0.E.p0"), (Names{"S"}));  // corner chip 0: ports E, S
    EXPECT_EQ(forwarding(g, "m0.c0.S.p0"), (Names{"E"}));
    EXPECT_EQ(forwarding(g, "m0.c5.E.p0"), (Names{"N", "S", "W"}));  // chip 5 = (1, 1)
    EXPECT_EQ(forwarding(g, "m0.c5.N.p0"), (Names{"E", "S", "W"}));
}

TEST(FabricGraphLowering, Galaxy8x4TorusXY) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D);
    const uint32_t p = planes(ports);
    EXPECT_EQ(g.routers.size(), 32u * 4 * p);  // every chip has N, E, S and W ports
    EXPECT_EQ(g.rings.size(), 2 * (8u + 4u) * p);  // a ring per row (X) and per column (Y), each way, per plane
    for (const auto& ring : g.rings) {
        const auto direction = *g.routers[ring.members.front()].port.direction;
        const bool x = direction == RoutingDirection::E || direction == RoutingDirection::W;
        EXPECT_EQ(ring.members.size(), x ? 4u : 8u) << ring.id;
        for (const auto member : ring.members) {
            EXPECT_EQ(*g.routers[member].port.direction, direction) << ring.id;  // straight on
        }
    }
}

TEST(FabricGraphLowering, Galaxy8x4Linear1D) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k1D);
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc) {
            EXPECT_EQ(
                g.routers[g.channels[e.to].router].port.direction,
                PortDirection{get_opposite_direction(*g.routers[g.channels[e.from].router].port.direction)});
        }
    }
    EXPECT_EQ(forwarding(g, "m0.c5.E.p0"), (Names{"W"}));
    EXPECT_EQ(forwarding(g, "m0.c5.N.p0"), (Names{"S"}));
    EXPECT_TRUE(forwarding(g, "m0.c0.E.p0").empty());  // corner: no W to go straight through
}

// 1D on a wrap-around mesh: a corner chip turns between its two sides, like stock's pairing; others go straight
TEST(FabricGraphLowering, OneDimensionalFoldsCorners) {
    for (const auto topology : {Topology::Linear, Topology::Ring}) {
        const auto [ports, g, rules] = lower(
            metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"),
            WiringOptions{.topology = topology, .wrap_around_meshes = {MeshId{0}}});
        EXPECT_EQ(forwarding(g, "m0.c0.E.p0"), (Names{"S"}));
        EXPECT_EQ(forwarding(g, "m0.c0.S.p0"), (Names{"E"}));
        EXPECT_EQ(forwarding(g, "m0.c5.E.p0"), (Names{"W"}));
        EXPECT_TRUE(forwarding(g, "m0.c1.E.p0").count("W"));  // edge chip: 3 sides, straight through
    }
}

// QuietBox 2 (two P300s, 2x2): every chip is a corner, so 1D wires a ring through all four
TEST(FabricGraphLowering, QuietBox1DFoldsEveryChip) {
    const auto [ports, g, rules] = lower(
        metal_mgd("p300_x2_mesh_graph_descriptor.textproto"),
        WiringOptions{.topology = Topology::Linear, .wrap_around_meshes = {MeshId{0}}},
        /*narrow=*/false,
        tt::tt_metal::ClusterType::P300_X2);
    for (const auto& r : g.routers) {
        EXPECT_EQ(forwarding(g, r.id).size(), 1u) << r.id;
    }
    EXPECT_EQ(forwarding(g, "m0.c0.E.p0"), (Names{"S"}));
    EXPECT_EQ(forwarding(g, "m0.c3.N.p0"), (Names{"W"}));
}

TEST(FabricGraphLowering, Galaxy2x16TorusXY) {
    const auto [ports, g, rules] = lower(metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/bh_galaxy_2x16_torus_xy_mesh_graph_descriptor.textproto"), k2D);
    const uint32_t p = planes(ports);
    // X: a 16-chip ring per row, each way. Y: 2 rows is not a genuine torus axis, so no Y ring.
    EXPECT_EQ(g.rings.size(), 2u * 2u * p);
    for (const auto& ring : g.rings) {
        const auto direction = *g.routers[ring.members.front()].port.direction;
        EXPECT_TRUE(direction == RoutingDirection::E || direction == RoutingDirection::W) << ring.id;
        EXPECT_EQ(ring.members.size(), 16u);
    }
    EXPECT_FALSE(g.find_router("m0.c3.N.p0").has_value());
    EXPECT_TRUE(g.find_router("m0.c3.S.p0").has_value());
}

TEST(FabricGraphLowering, IsDeterministic) {
    const auto a = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D).graph;
    const auto b = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D).graph;
    ASSERT_EQ(a.routers.size(), b.routers.size());
    ASSERT_EQ(a.channels.size(), b.channels.size());
    ASSERT_EQ(a.edges.size(), b.edges.size());
    for (size_t i = 0; i < a.routers.size(); ++i) {
        EXPECT_EQ(a.routers[i].id, b.routers[i].id);
    }
    for (size_t i = 0; i < a.edges.size(); ++i) {
        EXPECT_EQ(a.edges[i].from, b.edges[i].from);
        EXPECT_EQ(a.edges[i].to, b.edges[i].to);
    }
}

// ---------------------------------------------------------------- cleanup pass

TEST(FabricGraphNarrowing, DimensionOrderDropsUnusedTransits) {
    const auto [ports, g, rules] =
        lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D, /*narrow=*/true);
    // N/S before E/W: E/W arrivals never turn into N/S.
    EXPECT_EQ(forwarding(g, "m0.c5.E.p0"), (Names{"N", "S", "W"}));
    EXPECT_EQ(forwarding(g, "m0.c5.N.p0"), (Names{"S"}));
    EXPECT_TRUE(forwarding(g, "m0.c0.S.p0").empty());
}

// ---------------------------------------------------------------- validation

TEST(FabricGraphValidation, RejectsUnwiredTransit) {
    auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D, /*narrow=*/true);
    // Chip 5's N router fed from its E router's receiver: an E -> N transit no route takes.
    const auto e5 = *g.find_router("m0.c5.E.p0");
    const auto n5 = *g.find_router("m0.c5.N.p0");
    const auto fwd = g.channels_of(n5, ChannelKind::Sender).back();
    g.edges.push_back(LogicalEdge{.from = *g.receiver(e5, 0), .to = fwd, .transport = Transport::Noc});
    // it also feeds a sender that belongs to another ingress direction
    const auto problems = find_problems(g, *rules, ValidationLimits{});
    ASSERT_EQ(problems.size(), 2u);
    EXPECT_TRUE(std::any_of(problems.begin(), problems.end(), [](const std::string& p) {
        return p.find("don't wire this") != std::string::npos;
    }));
}

TEST(FabricGraphValidation, FirstLevelAcksAgreeOnEachRouter) {
    auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D);
    const std::vector<bool> no_entries(g.channels.size(), false);
    const auto all = [](RouterIndex, uint32_t) { return true; };
    mark_first_level_acks(g, all);
    EXPECT_TRUE(first_level_ack_problems(g, no_entries, all, [](uint32_t) { return true; }).empty());
    // one router without first-level ACKs: its incoming links have them, its outgoing ones don't
    const auto quiet = *g.find_router("m0.c5.E.p0");
    mark_first_level_acks(g, [&](RouterIndex r, uint32_t) { return r != quiet; });
    const auto problems = first_level_ack_problems(g, no_entries, all, [](uint32_t) { return true; });
    ASSERT_FALSE(problems.empty());
    EXPECT_TRUE(std::any_of(problems.begin(), problems.end(), [](const std::string& p) {
        return p.find("a router has one setting per VC") != std::string::npos;
    }));
    // first-level ACKs on a link into another VC's receiver
    mark_first_level_acks(g, all);
    const auto sender = g.channels_of(*g.find_router("m0.c5.W.p0"), ChannelKind::Sender).front();
    for (auto& e : g.edges) {
        if (e.from == sender && e.transport == Transport::Eth) {
            g.channels[e.to].vc = 1;
        }
    }
    const auto vc = first_level_ack_problems(g, no_entries, all, [](uint32_t) { return true; });
    EXPECT_TRUE(std::any_of(vc.begin(), vc.end(), [](const std::string& p) {
        return p.find("first-level ACKs across VCs") != std::string::npos;
    }));
}

TEST(FabricGraphValidation, RingEdgesNeedFirstLevelAcks) {
    const WiringOptions options{.topology = Topology::Torus, .vc_config = IntermeshVCConfig::full_mesh()};
    auto [ports, g, rules] = lower(
        metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
                   "single_galaxy_per_mesh_torus_yx_mesh_graph_descriptor.textproto"),
        options);
    const std::vector<bool> no_entries(g.channels.size(), false);
    const auto on = [](RouterIndex, uint32_t vc) { return vc <= 1; };
    mark_first_level_acks(g, on);
    EXPECT_TRUE(first_level_ack_problems(g, no_entries, on, [](uint32_t vc) { return vc <= 1; }).empty());
    // VC1 closes rings: every VC1 link on them needs first-level ACKs, injection or not
    mark_first_level_acks(g, [](RouterIndex, uint32_t vc) { return vc == 0; });
    const auto problems = first_level_ack_problems(g, no_entries, on, [](uint32_t vc) { return vc <= 1; });
    ASSERT_FALSE(problems.empty());
    EXPECT_NE(problems[0].find("VC1"), std::string::npos) << problems[0];
    EXPECT_NE(problems[0].find("on a ring without first-level ACKs"), std::string::npos) << problems[0];
    // a cycle on a VC without bubble flow control (VC2 over the wraps) needs none
    EXPECT_TRUE(first_level_ack_problems(g, no_entries, on, [](uint32_t vc) { return vc == 0; }).empty());
}

TEST(FabricGraphValidation, BubbleChecksNeedFirstLevelAcks) {
    // no wraps, so no rings: only the bubble check asks for first-level ACKs here
    auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    ASSERT_TRUE(g.rings.empty());
    const std::vector<bool> every_sender_enters(g.channels.size(), true);
    const auto vc0 = [](RouterIndex, uint32_t vc) { return vc == 0; };
    mark_first_level_acks(g, vc0);
    EXPECT_TRUE(first_level_ack_problems(g, every_sender_enters, vc0, [](uint32_t vc) { return vc == 0; }).empty());
    mark_first_level_acks(g, [](RouterIndex, uint32_t) { return false; });
    const auto problems = first_level_ack_problems(g, every_sender_enters, vc0, [](uint32_t vc) { return vc == 0; });
    ASSERT_FALSE(problems.empty());
    EXPECT_NE(problems[0].find("bubble check is on without first-level ACKs"), std::string::npos) << problems[0];
}

TEST(FabricGraphValidation, BubbleFlowControlNeedsRingEntries) {
    auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D);
    const auto on_vc0 = [](uint32_t vc) { return vc == 0; };
    // no sender marked as a ring entry: turns and workers into the rings are flagged
    EXPECT_FALSE(bubble_flow_control_problems(g, std::vector<bool>(g.channels.size(), false), on_vc0).empty());
    const std::vector<bool> every_sender_enters(g.channels.size(), true);
    EXPECT_TRUE(bubble_flow_control_problems(g, every_sender_enters, on_vc0).empty());
    // a channel feeding a lower VC is flagged
    const auto& e = *std::find_if(g.edges.begin(), g.edges.end(), [&](const LogicalEdge& x) {
        return g.channels[x.from].kind == ChannelKind::Sender;
    });
    g.channels[e.from].vc = 1;
    const auto down = bubble_flow_control_problems(g, every_sender_enters, on_vc0);
    ASSERT_EQ(down.size(), 1u);
    EXPECT_NE(down[0].find("a lower VC"), std::string::npos) << down[0];
}

TEST(FabricGraphValidation, ChannelBuffersDontOverlap) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D);
    constexpr size_t stride = 4096;  // each channel's buffer starts here after the last; one slot per channel
    const auto pg =
        lower_to_physical(lower_to_channels(g, Topology::Torus), [](const LogicalRouter&, const auto& sender_counts) {
            RouterChannelLayout layout;
            size_t next = 0;
            for (size_t vc = 0; vc < sender_counts.size(); ++vc) {
                for (size_t i = 0; i < sender_counts[vc]; ++i, next += stride) {
                    layout.senders[vc].push_back({.base_address = next, .num_slots = 1});
                }
                layout.receivers[vc].push_back({.base_address = next, .num_slots = 1});
                next += stride;
            }
            return layout;
        });
    EXPECT_TRUE(buffer_overlaps(pg, stride).empty());
    EXPECT_FALSE(buffer_overlaps(pg, stride + 1).empty());  // each slot spills into the next buffer
}

TEST(FabricGraphValidation, ChannelLimits) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    // Interior router: worker + 3 producers = 4 VC0 senders (stock 2D shape).
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{.max_sender_channels_per_vc = 4}).empty());
    EXPECT_FALSE(find_problems(g, *rules, ValidationLimits{.max_sender_channels_per_vc = 3}).empty());
}

// Each case breaks a valid graph one way: validation names the problem and validate() throws.
TEST(FabricGraphValidation, RejectsEachMalformation) {
    // chip 5 is interior, so its routers have a worker and forwarding senders
    const auto sender = [](const LogicalGraph& g, const std::string& router, bool injection) {
        for (ChannelIndex c : g.channels_of(*g.find_router(router), ChannelKind::Sender)) {
            if (g.channels[c].injection == injection) {
                return c;
            }
        }
        return ChannelIndex{~0u};
    };
    const auto rx = [](const LogicalGraph& g, const std::string& router) {
        return *g.receiver(*g.find_router(router), 0);
    };
    const auto eth_edge = [](LogicalGraph& g, ChannelIndex c) -> LogicalEdge& {
        return *std::find_if(g.edges.begin(), g.edges.end(), [c](const LogicalEdge& e) {
            return e.from == c && e.transport == Transport::Eth;
        });
    };

    struct Case {
        std::string expected;
        std::function<void(LogicalGraph&)> mutate;
        ValidationLimits limits{};
    };
    const std::vector<Case> cases = {
        {"does not reach",
         [&](LogicalGraph& g) { eth_edge(g, sender(g, "m0.c5.N.p0", true)).to = rx(g, "m0.c5.E.p0"); }},
        {"edge, found 2",
         [&](LogicalGraph& g) { g.edges.push_back(eth_edge(g, sender(g, "m0.c5.N.p0", true))); }},
        {"no inbound noc edge",
         [&](LogicalGraph& g) {
             const auto fwd = sender(g, "m0.c5.N.p0", false);
             std::erase_if(
                 g.edges, [fwd](const LogicalEdge& e) { return e.to == fwd && e.transport == Transport::Noc; });
         }},
        {"must run receiver -> sender",
         [&](LogicalGraph& g) {
             g.edges.push_back({sender(g, "m0.c5.E.p0", true), sender(g, "m0.c5.N.p0", false), Transport::Noc});
         }},
        {"forwarding sender for its ingress direction",
         [&](LogicalGraph& g) {
             g.edges.push_back({rx(g, "m0.c5.W.p0"), sender(g, "m0.c5.E.p0", true), Transport::Noc});
         }},
        {"forwarding sender for its ingress direction",
         [&](LogicalGraph& g) {
             const auto fwd = sender(g, "m0.c5.E.p0", false);
             g.channels[fwd].from = g.routers[g.channels[fwd].router].port.direction;
         }},
        {"U-turn",
         [&](LogicalGraph& g) {
             g.edges.push_back({rx(g, "m0.c5.N.p0"), sender(g, "m0.c5.N.p0", false), Transport::Noc});
         }},
        {"leaves its chip",
         [&](LogicalGraph& g) {
             g.edges.push_back({rx(g, "m0.c6.E.p0"), sender(g, "m0.c5.N.p0", false), Transport::Noc});
         }},
        {"changes VC", [&](LogicalGraph& g) { g.channels[rx(g, "m0.c5.E.p0")].vc = 1; }},
        {"receiver channels, limit 1",
         [&](LogicalGraph& g) {
             const auto n5 = *g.find_router("m0.c5.N.p0");
             g.channels.push_back({.router = n5, .vc = 0, .kind = ChannelKind::Receiver});
             g.routers[n5].channels.push_back(static_cast<ChannelIndex>(g.channels.size() - 1));
         },
         {.max_receiver_channels_per_vc = 1}},
    };

    for (const auto& [expected, mutate, limits] : cases) {
        auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
        ASSERT_TRUE(find_problems(g, *rules, limits).empty()) << expected;
        mutate(g);
        const auto problems = find_problems(g, *rules, limits);
        EXPECT_TRUE(std::any_of(
            problems.begin(),
            problems.end(),
            [&](const std::string& p) { return p.find(expected) != std::string::npos; }))
            << "expected \"" << expected << "\", got " << problems.size() << " problem(s)"
            << (problems.empty() ? std::string{} : ", first: " + problems.front());
        EXPECT_ANY_THROW(validate(g, *rules, limits)) << expected;
    }
}

// ---------------------------------------------------------------- inter-mesh

// Two 2x4 meshes stacked: mesh 0's south edge (chips 4..7) to mesh 1's north edge (chips 0..3),
// two ports per chip. `dir` is the port direction both ends use: S/N (borrowed) or Z.
MeshGraph dual_2x4(bool z) {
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

TEST(FabricGraphInterMesh, BorrowedDirection) {
    const auto mesh_graph = dual_2x4(/*z=*/false);
    const auto [ports, g, rules] = lower_mesh_graph(mesh_graph, kInterMesh);
    ASSERT_EQ(g.vcs.size(), 2u);  // VC1 appears fabric-wide with inter-mesh links
    size_t inter = 0;
    for (const auto& r : g.routers) {
        if (r.port.capability == EdgeCapability::INTERMESH) {
            ++inter;
            EXPECT_NE(g.routers[*r.peer].port.node.mesh_id, r.port.node.mesh_id) << r.id;
        }
    }
    EXPECT_EQ(inter, 2u * 4 * planes(ports));  // 4 chips per side, both meshes
    // Mesh 0 chip 4 = (1, 0): N and E intra-mesh, S inter-mesh (borrowed). Wired like a cardinal.
    EXPECT_EQ(forwarding(g, "m0.c4.S.p0", 0), (Names{"E", "N"}));
    EXPECT_EQ(forwarding(g, "m0.c4.S.p0", 1), (Names{"E", "N"}));
    EXPECT_EQ(forwarding(g, "m0.c4.N.p0", 1), (Names{"E", "S"}));
}

TEST(FabricGraphInterMesh, ZBoundary) {
    const auto mesh_graph = dual_2x4(/*z=*/true);
    const auto [ports, g, rules] = lower_mesh_graph(mesh_graph, kInterMesh);
    ASSERT_EQ(g.vcs.size(), 2u);
    // Exit on VC0: cardinals feed the Z router. Entry on VC1: the Z router feeds the cardinals.
    EXPECT_EQ(forwarding(g, "m0.c5.Z.p0", 0), (Names{"E", "N", "W"}));  // chip 5 = (1, 1): N, E, W
    EXPECT_TRUE(forwarding(g, "m0.c5.Z.p0", 1).empty());
    EXPECT_EQ(forwarding(g, "m0.c5.E.p0", 1), (Names{"N", "W", "Z"}));
    EXPECT_EQ(forwarding(g, "m0.c1.E.p0", 1), (Names{"S", "W"}));  // chip 1 has no Z port
}

// ---------------------------------------------------------------- express and VC2

// 8x4 with express chords along Y between rows 2 and 5 (start 2, step 4, LINE).
TEST(FabricGraphLowering, ExpressChordsAlongY) {
    const auto [ports, g, rules] = lower(
        metal_path(
            "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_8x4_mesh_graph_descriptor.textproto"),
        WiringOptions{.topology = Topology::Torus, .express_axis = {{MeshId{0}, ExpressAxis::Y}}});
    // Chip 9 = (2, 1) has N, E, S, W and a chord. E/W traffic can't turn back into Y (N, S, chord).
    EXPECT_EQ(forwarding(g, "m0.c9.Z.p0"), (Names{"N", "S"}));
    EXPECT_EQ(forwarding(g, "m0.c9.E.p0"), (Names{"N", "S", "W", "Z"}));
    EXPECT_EQ(forwarding(g, "m0.c9.N.p0"), (Names{"S", "Z"}));
    EXPECT_FALSE(g.find_router("m0.c13.Z.p0").has_value());  // row 3: no chord
}

// The VC0 ring `router` sends on, as router ids starting from it; empty if it is on none.
std::vector<std::string> ring_from(const LogicalGraph& g, const std::string& router) {
    const auto r = *g.find_router(router);
    for (const auto& ring : g.rings) {
        auto members = ring.members;
        const auto at = std::find(members.begin(), members.end(), r);
        if (ring.vc != 0 || at == members.end()) {
            continue;
        }
        std::rotate(members.begin(), at, members.end());
        std::vector<std::string> ids;
        ids.reserve(members.size());
        for (const auto member : members) {
            ids.push_back(g.routers[member].id);
        }
        return ids;
    }
    return {};
}

// Rows 0-7 with a chord 2 <-> 5: the Y ring takes the chord. No route crosses rows 3 and 4 end to end, so the links
// between rows 2 and 5 are on no ring.
TEST(FabricGraphLowering, ExpressRingsFollowTheChord) {
    const auto [ports, g, rules] = lower(express_mgd("express_links_8x4"), kExpress);
    EXPECT_EQ(g.rings.size(), 2 * (8u + 4u) * planes(ports));  // each row and each column, each way
    // column 1, southbound and northbound
    EXPECT_THAT(
        ring_from(g, "m0.c1.S.p0"),
        ElementsAre("m0.c1.S.p0", "m0.c5.S.p0", "m0.c9.Z.p0", "m0.c21.S.p0", "m0.c25.S.p0", "m0.c29.S.p0"));
    EXPECT_THAT(
        ring_from(g, "m0.c29.N.p0"),
        ElementsAre("m0.c29.N.p0", "m0.c25.N.p0", "m0.c21.Z.p0", "m0.c9.N.p0", "m0.c5.N.p0", "m0.c1.N.p0"));
    for (const auto* router :
         {"m0.c9.S.p0", "m0.c13.S.p0", "m0.c13.N.p0", "m0.c17.S.p0", "m0.c17.N.p0", "m0.c21.N.p0"}) {
        EXPECT_THAT(ring_from(g, router), IsEmpty()) << router;
    }
}

// Chords and cardinal links can have different plane counts: only the cardinal links are trimmed to a common one. The
// column rings close on the planes that have both.
TEST(FabricGraphLowering, ExpressRingsWithUnequalPlanes) {
    const auto mesh_graph = express_mesh_graph("express_links_8x4");
    const auto one_chord_plane = ports_from_mesh_graph(mesh_graph, kExpress.express_axis);
    ASSERT_EQ(planes(one_chord_plane), 2u);
    const auto rings_with = [&](const std::vector<Port>& ports) {
        auto g = lower_to_logical(ports, *stock_wiring_rules(ports, kExpress));
        add_rings(g, mesh_graph, axis_topology_of(mesh_graph));
        return g.rings.size();
    };
    const size_t rows = 2 * 8;
    const size_t columns = 2 * 4;
    EXPECT_EQ(rings_with(one_chord_plane), 2 * rows + columns);
    EXPECT_EQ(rings_with(with_chord_planes(one_chord_plane, 3)), 2 * rows + 2 * columns);
}

TEST(FabricGraphLowering, Vc2IsOneHop) {
    const auto [ports, g, rules] = lower(
        metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"),
        WiringOptions{.topology = Topology::Mesh, .vc_config = vc2_only()});
    ASSERT_EQ(g.vcs.size(), 2u);
    EXPECT_EQ(g.vcs.back().id, 2u);
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        EXPECT_TRUE(g.receiver(r, 2).has_value()) << g.routers[r].id;
        EXPECT_TRUE(forwarding(g, g.routers[r].id, 2).empty()) << g.routers[r].id;
    }
}

// ---------------------------------------------------------------- channel graph

uint32_t index_of(const ChannelGraph& cg, const std::string& router, uint32_t vc, const std::string& name) {
    const auto& g = cg.logical;
    for (ChannelIndex c : g.routers[*g.find_router(router)].channels) {
        if (g.channels[c].vc == vc && channel_name(g.channels[c]) == name) {
            return cg.index_in_vc[c];
        }
    }
    ADD_FAILURE() << router << " has no vc" << vc << " channel " << name;
    return ~0u;
}

// widest router per VC
std::vector<uint32_t> max_senders(const ChannelGraph& cg) {
    std::vector<uint32_t> max(cg.sender_counts.front().size(), 0);
    for (const auto& counts : cg.sender_counts) {
        for (size_t vc = 0; vc < counts.size(); ++vc) {
            max[vc] = std::max(max[vc], counts[vc]);
        }
    }
    return max;
}

TEST(FabricGraphChannels, StockIndexing) {
    const auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    // E-facing: [worker, W, N, S]; N-facing: [worker, E, W, S] (compact rank in E, W, N, S order).
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 0, "worker"), 0u);
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 0, "W"), 1u);
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 0, "N"), 2u);
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 0, "S"), 3u);
    EXPECT_EQ(index_of(cg, "m0.c5.N.p0", 0, "E"), 1u);
    EXPECT_EQ(index_of(cg, "m0.c5.N.p0", 0, "W"), 2u);
    EXPECT_EQ(index_of(cg, "m0.c5.N.p0", 0, "S"), 3u);
    EXPECT_EQ(cg.sender_counts[*cg.logical.find_router("m0.c5.E.p0")][0], 4u);  // interior: all 4
    EXPECT_EQ(cg.sender_counts[*cg.logical.find_router("m0.c0.E.p0")][0], 4u);  // corner: S lands at 3
    EXPECT_EQ(max_senders(cg), (std::vector<uint32_t>{4}));
}

TEST(FabricGraphChannels, OneDimensionalUsesSlotOne) {
    const auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k1D).graph, Topology::Linear);
    EXPECT_EQ(index_of(cg, "m0.c5.N.p0", 0, "S"), 1u);
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 0, "W"), 1u);
    EXPECT_EQ(max_senders(cg), (std::vector<uint32_t>{2}));
}

TEST(FabricGraphChannels, ZBoundaryMaxima) {
    const auto cg = lower_to_channels(lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh).graph, Topology::Mesh);
    // Stock with a Z boundary: [5, 4] senders. Mesh 1's Z chips (its top row) have an S port, so
    // their Z router uses worker + E, W, S = index 4; VC1 "from Z" sits at index 3 on cardinals.
    EXPECT_EQ(max_senders(cg), (std::vector<uint32_t>{5, 4}));
    EXPECT_EQ(index_of(cg, "m0.c5.E.p0", 1, "Z"), 3u);
}

TEST(FabricGraphChannels, ExpressAndVc2Maxima) {
    auto g = lower(
                 metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
                            "express_links_8x4_mesh_graph_descriptor.textproto"),
                 WiringOptions{
                     .topology = Topology::Torus,
                     .vc_config = vc2_only(),
                     .express_axis = {{MeshId{0}, ExpressAxis::Y}}})
                 .graph;
    const auto cg = lower_to_channels(std::move(g), Topology::Torus);
    // Stock express family: 5 VC0 senders (a chord feeding E/W lands at index 4); VC2: one worker.
    EXPECT_EQ(max_senders(cg), (std::vector<uint32_t>{5, 0, 1}));
    EXPECT_EQ(index_of(cg, "m0.c9.E.p0", 0, "Z"), 4u);
    EXPECT_EQ(index_of(cg, "m0.c9.E.p0", 2, "worker"), 0u);
}

TEST(FabricGraphChannels, LegacyStockSenderCounts) {
    auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    EXPECT_EQ(cg.sender_counts[*cg.logical.find_router("m0.c0.S.p0")][0], 2u);  // corner: worker + E
    legacy_stock_sender_counts(cg, k2D);
    for (const auto& counts : cg.sender_counts) {
        EXPECT_EQ(counts, (std::vector<uint32_t>{4}));  // stock: every 2D router is 4 wide
    }

    auto zb = lower_to_channels(lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh).graph, Topology::Mesh);
    legacy_stock_sender_counts(zb, kInterMesh);
    const auto counts = [&](const std::string& id) { return zb.sender_counts[*zb.logical.find_router(id)]; };
    EXPECT_EQ(counts("m0.c5.Z.p0"), (std::vector<uint32_t>{5, 4}));  // boundary, nothing on its VC1
    EXPECT_EQ(counts("m0.c5.E.p0"), (std::vector<uint32_t>{4, 4}));  // boundary chip: + from Z on VC1
    EXPECT_EQ(counts("m0.c1.E.p0"), (std::vector<uint32_t>{4, 3}));  // no Z port
}

TEST(FabricGraphChannels, HostRdmaFollowsTheStockSenders) {
    auto vc_config = IntermeshVCConfig::disabled();
    vc_config.requires_host_rdma = true;
    const WiringOptions options{.topology = Topology::Mesh, .vc_config = vc_config};
    const auto mgd = metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto");
    auto cg = lower_to_channels(lower(mgd, options).graph, Topology::Mesh);
    legacy_stock_sender_counts(cg, options);
    const auto& g = cg.logical;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        // stock: 4 VC0 senders on every 2D router, then the host_rdma channel
        EXPECT_EQ(cg.sender_counts[r], (std::vector<uint32_t>{5})) << g.routers[r].id;
        EXPECT_EQ(index_of(cg, g.routers[r].id, 0, "host_rdma"), 4u) << g.routers[r].id;
    }
    for (const auto& slot : cg.legacy_slots) {
        EXPECT_NE(slot.index, 4u) << g.routers[slot.router].id;  // a channel of its own, not padding
    }
}

// ---------------------------------------------------------------- physical

constexpr uint32_t kRegionStart = 0x20000;
constexpr uint32_t kSlotBytes = 4416;

// Stand-in for the stock allocator: the router's senders by VC, then a receiver per VC, from the region start.
ChannelAllocator fake_allocator(
    const std::vector<std::vector<uint32_t>>& sender_slots, const std::vector<uint32_t>& receiver_slots) {
    return [=](const LogicalRouter&, const std::array<size_t, builder_config::MAX_NUM_VCS>& counts) {
        RouterChannelLayout layout;
        uint32_t addr = kRegionStart;
        for (size_t vc = 0; vc < sender_slots.size(); ++vc) {
            TT_FATAL(counts[vc] <= sender_slots[vc].size(), "fake allocator: too many vc{} senders", vc);
            for (size_t i = 0; i < counts[vc]; ++i) {
                layout.senders[vc].push_back({addr, sender_slots[vc][i]});
                addr += sender_slots[vc][i] * kSlotBytes;
            }
        }
        for (size_t vc = 0; vc < receiver_slots.size(); ++vc) {
            layout.receivers[vc].push_back({addr, receiver_slots[vc]});
            addr += receiver_slots[vc] * kSlotBytes;
        }
        return layout;
    };
}

TEST(FabricGraphPhysical, AddressesComeFromTheAllocator) {
    auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    const std::vector<uint32_t> slots{18, 16, 16, 16, 16};
    const auto pg = lower_to_physical(std::move(cg), fake_allocator({slots}, {16}));
    for (ChannelIndex c = 0; c < pg.logical.channels.size(); ++c) {
        const auto& ch = pg.logical.channels[c];
        const auto r = ch.router;
        uint32_t sender_bytes = 0;
        for (uint32_t i = 0; i < pg.sender_counts[r][0]; ++i) {
            sender_bytes += slots[i] * kSlotBytes;
        }
        if (ch.kind == ChannelKind::Receiver) {
            EXPECT_EQ(pg.addresses[c].base, kRegionStart + sender_bytes) << pg.logical.routers[r].id;
            EXPECT_EQ(pg.addresses[c].slots, 16u);
        } else if (pg.index_in_vc[c] == 0) {
            EXPECT_EQ(pg.addresses[c].base, kRegionStart);
            EXPECT_EQ(pg.addresses[c].slots, 18u);
        }
    }
}

TEST(FabricGraphPhysical, RejectsTooSmallAllocation) {
    auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    // stock 2D needs 4 VC0 senders
    EXPECT_ANY_THROW(lower_to_physical(std::move(cg), fake_allocator({{18, 16, 16}}, {16})));
}

TEST(FabricGraphPhysical, LaysOutOnlyLocalChips) {
    auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    // another host's router wider than this host's allocator allows (an express mesh's extra VC0 sender)
    const std::vector<uint32_t> slots{18, 16, 16, 16, 16};
    cg.sender_counts[*cg.logical.find_router("m0.c1.E.p0")][0] = slots.size() + 1;
    const auto allocate = fake_allocator({slots}, {16});
    const auto pg = lower_to_physical(std::move(cg), allocate, [](const FabricNodeId& n) { return n.chip_id == 0; });
    for (ChannelIndex c = 0; c < pg.logical.channels.size(); ++c) {
        const auto r = pg.logical.channels[c].router;
        const bool local = pg.logical.routers[r].port.node.chip_id == 0;
        EXPECT_EQ(pg.addresses[c].slots != 0, local) << pg.logical.routers[r].id;
        EXPECT_EQ(pg.layouts[r].receivers[0].empty(), !local) << pg.logical.routers[r].id;
    }
}

size_t pairings_on(const LogicalGraph& g, const std::vector<LinkPairing>& links, const std::string& chip_prefix) {
    return std::count_if(links.begin(), links.end(), [&](const LinkPairing& l) {
        return g.routers[l.a].id.starts_with(chip_prefix);
    });
}

TEST(FabricGraphPhysical, LegacyLinkPairings) {
    const auto mgd = metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto");
    const auto two_d = lower(mgd, k2D);
    const auto links_2d = legacy_link_pairings(two_d.graph, Topology::Mesh, {});
    const uint32_t p = planes(two_d.ports);
    EXPECT_EQ(pairings_on(two_d.graph, links_2d, "m0.c5."), 6u * p);  // N, E, S, W: every pair
    EXPECT_EQ(pairings_on(two_d.graph, links_2d, "m0.c0."), 1u * p);  // corner: E, S
    for (const auto& l : links_2d) {
        EXPECT_EQ(l.noc_vc, FabricEriscDatamoverConfig::DEFAULT_NOC_VC + (l.link % FabricEriscDatamoverConfig::NUM_EDM_NOC_VCS));
    }

    const auto one_d = lower(mgd, k1D);
    EXPECT_EQ(pairings_on(one_d.graph, legacy_link_pairings(one_d.graph, Topology::Linear, {}), "m0.c0."), 0u);
    EXPECT_EQ(pairings_on(one_d.graph, legacy_link_pairings(one_d.graph, Topology::Linear, {MeshId{0}}), "m0.c0."), p);
    EXPECT_EQ(pairings_on(one_d.graph, legacy_link_pairings(one_d.graph, Topology::Linear, {}), "m0.c5."), 2u * p);
    EXPECT_TRUE(legacy_link_pairings(one_d.graph, Topology::NeighborExchange, {}).empty());
}


// ---------------------------------------------------------------- router inputs

const ChannelIndex kNone = ~0u;

ChannelIndex channel_of(const ChannelGraph& cg, const std::string& router, uint32_t vc, const std::string& name) {
    const auto& g = cg.logical;
    for (ChannelIndex c : g.routers[*g.find_router(router)].channels) {
        if (g.channels[c].vc == vc && channel_name(g.channels[c]) == name) {
            return c;
        }
    }
    return kNone;
}

const LegacySlot* legacy_slot(const ChannelGraph& cg, const std::string& router, uint32_t vc, uint32_t index) {
    const auto r = *cg.logical.find_router(router);
    for (const auto& slot : cg.legacy_slots) {
        if (slot.router == r && slot.vc == vc && slot.index == index) {
            return &slot;
        }
    }
    return nullptr;
}

const RingQueries kNoRingQueries = [](const FabricNodeId&) { return ProtectedRingQueries{}; };

// 2x16 torus: X wraps, Y (2 rows) doesn't. A row-0 E router has no N producer; stock keeps its slot.
TEST(FabricGraphRouterInputs, TorusRingEntries) {
    const WiringOptions torus{.topology = Topology::Torus};
    auto cg = lower_to_channels(
        lower(
            metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
                       "bh_galaxy_2x16_torus_xy_mesh_graph_descriptor.textproto"),
            torus)
            .graph,
        Topology::Torus);
    legacy_stock_sender_counts(cg, torus);
    mark_ring_entries(cg, torus, kNoRingQueries);
    EXPECT_TRUE(cg.enters_ring[channel_of(cg, "m0.c3.E.p0", 0, "worker")]);
    EXPECT_FALSE(cg.enters_ring[channel_of(cg, "m0.c3.E.p0", 0, "W")]);  // straight along the ring
    EXPECT_TRUE(cg.enters_ring[channel_of(cg, "m0.c3.E.p0", 0, "S")]);   // turns onto it
    EXPECT_EQ(channel_of(cg, "m0.c3.E.p0", 0, "N"), kNone);
    const auto* n_slot = legacy_slot(cg, "m0.c3.E.p0", 0, 2);  // E-facing: [worker, W, N, S]
    ASSERT_NE(n_slot, nullptr);
    EXPECT_TRUE(n_slot->enters_ring);  // flagged as stock flags it
    EXPECT_EQ(legacy_slot(cg, "m0.c3.E.p0", 0, 1), nullptr);
}

TEST(FabricGraphRouterInputs, MeshHasNoRingEntries) {
    auto cg = lower_to_channels(lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D).graph, Topology::Mesh);
    legacy_stock_sender_counts(cg, k2D);
    mark_ring_entries(cg, k2D, kNoRingQueries);
    EXPECT_TRUE(std::none_of(cg.enters_ring.begin(), cg.enters_ring.end(), [](bool b) { return b; }));
    // corner chip 0: S router has worker + E; stock is 4 wide, so slots 2 and 3 are legacy
    EXPECT_NE(legacy_slot(cg, "m0.c0.S.p0", 0, 2), nullptr);
    EXPECT_NE(legacy_slot(cg, "m0.c0.S.p0", 0, 3), nullptr);
    EXPECT_EQ(legacy_slot(cg, "m0.c0.S.p0", 0, 0), nullptr);
}

TEST(FabricGraphValidation, MultiMeshTorusVc1RingsNeedBubbleFlowControl) {
    // #68432: inter-mesh traffic lands on VC1 and rides the destination mesh's wraps on VC1.
    const WiringOptions options{.topology = Topology::Torus, .vc_config = IntermeshVCConfig::full_mesh()};
    const auto [ports, g, rules] = lower(
        metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
                   "single_galaxy_per_mesh_torus_yx_mesh_graph_descriptor.textproto"),
        options);
    // VC1 closes a ring: every member forwards VC1 straight on from the member before it
    size_t vc1_rings = 0;
    for (const auto& ring : g.rings) {
        if (ring.vc != 1) {
            continue;
        }
        ++vc1_rings;
        for (RouterIndex member : ring.members) {
            const auto facing = *g.routers[member].port.direction;
            const auto straight = std::ranges::any_of(g.channels_of(member, ChannelKind::Sender), [&](ChannelIndex c) {
                const auto& ch = g.channels[c];
                return ch.vc == 1 && ch.from && **ch.from == get_opposite_direction(facing);
            });
            EXPECT_TRUE(straight) << ring.id << " member " << g.routers[member].id;
        }
    }
    EXPECT_GT(vc1_rings, 0u);
    // and the turns and landings entering those rings are guarded
    auto cg = lower_to_channels(g, Topology::Torus);
    mark_ring_entries(cg, options, kNoRingQueries);
    const auto problems = bubble_flow_control_problems(cg.logical, cg.enters_ring, [](uint32_t vc) { return vc == 1; });
    EXPECT_TRUE(problems.empty()) << problems.size() << " problems, first: " << (problems.empty() ? "" : problems[0]);
}

const VcPredicate kProtectedVcs = [](uint32_t vc) { return vc <= 1; };

// The sender enters a ring, and the validator reports it, and only it, once its bubble check is gone.
void expect_guarded_entry(const ChannelGraph& cg, const std::string& router, const std::string& name, uint32_t vc = 0) {
    SCOPED_TRACE(router + " " + name);
    const auto c = channel_of(cg, router, vc, name);
    ASSERT_NE(c, kNone);
    ASSERT_TRUE(cg.enters_ring[c]);
    auto enters_ring = cg.enters_ring;
    enters_ring[c] = false;
    EXPECT_THAT(
        bubble_flow_control_problems(cg.logical, enters_ring, kProtectedVcs),
        ElementsAre(HasSubstr(router + " VC" + std::to_string(vc) + " " + name + " enters a ring")));
}

TEST(FabricGraphValidation, TorusRingsAreCheckedBothWays) {
    const WiringOptions torus{.topology = Topology::Torus};
    auto cg = lower_to_channels(
        lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), torus).graph, Topology::Torus);
    mark_ring_entries(cg, torus, kNoRingQueries);
    ASSERT_THAT(bubble_flow_control_problems(cg.logical, cg.enters_ring, kProtectedVcs), IsEmpty());
    expect_guarded_entry(cg, "m0.c5.N.p0", "E");
    expect_guarded_entry(cg, "m0.c5.S.p0", "W");
    expect_guarded_entry(cg, "m0.c5.E.p0", "N");
    expect_guarded_entry(cg, "m0.c5.W.p0", "worker");
}

// The channels of an express fabric, with their ring entries marked. Every mesh has its chords along `axis`.
ChannelGraph express_channels(
    const MeshGraph& mesh_graph, ExpressAxis axis = ExpressAxis::Y, const IntermeshVCConfig& vc_config = {}) {
    WiringOptions options{.topology = Topology::Torus, .vc_config = vc_config};
    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        options.express_axis.emplace(mesh, axis);
    }
    auto cg = lower_to_channels(lower_mesh_graph(mesh_graph, options).graph, Topology::Torus);
    const auto axis_topology = axis_topology_of(mesh_graph);
    const int express_dim = axis == ExpressAxis::Y ? 0 : 1;
    mark_ring_entries(cg, options, [&](const FabricNodeId& node) {
        const auto* other = axis_topology(node.mesh_id, 1 - express_dim);
        const ExpressMeshRings rings(
            mesh_graph, node.mesh_id, axis_topology(node.mesh_id, express_dim), other->wraps ? other : nullptr);
        return make_protected_ring_queries(rings, node.chip_id);
    });
    return cg;
}

TEST(FabricGraphValidation, ExpressRingsAreGuarded) {
    const auto on_vc0 = [](RouterIndex, uint32_t vc) { return vc == 0; };
    for (const auto& [name, axis] : std::vector<std::pair<std::string, ExpressAxis>>{
             {"express_links_8x4", ExpressAxis::Y},
             {"express_links_16x4", ExpressAxis::Y},  // no wrap: two chord patterns close one ring
             {"express_links_32x4", ExpressAxis::Y},  // two rings that cross over
             {"express_links_4x32", ExpressAxis::X}}) {
        SCOPED_TRACE(name);
        auto cg = express_channels(express_mesh_graph(name), axis);
        EXPECT_THAT(bubble_flow_control_problems(cg.logical, cg.enters_ring, kProtectedVcs), IsEmpty());
        mark_first_level_acks(cg.logical, on_vc0);
        EXPECT_THAT(first_level_ack_problems(cg.logical, cg.enters_ring, on_vc0, kProtectedVcs), IsEmpty());
    }
}

// Traffic from another mesh lands on VC1 and enters the express rings there. Mesh 0's south edge is cabled to mesh 1's
// north edge, and column 1's ring there is rows 0, 1, 2, 5, 6, 7 with chords 2 <-> 5 and 0 <-> 7.
TEST(FabricGraphValidation, ExpressLandingsFromAnotherMeshAreGuarded) {
    auto mesh_graph = express_mesh_graph("subtorus/express_links_quad_8x4");
    AnnotatedIntermeshConnections cables;
    for (uint32_t k = 0; k < 8; ++k) {
        const std::pair south{MeshId{0}, port_id_t{RoutingDirection::S, k}};
        const std::pair north{MeshId{1}, port_id_t{RoutingDirection::N, k}};
        cables.emplace_back(south, north, k);
        cables.emplace_back(north, south, k);
    }
    mesh_graph.load_intermesh_connections(cables);
    const auto cg = express_channels(mesh_graph, ExpressAxis::Y, IntermeshVCConfig::full_mesh());
    EXPECT_THAT(bubble_flow_control_problems(cg.logical, cg.enters_ring, kProtectedVcs), IsEmpty());
    expect_guarded_entry(cg, "m1.c1.S.p0", "N", /*vc=*/1);
    expect_guarded_entry(cg, "m1.c1.Z.p0", "N", /*vc=*/1);
}

// 8x4, column 1: chip 9 is row 2 and chip 21 row 5, the chord's ends.
TEST(FabricGraphValidation, ExpressRingEntries) {
    const auto cg = express_channels(express_mesh_graph("express_links_8x4"));
    expect_guarded_entry(cg, "m0.c9.Z.p0", "worker");
    expect_guarded_entry(cg, "m0.c9.Z.p0", "S");  // row 3 -> 2 -> chord
    expect_guarded_entry(cg, "m0.c21.S.p0", "worker");
    expect_guarded_entry(cg, "m0.c21.S.p0", "N");  // row 4 -> 5 -> 6
    for (const auto& [router, name] : std::vector<std::pair<std::string, std::string>>{
             {"m0.c9.Z.p0", "N"},       // row 1 -> 2 -> chord: along the ring
             {"m0.c21.S.p0", "Z"},      // chord -> 5 -> 6: along the ring
             {"m0.c9.S.p0", "Z"},       // chord -> 2 -> 3: leaves the ring
             {"m0.c9.S.p0", "worker"},  // rows 2 -> 3 -> 4 -> 5: on no ring
             {"m0.c13.S.p0", "worker"},
             {"m0.c17.S.p0", "worker"},
         }) {
        const auto c = channel_of(cg, router, 0, name);
        ASSERT_NE(c, kNone) << router << " " << name;
        EXPECT_FALSE(cg.enters_ring[c]) << router << " " << name;
    }
}

// Every turn some route takes along `axis` of mesh 0: the chip, where the route comes in and where it goes out.
using Turn = std::tuple<ChipId, RoutingDirection, RoutingDirection>;
std::set<Turn> turns_on_routes(const MeshGraph& mesh_graph, int axis) {
    const MeshId mesh{0};
    const auto rows = derive_axis_topology(mesh_graph, mesh, axis);
    const int lines = mesh_graph.get_mesh_shape(mesh)[1 - axis];
    std::set<Turn> turns;
    for (int line = 0; line < lines; ++line) {
        const auto direction = [&](int from, int to) {
            return axis_edge_direction(mesh_graph, mesh, axis, line, from, to).value();
        };
        for (int src = 0; src < rows.axis_len; ++src) {
            for (int dst = 0; dst < rows.axis_len; ++dst) {
                for (int prev = src, at = src; at != dst;) {
                    const int next = rows.next_row(at, dst);
                    if (at != src) {
                        const auto coord = axis == 0 ? MeshCoordinate(at, line) : MeshCoordinate(line, at);
                        turns.emplace(
                            mesh_graph.coordinate_to_chip(mesh, coord), direction(at, prev), direction(at, next));
                    }
                    prev = std::exchange(at, next);
                }
            }
        }
    }
    return turns;
}

// A 32-long axis has two rings per line, and some turns between them are wired but on no route. Those carry no bubble
// check, so the validator has to tell them from a missing one.
TEST(FabricGraphValidation, ExpressTurnsOnNoRouteNeedNoCheck) {
    const auto on_no_route = [](const ChannelGraph& cg) {
        return std::ranges::count_if(cg.logical.channels, [](const LogicalChannel& ch) { return ch.on_no_route; });
    };
    EXPECT_EQ(on_no_route(express_channels(express_mesh_graph("express_links_8x4"))), 0);
    for (const auto& [name, axis] : std::vector<std::pair<std::string, ExpressAxis>>{
             {"express_links_32x4", ExpressAxis::Y}, {"express_links_4x32", ExpressAxis::X}}) {
        SCOPED_TRACE(name);
        const auto mesh_graph = express_mesh_graph(name);
        auto cg = express_channels(mesh_graph, axis);
        const auto n = on_no_route(cg);
        ASSERT_GT(n, 0);
        const auto routed = turns_on_routes(mesh_graph, axis == ExpressAxis::Y ? 0 : 1);
        for (auto& ch : cg.logical.channels) {
            if (ch.on_no_route) {
                const auto& port = cg.logical.routers[ch.router].port;
                EXPECT_FALSE(routed.contains({port.node.chip_id, **ch.from, *port.direction}))
                    << cg.logical.routers[ch.router].id << " from " << channel_name(ch);
            }
            ch.on_no_route = false;
        }
        EXPECT_EQ(bubble_flow_control_problems(cg.logical, cg.enters_ring, kProtectedVcs).size(), n);
    }
}

// fake live eth channels: direction d, plane p on chip c is channel 4 * d + p
const LiveEthChannels kFakeLive = [](const FabricNodeId&, RoutingDirection d) {
    std::vector<chan_id_t> chans;
    chans.reserve(4);
    for (uint32_t p = 0; p < 4; ++p) {
        chans.push_back(static_cast<chan_id_t>((4 * static_cast<uint32_t>(d)) + p));
    }
    return chans;
};

TEST(FabricGraphRouterInputs, EthChannelBinding) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const auto chans = bind_eth_channels(g, kFakeLive);
    ASSERT_EQ(chans.size(), g.routers.size());
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& p = g.routers[r].port;
        EXPECT_EQ(chans[r], (4 * static_cast<uint32_t>(*p.direction)) + p.plane) << g.routers[r].id;
    }
    // a router with no live channel for its plane
    EXPECT_ANY_THROW(bind_eth_channels(g, [](const FabricNodeId&, RoutingDirection) { return std::vector<chan_id_t>{}; }));

    const auto masters = legacy_handshake_masters(g, chans);
    EXPECT_EQ(masters.size(), 32u);
    for (const auto& [node, r] : masters) {
        EXPECT_EQ(g.routers[r].port.node, node);
    }
}

// The layout a router hands its link peer is the peer router's, across an intermesh boundary too.
TEST(FabricGraphRouterInputs, PeerLayoutAcrossIntermesh) {
    auto cg = lower_to_channels(lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh).graph, Topology::Mesh);
    legacy_stock_sender_counts(cg, kInterMesh);
    const auto pg = lower_to_physical(std::move(cg), fake_allocator({{18, 16, 16, 16, 16}, {16, 16, 16, 16}}, {16, 12}));
    const auto& g = pg.logical;
    const auto z = *g.find_router("m0.c5.Z.p0");
    const auto peer = *g.routers[z].peer;
    EXPECT_EQ(g.routers[peer].port.node.mesh_id, MeshId{1});
    EXPECT_EQ(pg.layouts[peer].senders[0].size(), pg.sender_counts[peer][0]);
    for (uint32_t vc = 0; vc < 2; ++vc) {
        const auto rx = *g.receiver(peer, vc);
        ASSERT_EQ(pg.layouts[peer].receivers[vc].size(), 1u);
        EXPECT_EQ(pg.layouts[peer].receivers[vc][0].base_address, pg.addresses[rx].base);
        EXPECT_EQ(pg.layouts[peer].receivers[vc][0].num_slots, pg.addresses[rx].slots);
    }
    EXPECT_EQ(pg.layouts[z].receivers[1][0].num_slots, 12u);
}

// ---------------------------------------------------------------- inter-domain perimeter

UnusedLink unused(uint32_t chip, chan_id_t chan, uint64_t peer, bool in_domain = false, bool trained = true) {
    return UnusedLink{
        .node = FabricNodeId(MeshId{0}, chip),
        .chan = chan,
        .peer_asic = peer,
        .peer_in_domain = in_domain,
        .trained = trained};
}

std::vector<PerimeterPort> perimeter(
    const std::string& mgd,
    tt::tt_metal::ClusterType cluster,
    const std::vector<UnusedLink>& links,
    Topology topology = Topology::Mesh) {
    MeshGraph mesh_graph(cluster, metal_mgd(mgd).string());
    return perimeter_ports(links, ports_from_mesh_graph(mesh_graph, {}), mesh_graph, topology);
}

const auto kP150 = tt::tt_metal::ClusterType::P150;
const auto kGalaxy = tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;

TEST(FabricGraphPerimeter, OneChipDomain) {
    const auto p = perimeter("p150_mesh_graph_descriptor.textproto", kP150, {unused(0, 9, 7), unused(0, 8, 7)});
    ASSERT_EQ(p.size(), 2u);
    for (uint32_t i = 0; i < 2; ++i) {
        EXPECT_EQ(p[i].direction, PortDirection{RoutingDirection::N});
        EXPECT_EQ(p[i].plane, i);
        EXPECT_EQ(p[i].eth_chan, 8 + i);
        EXPECT_TRUE(p[i].link_trained);
    }
}

TEST(FabricGraphPerimeter, SidePerPeer) {
    std::vector<UnusedLink> links;
    for (chan_id_t c = 1; c <= 6; ++c) {
        links.push_back(unused(0, c, 100 + c));
    }
    const auto p = perimeter("p150_mesh_graph_descriptor.textproto", kP150, links);
    ASSERT_EQ(p.size(), 5u);
    const RoutingDirection order[] = {
        RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W, RoutingDirection::Z};
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_EQ(p[i].direction, PortDirection{order[i]});
        EXPECT_EQ(p[i].eth_chan, i + 1);
        EXPECT_EQ(p[i].plane, 0u);
    }
}

TEST(FabricGraphPerimeter, FoldBackExcluded) {
    const auto p = perimeter(
        "single_bh_galaxy_mesh_graph_descriptor.textproto",
        kGalaxy,
        {unused(0, 0, 31, /*in_domain=*/true),
         unused(0, 1, 200),
         unused(3, 2, 28, /*in_domain=*/true),
         unused(5, 3, 300)});
    ASSERT_EQ(p.size(), 2u);
    EXPECT_EQ(p[0].node, FabricNodeId(MeshId{0}, 0));
    EXPECT_EQ(p[0].direction, PortDirection{RoutingDirection::N});
    EXPECT_EQ(p[1].node, FabricNodeId(MeshId{0}, 5));
    EXPECT_EQ(p[1].direction, PortDirection{RoutingDirection::Z});
}

TEST(FabricGraphPerimeter, DeadLinkRecorded) {
    const auto p = perimeter(
        "p150_mesh_graph_descriptor.textproto",
        kP150,
        {unused(0, 8, 7, /*in_domain=*/false, /*trained=*/false), unused(0, 9, 7)});
    ASSERT_EQ(p.size(), 2u);
    // the live link takes plane 0, the dead one the plane after it
    EXPECT_TRUE(p[0].link_trained);
    EXPECT_EQ(p[0].eth_chan, 9);
    EXPECT_FALSE(p[1].link_trained);
    EXPECT_EQ(p[1].eth_chan, 8);
}

TEST(FabricGraphPerimeter, UntrainedFsdLinkKeepsTheCount) {
    const std::vector<UnusedLink> links = {
        unused(0, 9, 7), unused(0, 11, 7), unused(0, 10, 7, /*in_domain=*/false, /*trained=*/false)};
    const auto p = perimeter("p150_mesh_graph_descriptor.textproto", kP150, links);
    ASSERT_EQ(p.size(), 3u);
    // the untrained link still counts, after the live ones: chans 9, 11, then 10
    const std::vector<chan_id_t> chans = {9, 11, 10};
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(p[i].direction, PortDirection{RoutingDirection::N});
        EXPECT_EQ(p[i].plane, i);
        EXPECT_EQ(p[i].eth_chan, chans[i]);
        EXPECT_EQ(p[i].link_trained, i != 2);
    }
}

TEST(FabricGraphPerimeter, AllDownPeerTakesItsSide) {
    const std::vector<UnusedLink> links = {
        unused(0, 5, 8), unused(0, 2, 7, false, false), unused(0, 3, 7, false, false)};
    const auto p = perimeter("p150_mesh_graph_descriptor.textproto", kP150, links);
    ASSERT_EQ(p.size(), 3u);
    EXPECT_EQ(p[0].direction, PortDirection{RoutingDirection::N});
    EXPECT_EQ(p[1].direction, PortDirection{RoutingDirection::N});
    EXPECT_FALSE(p[0].link_trained);
    EXPECT_FALSE(p[1].link_trained);
    EXPECT_EQ(p[2].direction, PortDirection{RoutingDirection::E});
    EXPECT_EQ(p[2].eth_chan, 5);
    EXPECT_TRUE(p[2].link_trained);
}

TEST(FabricGraphPerimeter, TwoDimensionalOnly) {
    for (const auto topology : {Topology::NeighborExchange, Topology::Linear, Topology::Ring}) {
        EXPECT_ANY_THROW(perimeter("p150_mesh_graph_descriptor.textproto", kP150, {}, topology));
    }
    EXPECT_NO_THROW(perimeter("p150_mesh_graph_descriptor.textproto", kP150, {}, Topology::Torus));
}

TEST(FabricGraphPerimeter, NoLinksNoPorts) {
    EXPECT_TRUE(perimeter("single_bh_galaxy_mesh_graph_descriptor.textproto", kGalaxy, {}).empty());
}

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
PerimeterSetup perimeter_setup(
    const std::vector<UnusedLink>& links,
    bool with_vc1 = false,
    uint32_t domain_planes = std::numeric_limits<uint32_t>::max(),
    bool down_past_chip_planes = false,
    bool host_rdma = false) {
    MeshGraph mesh_graph(kP300, metal_mgd("p300_mesh_graph_descriptor.textproto").string());
    auto ports = ports_from_mesh_graph(mesh_graph, {});
    std::erase_if(ports, [&](const Port& p) { return p.plane >= domain_planes; });
    const auto open = ports_from_perimeter(
        perimeter_ports(links, ports, mesh_graph, Topology::Mesh),
        down_past_chip_planes ? std::vector<Port>{} : ports);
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

Lowered lower_with_perimeter(
    const std::vector<UnusedLink>& links,
    bool with_vc1 = false,
    uint32_t domain_planes = std::numeric_limits<uint32_t>::max(),
    bool down_past_chip_planes = false,
    bool host_rdma = false) {
    auto [ports, options] = perimeter_setup(links, with_vc1, domain_planes, down_past_chip_planes, host_rdma);
    std::shared_ptr<WiringRules> rules = stock_wiring_rules(ports, options);
    auto graph = lower_to_logical(ports, *rules);
    validate(graph, *rules, ValidationLimits{});
    return Lowered{std::move(ports), std::move(graph), std::move(rules)};
}

const std::vector<UnusedLink> kQuietBoxSplit = {unused(0, 8, 7), unused(0, 9, 7), unused(1, 8, 9), unused(1, 9, 9)};

TEST(FabricGraphInterDomain, PerimeterRouterShape) {
    const auto [ports, g, rules] = lower_with_perimeter(kQuietBoxSplit);
    for (uint32_t chip = 0; chip < 2; ++chip) {
        for (uint32_t plane = 0; plane < 2; ++plane) {
            const std::string id = "m0.c" + std::to_string(chip) + ".N.p" + std::to_string(plane);
            const auto r = g.find_router(id);
            ASSERT_TRUE(r.has_value()) << id;
            const auto& router = g.routers[*r];
            EXPECT_FALSE(router.peer.has_value());
            EXPECT_TRUE(g.receiver(*r, 2).has_value()) << id;
            for (const auto& e : g.edges) {
                if (g.channels[e.from].router == *r && e.transport != Transport::Noc) {
                    EXPECT_EQ(e.transport, Transport::Dynamic) << id;
                }
            }
            const std::string side = chip == 0 ? "E" : "W";
            const std::string mesh_router = "m0.c" + std::to_string(chip) + "." + side + ".p" + std::to_string(plane);
            EXPECT_EQ(forwarding(g, id), (Names{side}));
            EXPECT_TRUE(forwarding(g, mesh_router).empty());
            EXPECT_EQ(forwarding(g, mesh_router, 2), (Names{"N"}));
            EXPECT_TRUE(forwarding(g, id, 2).empty());
        }
    }
    EXPECT_TRUE(g.routers[*g.find_router("m0.c0.E.p0")].peer.has_value());
}

// ---------------------------------------------------------------- routing plane mismatch, scenario 1 (#65596)
// More planes in the domain than live links to the peer domain: the down link's router stays and relays.

UnusedLink down(uint32_t chip, chan_id_t chan, uint64_t peer) {
    return unused(chip, chan, peer, /*in_domain=*/false, /*trained=*/false);
}

// chip 0's N side: one link per channel from 8, down where `up` is false
std::vector<UnusedLink> chip0_north(const std::vector<bool>& up) {
    std::vector<UnusedLink> links;
    for (size_t i = 0; i < up.size(); ++i) {
        const auto chan = static_cast<chan_id_t>(8 + i);
        links.push_back(up[i] ? unused(0, chan, 7) : down(0, chan, 7));
    }
    return links;
}

using RelayKey = std::tuple<FabricNodeId, RoutingDirection, uint32_t>;
RelayKey chip0_n(uint32_t plane) { return {FabricNodeId(MeshId{0}, 0), RoutingDirection::N, plane}; }

std::map<RelayKey, uint32_t> relays_of(const std::vector<bool>& up) {
    MeshGraph mesh_graph(kP300, metal_mgd("p300_mesh_graph_descriptor.textproto").string());
    return relay_planes(
        perimeter_ports(chip0_north(up), ports_from_mesh_graph(mesh_graph, {}), mesh_graph, Topology::Mesh));
}

TEST(FabricGraphRelay, LiveLinksTakeTheLowestPlanes) {
    MeshGraph mesh_graph(kP300, metal_mgd("p300_mesh_graph_descriptor.textproto").string());
    // chans 8..11 with 8 and 10 down: live 9, 11 take planes 0, 1; down 8, 10 take 2, 3
    const auto perimeter = perimeter_ports(
        chip0_north({false, true, false, true}), ports_from_mesh_graph(mesh_graph, {}), mesh_graph, Topology::Mesh);
    ASSERT_EQ(perimeter.size(), 4u);
    const std::vector<std::pair<chan_id_t, bool>> expected = {{9, true}, {11, true}, {8, false}, {10, false}};
    for (uint32_t plane = 0; plane < perimeter.size(); ++plane) {
        EXPECT_EQ(perimeter[plane].plane, plane);
        EXPECT_EQ(perimeter[plane].eth_chan, expected[plane].first) << "plane " << plane;
        EXPECT_EQ(perimeter[plane].link_trained, expected[plane].second) << "plane " << plane;
    }

    // a link taken down later moves past the live ones
    auto taken_down = perimeter_ports(
        chip0_north({true, true, true, true}), ports_from_mesh_graph(mesh_graph, {}), mesh_graph, Topology::Mesh);
    taken_down[0].link_trained = false;
    number_live_planes_first(taken_down);
    EXPECT_EQ(taken_down.back().eth_chan, 8);
    EXPECT_EQ(taken_down.back().plane, 3u);
    EXPECT_EQ(taken_down.front().eth_chan, 9);
    EXPECT_EQ(taken_down.front().plane, 0u);
}

TEST(FabricGraphRelay, DownPlanesRelayIntoLiveOnesInOrder) {
    // live links take the lowest planes, whichever channels are down
    EXPECT_EQ(relays_of({true, false}), (std::map<RelayKey, uint32_t>{{chip0_n(1), 0}}));
    EXPECT_EQ(relays_of({false, true}), (std::map<RelayKey, uint32_t>{{chip0_n(1), 0}}));
    EXPECT_EQ(relays_of({false, true, false, true}), (std::map<RelayKey, uint32_t>{{chip0_n(2), 0}, {chip0_n(3), 1}}));
    EXPECT_TRUE(relays_of({true, true, true, true}).empty());
}

TEST(FabricGraphRelay, MoreDownPlanesThanLiveChainToALiveOne) {
    // one live link takes one relay; the others relay into the down routers before them
    EXPECT_EQ(
        relays_of({true, false, false, false}),
        (std::map<RelayKey, uint32_t>{{chip0_n(1), 0}, {chip0_n(2), 1}, {chip0_n(3), 2}}));
    EXPECT_EQ(
        relays_of({false, false, true, false}),
        (std::map<RelayKey, uint32_t>{{chip0_n(1), 0}, {chip0_n(2), 1}, {chip0_n(3), 2}}));
}

TEST(FabricGraphRelay, SideWithNoLiveLinkHasNoRouters) {
    EXPECT_TRUE(relays_of({false, false}).empty());
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({false, false}));
    EXPECT_FALSE(g.find_router("m0.c0.N.p0").has_value());
    EXPECT_FALSE(g.find_router("m0.c0.N.p1").has_value());
}

// The relay edges out of `router`: (its sender, the relay sender it feeds)
std::vector<std::pair<ChannelIndex, ChannelIndex>> relays_from(const LogicalGraph& g, const std::string& router) {
    const auto r = *g.find_router(router);
    std::vector<std::pair<ChannelIndex, ChannelIndex>> out;
    for (const auto& e : g.edges) {
        if (g.channels[e.from].router == r && g.channels[e.from].kind == ChannelKind::Sender &&
            e.transport == Transport::Noc) {
            out.emplace_back(e.from, e.to);
        }
    }
    return out;
}

// Whether any sender of `router` has a link edge
bool sends_on_its_link(const LogicalGraph& g, const std::string& router) {
    const auto r = *g.find_router(router);
    return std::any_of(g.edges.begin(), g.edges.end(), [&](const LogicalEdge& e) {
        return g.channels[e.from].router == r && e.transport != Transport::Noc;
    });
}

TEST(FabricGraphRelay, DownLinkRouterRelaysEverySender) {
    const auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)});
    const auto live = *g.find_router("m0.c0.N.p0");
    const auto relaying = g.find_router("m0.c0.N.p1");
    ASSERT_TRUE(relaying.has_value()) << "the down link's router stays";
    EXPECT_EQ(g.routers[*relaying].port.relay_plane, std::optional<uint32_t>{0});
    EXPECT_FALSE(g.routers[live].port.relay_plane.has_value());
    // its plane still lands here: the domain's turns into it are the live router's
    EXPECT_EQ(forwarding(g, "m0.c0.N.p1"), (Names{"E"}));
    EXPECT_FALSE(sends_on_its_link(g, "m0.c0.N.p1"));
    EXPECT_TRUE(sends_on_its_link(g, "m0.c0.N.p0"));
    const auto relays = relays_from(g, "m0.c0.N.p1");
    EXPECT_EQ(relays.size(), g.channels_of(*relaying, ChannelKind::Sender).size());
    for (const auto& [from, to] : relays) {
        const auto& relay = g.channels[to];
        EXPECT_EQ(relay.router, live);
        EXPECT_EQ(relay.vc, 0u);
        EXPECT_FALSE(relay.injection);
        EXPECT_TRUE(is_relay_sender(g, relay));
    }
    // the live router sends its relay sender over its link, with the rest
    EXPECT_EQ(forwarding(g, "m0.c0.N.p0"), (Names{"E", "N"}));
    EXPECT_TRUE(relays_from(g, "m0.c0.N.p0").empty());
}

TEST(FabricGraphRelay, ChainEndsAtTheLiveLink) {
    const auto [ports, g, rules] = lower_with_perimeter(
        chip0_north({true, false, false}), /*with_vc1=*/false, std::numeric_limits<uint32_t>::max(),
        /*down_past_chip_planes=*/true);
    const auto p0 = *g.find_router("m0.c0.N.p0");
    const auto p1 = *g.find_router("m0.c0.N.p1");
    for (const auto& [from, to] : relays_from(g, "m0.c0.N.p2")) {
        EXPECT_EQ(g.channels[to].router, p1);
    }
    // p1 relays its own senders and the relay sender p2 feeds
    const auto p1_relays = relays_from(g, "m0.c0.N.p1");
    EXPECT_EQ(p1_relays.size(), g.channels_of(p1, ChannelKind::Sender).size());
    bool relays_its_relay_sender = false;
    for (const auto& [from, to] : p1_relays) {
        EXPECT_EQ(g.channels[to].router, p0);
        relays_its_relay_sender |= is_relay_sender(g, g.channels[from]);
    }
    EXPECT_TRUE(relays_its_relay_sender);
}

TEST(FabricGraphRelay, RelaySenderTakesTheSlotPastTheWidestVc0) {
    const auto cg = lower_to_channels(lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)}).graph, Topology::Mesh);
    EXPECT_EQ(index_of(cg, "m0.c0.N.p0", 0, "N"), builder_config::inter_domain_relay_sender_channel);
    EXPECT_EQ(
        cg.sender_counts[*cg.logical.find_router("m0.c0.N.p0")][0],
        builder_config::num_sender_channels_2d_vc0_inter_domain);
    EXPECT_EQ(index_of(cg, "m0.c0.N.p1", 0, "worker"), 0u);
}

// Each router is laid out from its own channels: only a router that takes a relay has the relay sender's slot.
TEST(FabricGraphRelay, OnlyARouterTakingARelayHasTheRelaySender) {
    auto cg = lower_to_channels(lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)}).graph, Topology::Mesh);
    legacy_stock_sender_counts(cg, k2D);
    const auto vc0 = [&](const std::string& id) { return cg.sender_counts[*cg.logical.find_router(id)][0]; };
    EXPECT_EQ(vc0("m0.c0.N.p0"), builder_config::num_sender_channels_2d_vc0_inter_domain);  // takes the relay
    EXPECT_LT(vc0("m0.c0.N.p1"), builder_config::num_sender_channels_2d_vc0_inter_domain);  // relays

    auto no_relay = lower_to_channels(lower_with_perimeter(chip0_north({true, true})).graph, Topology::Mesh);
    legacy_stock_sender_counts(no_relay, k2D);
    for (const auto* id : {"m0.c0.N.p0", "m0.c0.N.p1"}) {
        EXPECT_LT(
            no_relay.sender_counts[*no_relay.logical.find_router(id)][0],
            builder_config::num_sender_channels_2d_vc0_inter_domain)
            << id;
    }
}

// With VC1, the down link's router relays its VC1 senders too: every sender, both VCs, into the one relay sender (VC0)
TEST(FabricGraphRelay, WithVc1BothVcsRelayIntoTheRelaySender) {
    const auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)}, /*with_vc1=*/true);
    const auto live = *g.find_router("m0.c0.N.p0");
    const auto relaying = *g.find_router("m0.c0.N.p1");
    std::set<uint32_t> relayed_vcs;
    const auto relays = relays_from(g, "m0.c0.N.p1");
    EXPECT_EQ(relays.size(), g.channels_of(relaying, ChannelKind::Sender).size());
    for (const auto& [from, to] : relays) {
        relayed_vcs.insert(g.channels[from].vc);
        EXPECT_EQ(g.channels[to].router, live);
        EXPECT_EQ(g.channels[to].vc, 0u);
        EXPECT_TRUE(is_relay_sender(g, g.channels[to]));
    }
    EXPECT_EQ(relayed_vcs, (std::set<uint32_t>{0, 1}));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
    // VC1 into the relay sender (VC0) is no bubble flow control problem: that sender only leaves the domain
    EXPECT_TRUE(bubble_flow_control_problems(g, std::vector<bool>(g.channels.size(), false), [](uint32_t) {
                    return false;
                }).empty());

    // the routers' sender positions fit the fabric's ceiling: VC0 with the relay sender, VC1 and a forwarding VC2
    auto cg = lower_to_channels(g, Topology::Mesh);
    auto options = k2D;
    options.vc_config.requires_vc1 = true;
    options.vc_config.vc2_forwards = true;
    legacy_stock_sender_counts(cg, options);
    EXPECT_EQ(cg.sender_counts[live][0], builder_config::num_sender_channels_2d_vc0_inter_domain);
    std::array<uint32_t, builder_config::MAX_NUM_VCS> widest{};
    for (const auto& counts : cg.sender_counts) {
        for (size_t vc = 0; vc < counts.size(); ++vc) {
            widest[vc] = std::max(widest[vc], counts[vc]);
        }
    }
    EXPECT_LE(widest[0] + widest[1] + widest[2], builder_config::num_max_sender_channels);
}

// The relay sender's exemption is that edge only: every other way down from VC1 to VC0 is still a problem.
TEST(FabricGraphRelay, WithVc1OtherEdgesIntoALowerVcAreStillProblems) {
    const auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)}, /*with_vc1=*/true);
    const auto live = *g.find_router("m0.c0.N.p0");
    const auto lower_vc = [](const LogicalGraph& graph) {
        const auto problems = bubble_flow_control_problems(
            graph, std::vector<bool>(graph.channels.size(), false), [](uint32_t) { return false; });
        return std::count_if(problems.begin(), problems.end(), [](const std::string& p) {
            return p.find("a lower VC") != std::string::npos;
        });
    };
    ASSERT_EQ(lower_vc(g), 0);

    // one channel of each kind: a VC1 sender of the relaying router, the live router's worker and a VC0 forwarding
    // sender that is not a relay sender, and a domain router's VC1 receiver and VC0 receiver
    std::optional<ChannelIndex> relaying_vc1, live_worker, domain_vc1_rx, domain_vc0_rx, vc0_forwarding;
    for (const auto& [from, to] : relays_from(g, "m0.c0.N.p1")) {
        if (g.channels[from].vc == 1) {
            relaying_vc1 = from;
        }
    }
    for (ChannelIndex c = 0; c < g.channels.size(); ++c) {
        const auto& ch = g.channels[c];
        const bool domain = g.routers[ch.router].port.capability != EdgeCapability::INTERDOMAIN;
        if (ch.router == live && ch.kind == ChannelKind::Sender && ch.injection) {
            live_worker = c;
        } else if (domain && ch.kind == ChannelKind::Receiver && ch.vc == 1) {
            domain_vc1_rx = c;
        } else if (domain && ch.kind == ChannelKind::Receiver && ch.vc == 0) {
            domain_vc0_rx = c;
        } else if (ch.kind == ChannelKind::Sender && ch.vc == 0 && !ch.injection && !is_relay_sender(g, ch)) {
            vc0_forwarding = c;
        }
    }
    ASSERT_TRUE(relaying_vc1.has_value());
    ASSERT_TRUE(live_worker.has_value());
    ASSERT_TRUE(domain_vc1_rx.has_value());
    ASSERT_TRUE(domain_vc0_rx.has_value());
    ASSERT_TRUE(vc0_forwarding.has_value());

    const auto with_edge = [&](ChannelIndex from, ChannelIndex to, Transport transport) {
        auto h = g;
        h.edges.push_back(LogicalEdge{.from = from, .to = to, .transport = transport});
        return lower_vc(h);
    };
    EXPECT_EQ(with_edge(*domain_vc1_rx, *vc0_forwarding, Transport::Noc), 1) << "forwarding from VC1 into VC0";
    EXPECT_EQ(with_edge(*relaying_vc1, *live_worker, Transport::Noc), 1) << "into a perimeter router's worker, not relay";
    EXPECT_EQ(with_edge(*relaying_vc1, *domain_vc0_rx, Transport::Eth), 1) << "over a link into VC0";

    // a relay sender's edge counts only into a perimeter router: the same edges into a domain router are problems
    auto h = g;
    h.routers[live].port.capability = EdgeCapability::INTRAMESH_CARDINAL;
    EXPECT_GT(lower_vc(h), 0) << "VC1 into a VC0 relay sender off the perimeter";
}

TEST(FabricGraphRelay, ValidationRejectsARelayOffItsSide) {
    auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7), unused(1, 8, 9)});
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
    // point one relay edge at chip 1's router instead
    const auto other = *g.find_router("m0.c1.N.p0");
    const auto worker = g.channels_of(other, ChannelKind::Sender).front();
    for (auto& e : g.edges) {
        if (g.channels[e.from].kind == ChannelKind::Sender && e.transport == Transport::Noc) {
            e.to = worker;
            break;
        }
    }
    EXPECT_FALSE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphRelay, ValidationRejectsALiveRouterThatRelays) {
    auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)});
    g.routers[*g.find_router("m0.c0.N.p1")].port.relay_plane.reset();
    EXPECT_FALSE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphRelay, ValidationRejectsARelayCycle) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, false, false}));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
    // p1 relays into p2 and p2 into p1: no live link at the end
    g.routers[*g.find_router("m0.c0.N.p1")].port.relay_plane = 2;
    const auto problems = find_problems(g, *rules, ValidationLimits{});
    EXPECT_TRUE(std::any_of(problems.begin(), problems.end(), [](const std::string& p) {
        return p.find("does not end at a live link") != std::string::npos;
    }));
}

TEST(FabricGraphRelay, ValidationRejectsADownRouterOnItsLink) {
    auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)});
    const auto p1 = *g.find_router("m0.c0.N.p1");
    for (auto& e : g.edges) {
        if (g.channels[e.from].router == p1 && g.channels[e.from].kind == ChannelKind::Sender) {
            e.to = *g.receiver(p1, 2);
            e.transport = Transport::Dynamic;
            break;
        }
    }
    EXPECT_FALSE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphInterDomain, DeadFirstPlaneLeavesPairingsAlone) {
    const auto [ports, g, rules] =
        lower_with_perimeter({unused(0, 8, 7, /*in_domain=*/false, /*trained=*/false), unused(0, 9, 7)});
    const auto n1 = *g.find_router("m0.c0.N.p1");
    bool n1_paired = false;
    for (const auto& l : legacy_link_pairings(g, Topology::Mesh, {})) {
        EXPECT_NE(l.a, l.b);
        EXPECT_EQ(g.routers[l.a].port.node, g.routers[l.b].port.node);
        EXPECT_EQ(g.routers[l.a].port.plane, l.link);
        EXPECT_EQ(g.routers[l.b].port.plane, l.link);
        n1_paired |= l.a == n1 || l.b == n1;
    }
    EXPECT_TRUE(n1_paired);
}

TEST(FabricGraphInterDomain, ValidationRejectsDynamicEdgeOffThePerimeter) {
    auto [ports, g, rules] = lower_with_perimeter(kQuietBoxSplit);
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
    const auto mesh_router = *g.find_router("m0.c0.E.p0");
    for (auto& e : g.edges) {
        if (e.transport == Transport::Eth && g.channels[e.from].router == mesh_router) {
            e.transport = Transport::Dynamic;
            break;
        }
    }
    EXPECT_FALSE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphInterDomain, EmptyPerimeterIsANoOp) {
    MeshGraph mesh_graph(kP300, metal_mgd("p300_mesh_graph_descriptor.textproto").string());
    auto vc_config = vc2_only();
    vc_config.vc2_forwards = true;
    const auto with = lower_with_perimeter({});
    const auto without = lower_mesh_graph(
        mesh_graph,
        WiringOptions{
            .topology = Topology::Mesh,
            .vc_config = vc_config,
            .vc2_directions =
                vc2_directions(ports_from_mesh_graph(mesh_graph, {}), make_inter_domain_mesh(mesh_graph))});
    ASSERT_EQ(with.graph.routers.size(), without.graph.routers.size());
    EXPECT_EQ(with.graph.channels.size(), without.graph.channels.size());
    EXPECT_EQ(with.graph.edges.size(), without.graph.edges.size());
}

TEST(FabricGraphInterDomain, ChannelIndexing) {
    const auto cg = lower_to_channels(lower_with_perimeter(kQuietBoxSplit).graph, Topology::Mesh);
    EXPECT_EQ(index_of(cg, "m0.c0.N.p0", 0, "worker"), 0u);
    EXPECT_NE(index_of(cg, "m0.c0.N.p0", 0, "E"), 0u);
    EXPECT_EQ(index_of(cg, "m0.c0.E.p0", 2, "N"), 1u);
    const auto& g = cg.logical;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const bool perimeter = g.routers[r].port.capability == EdgeCapability::INTERDOMAIN;
        EXPECT_EQ(g.receiver(r, 0).has_value(), !perimeter) << g.routers[r].id;
        EXPECT_TRUE(g.receiver(r, 2).has_value()) << g.routers[r].id;
        for (ChannelIndex c : g.routers[r].channels) {
            EXPECT_FALSE(g.channels[c].vc == 2 && g.channels[c].injection) << g.routers[r].id;
        }
    }
}

// ---------------------------------------------------------------- routing plane mismatch, scenario 2 (#65597)
// The receive side of a down link: the live router that a down one relays into also lands the domain's traffic on the
// down one's plane (its scatter partner), by destination chip.

// The routers whose VC2 receivers feed `router`'s VC2 sender for traffic from `from`
std::set<std::string> vc2_producers(const LogicalGraph& g, const std::string& router, const std::string& from) {
    std::set<std::string> ids;
    const auto r = *g.find_router(router);
    for (const auto& e : g.edges) {
        const auto& to = g.channels[e.to];
        if (e.transport == Transport::Noc && to.router == r && to.vc == 2 && channel_name(to) == from) {
            ids.insert(g.routers[g.channels[e.from].router].id);
        }
    }
    return ids;
}

size_t vc2_turns_out(const LogicalGraph& g, const std::string& router) {
    const auto rx = g.receiver(*g.find_router(router), 2);
    return std::count_if(
        g.edges.begin(), g.edges.end(), [&](const LogicalEdge& e) { return e.transport == Transport::Noc && e.from == *rx; });
}

TEST(FabricGraphScatter, LiveRouterLandsOnItsPartnersPlane) {
    const auto [ports, g, rules] = lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)});
    // plane 1's domain router takes VC2 from N on plane 1 from the live router on plane 0
    EXPECT_EQ(vc2_producers(g, "m0.c0.E.p1", "N"), (std::set<std::string>{"m0.c0.N.p0"}));
    EXPECT_EQ(vc2_producers(g, "m0.c0.E.p0", "N"), (std::set<std::string>{"m0.c0.N.p0"}));
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p1"), 0u) << "the relaying router lands nothing";
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p0"), 2u) << "own plane and partner plane";
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphScatter, NoDownLinkNoScatter) {
    const auto [ports, g, rules] = lower_with_perimeter(kQuietBoxSplit);
    for (const std::string plane : {"0", "1"}) {
        EXPECT_EQ(vc2_producers(g, "m0.c0.E.p" + plane, "N"), (std::set<std::string>{"m0.c0.N.p" + plane}));
        EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p" + plane), 1u);
    }
}

TEST(FabricGraphScatter, OnlyTheRouterRelayingDirectlyIsAPartner) {
    // p1 relays into p0, p2 into p1 (the domain has planes 0 and 1): p0 scatters onto plane 1 only, p2 lands nothing
    const auto [ports, g, rules] = lower_with_perimeter(
        chip0_north({true, false, false}), /*with_vc1=*/false, std::numeric_limits<uint32_t>::max(),
        /*down_past_chip_planes=*/true);
    EXPECT_EQ(vc2_producers(g, "m0.c0.E.p1", "N"), (std::set<std::string>{"m0.c0.N.p0"}));
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p0"), 2u);
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p1"), 0u);
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p2"), 0u);
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

// RP_MM_2, the side routing on as many planes as it has live links: the domain routes on plane 0 only and plane 1's
// link is down. Both directions pass through: the down link takes plane 1, which the chip doesn't route on, so it has
// no router and relays nothing; the live router lands only on its own plane and nothing splits.
TEST(FabricGraphScatter, DomainOnFewerPlanesPassesThrough) {
    const auto [ports, g, rules] =
        lower_with_perimeter({unused(0, 8, 7), down(0, 9, 7)}, /*with_vc1=*/false, /*domain_planes=*/1);
    EXPECT_FALSE(g.find_router("m0.c0.E.p1").has_value()) << "the domain routes on plane 0 only";
    EXPECT_FALSE(g.find_router("m0.c0.N.p1").has_value()) << "the down link is past the chip's planes";
    EXPECT_EQ(vc2_producers(g, "m0.c0.E.p0", "N"), (std::set<std::string>{"m0.c0.N.p0"}));
    EXPECT_EQ(vc2_turns_out(g, "m0.c0.N.p0"), 1u) << "no partner plane to scatter onto";
    EXPECT_TRUE(relays_from(g, "m0.c0.N.p0").empty()) << "the live router neither relays nor splits";
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphScatter, ValidationRejectsLandingOffThePartnerPlane) {
    // both links live: no partner, so p0 may not land on plane 1
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true}));
    const auto p0_rx = *g.receiver(*g.find_router("m0.c0.N.p0"), 2);
    const auto p1_rx = *g.receiver(*g.find_router("m0.c0.N.p1"), 2);
    for (auto& e : g.edges) {
        if (e.transport == Transport::Noc && e.from == p1_rx) {
            e.from = p0_rx;
            break;
        }
    }
    const auto problems = find_problems(g, *rules, ValidationLimits{});
    EXPECT_TRUE(std::any_of(problems.begin(), problems.end(), [](const std::string& p) {
        return p.find("leaves its chip or routing plane") != std::string::npos;
    }));
}

// ---------------------------------------------------------------- routing plane mismatch, scenarios 3 and 4

// The NoC edges out of `router`'s VC2 receiver: (the channel each reaches, its router)
std::vector<ChannelIndex> vc2_receiver_noc_edges(const LogicalGraph& g, RouterIndex router) {
    std::vector<ChannelIndex> out;
    const auto rx = g.receiver(router, 2);
    for (const auto& e : g.edges) {
        if (rx && e.from == *rx && e.transport == Transport::Noc) {
            out.push_back(e.to);
        }
    }
    return out;
}

TEST(FabricGraphSplit, OwnerSplitsOntoAuxAndAuxRelaysIntoTheOwner) {
    // chip 0's N side has three live links; the domain routes on planes 0 and 1: plane 2's router is an aux router
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}));
    const auto aux = *g.find_router("m0.c0.N.p2");
    const auto owner = *g.find_router("m0.c0.N.p0");
    size_t splits = 0;
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc && g.channels[e.from].kind == ChannelKind::Sender) {
            EXPECT_EQ(g.channels[e.from].router, owner);
            EXPECT_EQ(g.channels[e.to].router, aux);
            EXPECT_TRUE(is_relay_sender(g, g.channels[e.to]));
            ++splits;
        }
    }
    // one per worker channel: forwarded traffic does not split (deferred)
    size_t workers = 0;
    for (ChannelIndex c : g.channels_of(owner, ChannelKind::Sender)) {
        workers += g.channels[c].vc != 2 && !g.channels[c].from.has_value();
    }
    EXPECT_GT(workers, 0u);
    EXPECT_EQ(splits, workers);
    EXPECT_TRUE(sends_on_its_link(g, "m0.c0.N.p0")) << "the owner still sends over its own link";
    // scenario 4: the aux router's VC2 receiver turns into no domain router; it hands everything to the owner's receive
    // relay, which lands it on plane 0
    const auto out = vc2_receiver_noc_edges(g, aux);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(g.channels[out[0]].router, owner);
    EXPECT_TRUE(is_receive_relay(g, g.channels[out[0]]));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

// Whether some validation problem mentions `text`
bool mentions(const std::vector<std::string>& problems, std::string_view text) {
    return std::any_of(problems.begin(), problems.end(), [&](const std::string& p) {
        return p.find(text) != std::string::npos;
    });
}

// chip 0 with one link each to three peers (its N, S and W sides) and three links to chip 7, which take its Z side
std::vector<UnusedLink> chip0_z_side_of_three() {
    return {
        unused(0, 2, 101),
        unused(0, 3, 102),
        unused(0, 4, 103),
        unused(0, 8, 7),
        unused(0, 9, 7),
        unused(0, 10, 7)};
}

TEST(FabricGraphReceiveRelay, AuxOnAZSideRelaysIntoTheOwner) {
    // a Z side routes only with VC1 (the stock Z boundary router); the domain routes on planes 0 and 1, so plane 2's
    // router on Z is an aux router, and its VC2 receiver hands everything to plane 0's owner on Z
    const auto [ports, g, rules] = lower_with_perimeter(chip0_z_side_of_three(), /*with_vc1=*/true);
    const auto aux = g.find_router("m0.c0.Z.p2");
    const auto owner = g.find_router("m0.c0.Z.p0");
    ASSERT_TRUE(aux.has_value() && owner.has_value());
    const auto out = vc2_receiver_noc_edges(g, *aux);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(g.channels[out[0]].router, *owner);
    EXPECT_TRUE(is_receive_relay(g, g.channels[out[0]]));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphReceiveRelay, AuxOnACardinalSideRelaysIntoTheOwner) {
    for (const bool with_vc1 : {false, true}) {
        const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}), with_vc1);
        const auto out = vc2_receiver_noc_edges(g, *g.find_router("m0.c0.N.p2"));
        ASSERT_EQ(out.size(), 1u) << "with_vc1=" << with_vc1;
        EXPECT_EQ(g.channels[out[0]].router, *g.find_router("m0.c0.N.p0"));
        EXPECT_TRUE(is_receive_relay(g, g.channels[out[0]]));
        EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty()) << "with_vc1=" << with_vc1;
    }
}

TEST(FabricGraphReceiveRelay, NoAuxNoReceiveRelay) {
    // as many live links as planes: no aux router, so no receive relay
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true}));
    for (const auto& ch : g.channels) {
        EXPECT_FALSE(is_receive_relay(g, ch));
    }
}

TEST(FabricGraphReceiveRelay, ValidationRejectsAReceiveRelayFromAnOwner) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}));
    // the relay edge's source moved from the aux router's VC2 receiver to plane 1's (an owner's)
    for (auto& e : g.edges) {
        if (is_receive_relay(g, g.channels[e.to])) {
            e.from = *g.receiver(*g.find_router("m0.c0.N.p1"), 2);
        }
    }
    EXPECT_TRUE(mentions(find_problems(g, *rules, ValidationLimits{}), "a receive relay takes only"));
}

TEST(FabricGraphReceiveRelay, ValidationRejectsTwoFeedsIntoOneReceiveRelay) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}));
    std::optional<LogicalEdge> relay;
    for (const auto& e : g.edges) {
        if (is_receive_relay(g, g.channels[e.to])) {
            relay = e;
        }
    }
    ASSERT_TRUE(relay.has_value());
    g.edges.push_back(*relay);
    EXPECT_TRUE(mentions(find_problems(g, *rules, ValidationLimits{}), "a receive relay takes one aux router, found 2"));
}

TEST(FabricGraphReceiveRelay, ValidationRejectsAReceiveRelayAcrossSides) {
    // an aux router on chip 0's Z side relaying into an owner on its N side
    auto [ports, g, rules] = lower_with_perimeter(chip0_z_side_of_three(), /*with_vc1=*/true);
    const auto n_owner = g.find_router("m0.c0.N.p0");
    ASSERT_TRUE(n_owner.has_value());
    const ChannelIndex n_relay = g.channels.size();
    g.channels.push_back(LogicalChannel{.router = *n_owner, .vc = 0, .kind = ChannelKind::Receiver});
    g.routers[*n_owner].channels.push_back(n_relay);
    for (auto& e : g.edges) {
        if (is_receive_relay(g, g.channels[e.to]) && e.to != n_relay) {
            e.to = n_relay;
        }
    }
    EXPECT_TRUE(mentions(find_problems(g, *rules, ValidationLimits{}), "a receive relay takes only"));
}

// With VC1, the owner splits its VC1 senders too, onto the aux router's relay sender (VC0)
TEST(FabricGraphSplit, WithVc1OnlyTheWorkerChannelSplits) {
    // with VC1 the owner has VC1 senders too, but only forwarding ones: only its worker channel (VC0) splits, as
    // forwarded traffic does not split (deferred)
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}), /*with_vc1=*/true);
    const auto aux = *g.find_router("m0.c0.N.p2");
    const auto owner = *g.find_router("m0.c0.N.p0");
    std::set<uint32_t> split_vcs;
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc && g.channels[e.from].kind == ChannelKind::Sender) {
            EXPECT_EQ(g.channels[e.from].router, owner);
            EXPECT_EQ(g.channels[e.to].router, aux);
            EXPECT_TRUE(is_relay_sender(g, g.channels[e.to]));
            split_vcs.insert(g.channels[e.from].vc);
        }
    }
    EXPECT_EQ(split_vcs, (std::set<uint32_t>{0}));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

// split edges: (owner router id, aux router id)
std::set<std::pair<std::string, std::string>> splits_of(const LogicalGraph& g) {
    std::set<std::pair<std::string, std::string>> out;
    for (const auto& e : g.edges) {
        const auto& up = g.routers[g.channels[e.from].router];
        if (e.transport == Transport::Noc && g.channels[e.from].kind == ChannelKind::Sender && !up.port.relay_plane) {
            out.emplace(up.id, g.routers[g.channels[e.to].router].id);
        }
    }
    return out;
}

TEST(FabricGraphSplit, TwoAuxRoutersPairWithTheOwnersInPlaneOrder) {
    // a Galaxy half's chip with four links to one chip of the other half, the domain on planes 0 and 1
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true, true}));
    EXPECT_EQ(
        splits_of(g),
        (std::set<std::pair<std::string, std::string>>{{"m0.c0.N.p0", "m0.c0.N.p2"}, {"m0.c0.N.p1", "m0.c0.N.p3"}}));
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphSplit, ADownLinkPastTheChipsPlanesHasNoRouter) {
    // chans 8, 10, 11 live and 9 down, on a chip routing two planes: the live links take planes 0..2 and the down one
    // plane 3, past the chip's planes, so it has no router and relays nothing; plane 2 is an aux router taking plane
    // 0's split. (A side never has both a down link on a routed plane and an aux router.)
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, false, true, true}));
    EXPECT_FALSE(g.find_router("m0.c0.N.p3").has_value());
    ASSERT_TRUE(g.find_router("m0.c0.N.p2").has_value());
    EXPECT_EQ(splits_of(g).size(), 1u);
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

// The split edge of chip 0's N side (three live links on planes 0 and 1: plane 0 owns, plane 2 is the aux router)
LogicalEdge& the_split(LogicalGraph& g) {
    for (auto& e : g.edges) {
        const auto& from = g.channels[e.from];
        if (e.transport == Transport::Noc && from.kind == ChannelKind::Sender &&
            !g.routers[from.router].port.relay_plane) {
            return e;
        }
    }
    throw std::runtime_error("no split edge");
}

TEST(FabricGraphSplit, ValidationRejectsASplitFromAnAuxRouter) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true, true}));
    // planes 2 and 3 are aux routers: move a split's source to plane 3's worker channel (aux -> aux)
    const auto aux3 = *g.find_router("m0.c0.N.p3");
    for (ChannelIndex c : g.channels_of(aux3, ChannelKind::Sender)) {
        if (g.channels[c].vc == 0 && !g.channels[c].from.has_value()) {
            the_split(g).from = c;
        }
    }
    EXPECT_TRUE(mentions(find_problems(g, *rules, ValidationLimits{}), "a split runs only from"));
}

TEST(FabricGraphSplit, ValidationRejectsASplitFromAForwardingChannel) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true}));
    // the owner's forwarding traffic does not split (deferred): a split edge off a forwarding channel is refused
    auto& split = the_split(g);
    for (ChannelIndex c : g.channels_of(g.channels[split.from].router, ChannelKind::Sender)) {
        if (g.channels[c].vc == 0 && g.channels[c].from.has_value()) {
            split.from = c;
            break;
        }
    }
    EXPECT_TRUE(mentions(find_problems(g, *rules, ValidationLimits{}), "a split runs only from"));
}

TEST(FabricGraphSplit, ValidationRejectsAnOwnerSplittingOntoTwoAuxRouters) {
    auto [ports, g, rules] = lower_with_perimeter(chip0_north({true, true, true, true}));
    // plane 0 splits onto plane 2; add a second split from plane 0 onto plane 3's relay sender
    const auto owner = *g.find_router("m0.c0.N.p0");
    const auto aux3 = *g.find_router("m0.c0.N.p3");
    ChannelIndex relay_sender = 0;
    for (ChannelIndex c : g.channels_of(aux3, ChannelKind::Sender)) {
        if (is_relay_sender(g, g.channels[c])) {
            relay_sender = c;
        }
    }
    for (ChannelIndex c : g.channels_of(owner, ChannelKind::Sender)) {
        if (g.channels[c].vc == 0 && !g.channels[c].from.has_value()) {
            g.edges.push_back(LogicalEdge{.from = c, .to = relay_sender, .transport = Transport::Noc});
        }
    }
    const auto problems = find_problems(g, *rules, ValidationLimits{});
    EXPECT_TRUE(mentions(problems, "splits onto one aux router")) << (problems.empty() ? "" : problems.front());
}

TEST(FabricGraphSplit, AuxWithNoFreeOwnerTakesNoSplit) {
    // chan 8 down, 9 and 10 live, on a chip routing two planes: the live links take planes 0 and 1, the down one
    // plane 2, past the chip's planes. No aux router, so nothing splits.
    const auto [ports, g, rules] = lower_with_perimeter(chip0_north({false, true, true}));
    EXPECT_TRUE(splits_of(g).empty());
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

TEST(FabricGraphReceiveRelay, MoreThanTwoLinksPerPlaneIsRefused) {
    // four live links on a side of a chip routing one plane: one owner, three aux routers. Only one pairs; the other
    // two would have no receive relay, and the peer sends on them anyway. Refused at build.
    EXPECT_ANY_THROW(lower_with_perimeter(chip0_north({true, true, true, true}), /*with_vc1=*/false, /*domain_planes=*/1));
    // two links per plane is the design's limit
    EXPECT_NO_THROW(lower_with_perimeter(chip0_north({true, true}), /*with_vc1=*/false, /*domain_planes=*/1));
}

TEST(FabricGraphReceiveRelay, AChipWithNoDomainRouterLandsEverything) {
    // no domain router on the chip (a domain of that one chip): every link is on no routing plane and there is no
    // owner, which is fine, as all its traffic is for this chip. No receive relay, nothing refused.
    const auto [ports, g, rules] =
        lower_with_perimeter(chip0_north({true, true, true, true}), /*with_vc1=*/false, /*domain_planes=*/0);
    for (const char* name : {"m0.c0.N.p0", "m0.c0.N.p1", "m0.c0.N.p2", "m0.c0.N.p3"}) {
        const auto r = g.find_router(name);
        ASSERT_TRUE(r.has_value()) << name;
        EXPECT_TRUE(vc2_receiver_noc_edges(g, *r).empty()) << name << " relays nowhere";
    }
    EXPECT_TRUE(find_problems(g, *rules, ValidationLimits{}).empty());
}

// ---------------------------------------------------------------- VC2 on the control plane's routing planes

DomainLink link(uint32_t a, chan_id_t a_chan, uint32_t b, chan_id_t b_chan) {
    return DomainLink{
        .a = FabricNodeId(MeshId{0}, a), .a_chan = a_chan, .b = FabricNodeId(MeshId{0}, b), .b_chan = b_chan};
}

TEST(FabricGraphInterDomain, LinksOnPlanesKeepTheFirstPerPair) {
    // chips 0-1 have four cables (one listed from chip 1's end), chips 1-2 two
    const std::vector<DomainLink> links = {
        link(0, 9, 1, 1), link(0, 8, 1, 2), link(1, 3, 0, 5), link(0, 4, 1, 4), link(1, 6, 2, 6), link(1, 7, 2, 7)};
    const auto kept = links_on_planes(links, 2);
    ASSERT_EQ(kept.size(), 4u);
    std::set<chan_id_t> chip0;
    for (const auto& l : kept) {
        if (l.a.chip_id == 0 || l.b.chip_id == 0) {
            chip0.insert(l.a.chip_id == 0 ? l.a_chan : l.b_chan);
        }
    }
    EXPECT_EQ(chip0, (std::set<chan_id_t>{4, 5}));
    EXPECT_ANY_THROW(links_on_planes(links, 3));
}

TEST(FabricGraphInterDomain, LinksBeyondThePlanesAreUnused) {
    MeshGraph mesh_graph(kP300, metal_mgd("p300_mesh_graph_descriptor.textproto").string());
    const auto domain = make_inter_domain_mesh(mesh_graph);
    const auto ports = ports_from_mesh_graph(mesh_graph, {});
    const uint32_t n = planes(ports);
    // two more cables between the chips, as on a Galaxy's 4-link A8-A8
    auto extra = ports;
    for (const auto& p : ports) {
        if (p.plane == 0 && domain.direction(p.node, p.peer)) {
            for (uint32_t plane = n; plane < n + 2; ++plane) {
                auto copy = p;
                copy.plane = plane;
                extra.push_back(copy);
            }
        }
    }
    EXPECT_ANY_THROW(check_vc2_planes(extra, domain, n));
    const auto kept = on_vc2_planes(extra, domain, n);
    EXPECT_EQ(kept.size(), ports.size());
    EXPECT_NO_THROW(check_vc2_planes(kept, domain, n));
    EXPECT_ANY_THROW(check_vc2_planes(kept, domain, n + 1));

    auto vc_config = vc2_only();
    vc_config.vc2_forwards = true;
    const WiringOptions options{
        .topology = Topology::Mesh, .vc_config = vc_config, .vc2_directions = vc2_directions(kept, domain)};
    std::shared_ptr<WiringRules> rules = stock_wiring_rules(kept, options);
    const auto g = lower_to_logical(kept, *rules);
    EXPECT_NO_THROW(validate(g, *rules, ValidationLimits{}));
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        EXPECT_LT(g.routers[r].port.plane, n) << g.routers[r].id;
        EXPECT_TRUE(g.receiver(r, 2).has_value()) << g.routers[r].id;
    }
}

TEST(FabricGraphInterDomain, WithoutAPlaneCountEachChipNeedsTheSameCountEachWay) {
    MeshGraph mesh_graph(
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY,
        metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto").string());
    const auto domain = make_inter_domain_mesh(mesh_graph);
    const auto ports = ports_from_mesh_graph(mesh_graph, {});
    const uint32_t n = planes(ports);
    // two more planes on every domain edge: still the same count each way
    auto extra = ports;
    for (const auto& p : ports) {
        if (p.plane == 0 && domain.direction(p.node, p.peer)) {
            for (uint32_t plane = n; plane < n + 2; ++plane) {
                auto copy = p;
                copy.plane = plane;
                extra.push_back(copy);
            }
        }
    }
    EXPECT_EQ(on_vc2_planes(extra, domain, std::nullopt).size(), extra.size());
    EXPECT_NO_THROW(check_vc2_planes(extra, domain, std::nullopt));
    EXPECT_ANY_THROW(check_vc2_planes(extra, domain, n));

    // one more plane toward a single neighbour of a chip with several
    const auto many = std::find_if(ports.begin(), ports.end(), [&](const Port& p) {
        return p.plane == 0 && domain.direction(p.node, p.peer) &&
               std::count_if(ports.begin(), ports.end(), [&](const Port& q) {
                   return q.node == p.node && q.plane == 0 && domain.direction(q.node, q.peer);
               }) > 1;
    });
    ASSERT_NE(many, ports.end());
    auto uneven = ports;
    auto copy = *many;
    copy.plane = n;
    uneven.push_back(copy);
    EXPECT_ANY_THROW(check_vc2_planes(uneven, domain, std::nullopt));
}

TEST(FabricGraphInterDomain, PerimeterRoutersGetHostRdma) {
    const auto max_planes = std::numeric_limits<uint32_t>::max();
    const auto setup = perimeter_setup(kQuietBoxSplit, false, max_planes, false, /*host_rdma=*/true);
    auto cg = lower_to_channels(
        lower_with_perimeter(kQuietBoxSplit, false, max_planes, false, /*host_rdma=*/true).graph, Topology::Mesh);
    legacy_stock_sender_counts(cg, setup.options);
    const auto& g = cg.logical;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        // the perimeter's too: a service on an exit chip leaves by it
        EXPECT_EQ(index_of(cg, g.routers[r].id, 0, "host_rdma") + 1, cg.sender_counts[r][0]) << g.routers[r].id;
    }
}

// A split owner splits what its worker channels send onto the aux router (the kernel splits every worker channel off
// VC2), so its host_rdma channel splits too; the aux router, which takes the split, has no host_rdma channel.
TEST(FabricGraphSplit, HostRdmaSplitsLikeTheWorker) {
    const auto lowered = lower_with_perimeter(
        chip0_north({true, true, true}), false, std::numeric_limits<uint32_t>::max(), false, /*host_rdma=*/true);
    const auto& g = lowered.graph;
    const auto owner = *g.find_router("m0.c0.N.p0");
    const auto aux = *g.find_router("m0.c0.N.p2");
    size_t host_rdma_splits = 0;
    for (ChannelIndex c : g.channels_of(owner, ChannelKind::Sender)) {
        const auto& ch = g.channels[c];
        const bool splits = std::any_of(g.edges.begin(), g.edges.end(), [&](const LogicalEdge& e) {
            return e.from == c && e.transport == Transport::Noc && g.channels[e.to].router == aux;
        });
        host_rdma_splits += ch.host_rdma && splits;
        EXPECT_EQ(splits, ch.vc != 2 && !ch.from.has_value()) << channel_name(ch) << " on vc" << ch.vc;
    }
    EXPECT_EQ(host_rdma_splits, 1u);
    for (ChannelIndex c : g.channels_of(aux, ChannelKind::Sender)) {
        EXPECT_FALSE(g.channels[c].host_rdma);
    }
}

// With a down inter-domain link, the router that relays it and the live router that takes the relay get no host_rdma
// channel (a relay sender and the host_rdma channel cannot share a router); every other router keeps its own.
TEST(FabricGraphInterDomain, HostRdmaSkipsRelayRouters) {
    const std::vector<UnusedLink> links = {unused(0, 8, 7), down(0, 9, 7)};
    const auto max_planes = std::numeric_limits<uint32_t>::max();
    const auto lowered = lower_with_perimeter(links, false, max_planes, false, /*host_rdma=*/true);
    const auto& g = lowered.graph;
    size_t without = 0;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        bool relay = g.routers[r].port.relay_plane.has_value();
        bool host_rdma = false;
        for (ChannelIndex c : g.routers[r].channels) {
            relay = relay || is_relay_sender(g, g.channels[c]);
            host_rdma = host_rdma || g.channels[c].host_rdma;
        }
        EXPECT_NE(relay, host_rdma) << g.routers[r].id;
        without += !host_rdma;
    }
    EXPECT_EQ(without, 2u);  // the down link's router and the live one it relays into
}

// In a domain of several meshes a router can take a VC0 turn from Z that the stock layout has no slot for: the
// host_rdma channel then follows it, VC0's last.
TEST(FabricGraphInterMesh, HostRdmaFollowsAZTurn) {
    const auto mesh_graph = dual_2x4(/*z=*/true);
    auto ports = ports_from_mesh_graph(mesh_graph, {});
    const auto perimeter = perimeter_ports({unused(5, 8, 7)}, ports, mesh_graph, Topology::Mesh);
    const auto open = ports_from_perimeter(perimeter, ports);
    ports.insert(ports.end(), open.begin(), open.end());
    const auto domain = make_inter_domain_mesh(mesh_graph);
    auto options = kInterMesh;
    options.vc_config.requires_vc2 = true;
    options.vc_config.vc2_forwards = true;
    options.vc_config.requires_host_rdma = true;
    options.vc2_directions = vc2_directions(ports, domain);
    const auto rules = stock_wiring_rules(ports, options);
    auto logical = lower_to_logical(ports, *rules);
    validate(logical, *rules, ValidationLimits{});
    auto cg = lower_to_channels(std::move(logical), Topology::Mesh);
    legacy_stock_sender_counts(cg, options);

    const std::string id = "m0.c5.S.p0";
    const auto router = cg.logical.find_router(id);
    ASSERT_TRUE(router.has_value());
    const auto host_rdma = index_of(cg, id, 0, "host_rdma");
    EXPECT_NE(host_rdma, index_of(cg, id, 0, "Z"));
    EXPECT_EQ(host_rdma + 1, cg.sender_counts[*router][0]);
}

}  // namespace
}  // namespace tt::tt_fabric::graph
