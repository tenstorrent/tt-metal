// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Channels exist only for the turns some route takes (WiringOptions::only_turns_routes_take).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

// A turn inside a mesh, at a chip
using Turn = std::tuple<FabricNodeId, RoutingDirection, RoutingDirection>;

// Every turn a route between two chips of a mesh takes: walked hop by hop on the layouts the routing tables are made
// from (Y to the destination's row, then X), not on the rule under test. Traffic between meshes adds none: it goes to
// an exit chip and on from where it lands, each inside one mesh.
std::set<Turn> walked_turns(const MeshGraph& mesh_graph) {
    std::set<Turn> turns;
    const auto topology = axis_topology_of(mesh_graph);
    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        const auto shape = mesh_graph.get_mesh_shape(mesh);
        const auto chip = [&](std::array<int, 2> at) {
            return FabricNodeId(mesh, mesh_graph.coordinate_to_chip(mesh, MeshCoordinate(at[0], at[1])));
        };
        for (int s = 0; s < static_cast<int>(shape.mesh_size()); ++s) {
            for (int d = 0; d < static_cast<int>(shape.mesh_size()); ++d) {
                const int cols = static_cast<int>(shape[1]);
                std::array<int, 2> at{s / cols, s % cols};
                const std::array<int, 2> dst{d / cols, d % cols};
                std::optional<RoutingDirection> arrived;
                for (const int axis : {0, 1}) {
                    while (at[axis] != dst[axis]) {
                        const int next = topology(mesh, axis)->next_row(at[axis], dst[axis]);
                        const auto leave =
                            axis_edge_direction(mesh_graph, mesh, axis, at[1 - axis], at[axis], next).value();
                        if (arrived.has_value()) {
                            turns.emplace(chip(at), *arrived, leave);
                        }
                        const int from = at[axis];
                        at[axis] = next;
                        arrived = axis_edge_direction(mesh_graph, mesh, axis, at[1 - axis], next, from).value();
                    }
                }
            }
        }
    }
    return turns;
}

// The turns inside a mesh that a VC's channels are there for
std::set<Turn> wired_turns(const LogicalGraph& g, uint32_t vc) {
    const auto inside = [](EdgeCapability c) {
        return c == EdgeCapability::INTRAMESH_CARDINAL || c == EdgeCapability::INTRAMESH_EXPRESS;
    };
    std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, EdgeCapability> ports;
    for (const auto& r : g.routers) {
        ports.emplace(std::tuple{r.port.node, *r.port.direction, r.port.plane}, r.port.capability);
    }
    std::set<Turn> turns;
    for (const auto& c : g.channels) {
        const auto& port = g.routers[c.router].port;
        if (c.kind == ChannelKind::Sender && c.from.has_value() && c.vc == vc && inside(port.capability) &&
            inside(ports.at({port.node, **c.from, port.plane}))) {
            turns.emplace(port.node, **c.from, *port.direction);
        }
    }
    return turns;
}

// No route's turn is missing: a packet asking for one would stop there. A turn beyond them either goes straight on
// along an axis that closes, where a unicast takes the shorter way round but a multicast may not, or is one of
// `other_unwalked` the rule keeps to be safe.
void expect_the_routes_turns(
    const std::string& name,
    const MeshGraph& mesh_graph,
    const LogicalGraph& g,
    uint32_t vc,
    size_t other_unwalked = 0) {
    SCOPED_TRACE(name + " vc" + std::to_string(vc));
    const auto walked = walked_turns(mesh_graph);
    const auto wired = wired_turns(g, vc);
    EXPECT_FALSE(walked.empty());
    const auto topology = axis_topology_of(mesh_graph);
    for (const auto& turn : walked) {
        EXPECT_TRUE(wired.contains(turn)) << std::get<0>(turn) << " " << enchantum::to_string(std::get<1>(turn))
                                          << " -> " << enchantum::to_string(std::get<2>(turn)) << " is not wired";
    }
    size_t unwalked = 0;
    for (const auto& turn : wired) {
        const auto& [node, in, out] = turn;
        const int axis = in == RoutingDirection::N || in == RoutingDirection::S ? 0 : 1;
        const bool straight = in != RoutingDirection::Z && out == get_opposite_direction(in);
        unwalked += !walked.contains(turn) && !(straight && topology(node.mesh_id, axis)->wraps);
    }
    EXPECT_EQ(unwalked, other_unwalked);
}

size_t forwarding_channels(const LogicalGraph& g, uint32_t vc) {
    return std::count_if(g.channels.begin(), g.channels.end(), [&](const LogicalChannel& c) {
        return c.kind == ChannelKind::Sender && !c.injection && c.vc == vc;
    });
}

TEST(FabricGraphTurns, AMeshHasTheTurnsItsRoutesTake) {
    const auto mgd = metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto");
    const MeshGraph mesh_graph(tt::tt_metal::ClusterType::BLACKHOLE_GALAXY, mgd.string());
    const auto stock = lower_mesh_graph(mesh_graph, k2D);
    const auto kept = lower_mesh_graph(mesh_graph, routed(k2D));
    expect_the_routes_turns("galaxy", mesh_graph, kept.graph, 0);
    // 84 a plane go (N and S routers on 7 rows, 6 X-neighbour links a row, two origins each)
    EXPECT_EQ(forwarding_channels(stock.graph, 0) - forwarding_channels(kept.graph, 0), 84u * planes(stock.ports));
    EXPECT_EQ(forwarding(kept.graph, "m0.c5.N.p0"), (Names{"S"}));
    EXPECT_EQ(forwarding(kept.graph, "m0.c5.E.p0"), (Names{"N", "S", "W"}));  // Y onto X stays
}

// On a chip with an exit, X still turns into the exit, and what lands still turns anywhere; X into Y inside the mesh
// goes.
TEST(FabricGraphTurns, ExitChipsKeepOnlyTheTurnsIntoTheExit) {
    for (const bool z : {false, true}) {
        const auto mesh_graph = dual_2x4(z);  // rows 0-1 per mesh; mesh 0's chips 4-7 exit on S or Z
        const auto stock = lower_mesh_graph(mesh_graph, kInterMesh);
        const auto kept = lower_mesh_graph(mesh_graph, routed(kInterMesh));
        for (const uint32_t vc : {0u, 1u}) {
            expect_the_routes_turns(z ? "exit on Z" : "exit on S", mesh_graph, kept.graph, vc);
            const auto exit = z ? "m0.c5.Z.p0" : "m0.c5.S.p0";
            EXPECT_EQ(forwarding(kept.graph, exit, vc), forwarding(stock.graph, exit, vc)) << vc;
            // N is fed by the exit's landings, no longer by E and W
            auto landings = forwarding(stock.graph, "m0.c5.N.p0", vc);
            landings.erase("E");
            landings.erase("W");
            EXPECT_EQ(forwarding(kept.graph, "m0.c5.N.p0", vc), landings) << vc;
            // an X router takes every turn it did
            EXPECT_EQ(forwarding(kept.graph, "m0.c5.E.p0", vc), forwarding(stock.graph, "m0.c5.E.p0", vc)) << vc;
        }
    }
}

// The same on a chip that leaves the domain: X into the perimeter router stays, X into Y inside the mesh goes.
TEST(FabricGraphTurns, PerimeterChipsKeepOnlyTheTurnsOutOfTheDomain) {
    const auto name = "single_bh_galaxy_mesh_graph_descriptor.textproto";
    auto [ports, options] = perimeter_setup_on(kGalaxy, name, {unused(0, 1, 200)});
    const auto stock = lower_to_logical(ports, *stock_wiring_rules(ports, options));
    options.only_turns_routes_take = true;
    const auto rules = stock_wiring_rules(ports, options);
    const auto g = lower_to_logical(ports, *rules);
    validate(g, *rules, ValidationLimits{});
    expect_the_routes_turns("perimeter", MeshGraph(kGalaxy, metal_mgd(name).string()), g, 0);
    size_t perimeter = 0;
    for (const auto& r : g.routers) {
        if (r.port.capability == EdgeCapability::INTERDOMAIN) {
            ++perimeter;
            EXPECT_EQ(forwarding(g, r.id), forwarding(stock, r.id)) << r.id;
            EXPECT_TRUE(forwarding(g, r.id).contains("E")) << r.id;
        }
    }
    EXPECT_GT(perimeter, 0u);
    EXPECT_EQ(forwarding(stock, "m0.c0.S.p0"), (Names{"E"}));
    EXPECT_TRUE(forwarding(g, "m0.c0.S.p0").empty());
}

TEST(FabricGraphTurns, ExpressMeshesHaveTheTurnsTheirRoutesTake) {
    size_t dropped = 0;
    // The third: turns of chips where two chord patterns meet, which the rings allow and no route happens to take
    for (const auto& [name, axis, unwalked] : std::vector<std::tuple<std::string, ExpressAxis, size_t>>{
             {"express_links_8x4", ExpressAxis::Y, 0},
             {"express_links_16x4", ExpressAxis::Y, 64},
             {"express_links_32x4", ExpressAxis::Y, 32},  // two rings; crossing back where they end is on no route
             {"express_links_4x32", ExpressAxis::X, 32}}) {
        const auto mesh_graph = express_mesh_graph(name);
        WiringOptions options{.topology = Topology::Torus, .express_axis = {{MeshId{0}, axis}}};
        options.ring_queries = ring_queries_of(mesh_graph, axis);
        const auto stock = lower_mesh_graph(mesh_graph, options);
        const auto kept = lower_mesh_graph(mesh_graph, routed(options));
        expect_the_routes_turns(name, mesh_graph, kept.graph, 0, unwalked);
        dropped += forwarding_channels(stock.graph, 0) - forwarding_channels(kept.graph, 0);
        // every turn left has its ring effect, so none is marked as on no route
        auto cg = lower_to_channels(kept.graph, Topology::Torus);
        mark_ring_entries(cg, options);
        EXPECT_TRUE(std::none_of(cg.logical.channels.begin(), cg.logical.channels.end(), [](const auto& c) {
            return c.on_no_route;
        })) << name;
        EXPECT_THAT(bubble_flow_control_problems(cg.logical, cg.enters_ring, kProtectedVcs), IsEmpty()) << name;
    }
    EXPECT_GT(dropped, 0u);
}

}  // namespace
}  // namespace tt::tt_fabric::graph
