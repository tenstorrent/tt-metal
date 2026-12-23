// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Every channel of a graph under its own key, with the facts it is sized by (graph/channel_inventory.hpp).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

Names keys_on(const ChannelInventory& inv, const std::string& router) {
    Names out;
    for (const auto& f : inv.channels) {
        if (to_string(f.key.router) == router) {
            out.insert(to_string(f.key));
        }
    }
    return out;
}

void expect_every_channel_keyed(const LogicalGraph& g, const ChannelInventory& inv) {
    EXPECT_EQ(inv.channels.size(), g.channels.size());
    for (ChannelIndex c = 0; c < g.channels.size(); ++c) {
        EXPECT_EQ(inv.at(channel_key(g, c)).channel, c);
    }
}

TEST(FabricChannelInventory, EveryChannelHasOneKey) {
    for (const auto* mgd :
         {"single_bh_galaxy_mesh_graph_descriptor.textproto", "single_bh_galaxy_torus_xy_graph_descriptor.textproto"}) {
        const auto [ports, g, rules] = lower(metal_mgd(mgd), k2D);
        expect_every_channel_keyed(g, build_inventory(g, inventory_options(k2D)));
    }
    const auto [ports, g, rules] = lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh);
    expect_every_channel_keyed(g, build_inventory(g, inventory_options(kInterMesh)));
    for (const auto& up : {std::vector<bool>{true, true, true}, std::vector<bool>{true, false}}) {
        const auto lowered = lower_with_perimeter(chip0_north(up), /*with_vc1=*/true);
        expect_every_channel_keyed(
            lowered.graph, build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, true))));
    }
}

TEST(FabricChannelInventory, KeysNameRolesNotPositions) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const auto inv = build_inventory(g, inventory_options(k2D));
    // corner chip 0 has E and S ports: its E router forwards only what turns in from S (main widens it to three)
    EXPECT_EQ(
        keys_on(inv, "m0.c0.E.p0"), (Names{"m0.c0.E.p0/vc0/worker", "m0.c0.E.p0/vc0/fwd<S", "m0.c0.E.p0/vc0/rx"}));
    EXPECT_EQ(inv.wire.by_vc[0], 0u);
    EXPECT_FALSE(inv.wire.by_vc[1].has_value());
    EXPECT_FALSE(inv.wire.by_vc[2].has_value());
}

TEST(FabricChannelInventory, SparseVcsKeepTheirIds) {
    // one-mesh domain with inter-domain on: VCs {0, 2}, and VC2 forwards over the domain grid
    const auto lowered = lower_with_perimeter(chip0_north({true, true}));
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, false)));
    EXPECT_EQ(inv.wire.by_vc[0], 0u);
    EXPECT_FALSE(inv.wire.by_vc[1].has_value());
    EXPECT_EQ(inv.wire.by_vc[2], 1u);  // VC2's wire position is 1 here, but its key keeps VC id 2
    for (const auto& f : inv.channels) {
        EXPECT_NE(f.key.vc, 1u);
        if (f.key.vc == 2 && f.key.role == ChannelRole::Forwarding) {
            EXPECT_FALSE(f.neighbor_exchange) << to_string(f.key);
        }
    }
}

TEST(FabricChannelInventory, ReceiveRelayIsALocalQueueNotAWireReceiver) {
    // chip 0's N side: three live links, the domain routes on planes 0 and 1: plane 2's router is an aux router whose
    // VC2 arrivals go over the NoC to the owner on plane 0
    const auto lowered = lower_with_perimeter(chip0_north({true, true, true}));
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, false)));
    const RouterKey owner{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 0};
    const RouterKey aux{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 2};
    const auto& queues = inv.queues.at(owner);
    ASSERT_EQ(queues.size(), 1u);
    EXPECT_EQ(to_string(queues[0]), "m0.c0.N.p0/vc2/receive_relay<m0.c0.N.p2");  // like fwd<W: fed from
    EXPECT_EQ(queues[0].role, ChannelRole::ReceiveRelay);
    EXPECT_TRUE(inv.at(queues[0]).needs_storage) << "the aux router writes into it";
    EXPECT_FALSE(inv.queues.contains(aux));
    EXPECT_EQ(inv.wire.by_vc[2], 1u) << "the queue takes no wire position";
    // the aux router's relay sender takes the owner's split workers
    EXPECT_TRUE(inv.contains(ChannelKey{.router = aux, .vc = 0, .role = ChannelRole::SendRelay}));
}

TEST(FabricChannelInventory, DownPlaneScatterIsNotAReceiveRelay) {
    // chip 0's N side: plane 1's link is down; its router relays into plane 0's live router, whose VC2 receiver takes
    // over plane 1's turns into the domain (the scatter)
    const auto lowered = lower_with_perimeter(chip0_north({true, false}));
    const auto& g = lowered.graph;
    const auto inv = build_inventory(g, inventory_options(perimeter_options(lowered.ports, false)));
    EXPECT_TRUE(inv.queues.empty());
    const RouterKey live{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 0};
    const auto& relay = inv.at(ChannelKey{.router = live, .vc = 0, .role = ChannelRole::SendRelay});
    EXPECT_FALSE(relay.producers.empty()) << "the down router's senders feed the live router's relay sender";
    std::set<uint32_t> planes_reached;
    for (ChannelIndex d : inv.at(ChannelKey{.router = live, .vc = 2, .role = ChannelRole::Receiver}).downstream) {
        planes_reached.insert(g.routers[g.channels[d].router].port.plane);
    }
    EXPECT_EQ(planes_reached, (std::set<uint32_t>{0, 1})) << "the live VC2 receiver scatters onto both planes";

    // the down router (plane 1) keeps its injection and forwarding, all through the live relay sender over the NoC; it
    // uses no link, and its VC2 receiver placeholder holds no storage
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    const auto relay_channel = relay.channel;
    size_t senders = 0;
    for (const auto& f : inv.channels) {
        if (!(f.key.router == down)) {
            continue;
        }
        size_t wire_edges = 0;
        for (const auto& e : g.edges) {
            wire_edges += (e.from == f.channel || e.to == f.channel) && e.transport != Transport::Noc;
        }
        EXPECT_EQ(wire_edges, 0u) << to_string(f.key);
        if (f.key.role == ChannelRole::Injection || f.key.role == ChannelRole::Forwarding) {
            ++senders;
            EXPECT_EQ(f.downstream, (std::vector<ChannelIndex>{relay_channel})) << to_string(f.key);
        }
    }
    EXPECT_GT(senders, 1u) << "worker and forwarding stay on the down router";
    const auto& placeholder = inv.at(ChannelKey{.router = down, .vc = 2, .role = ChannelRole::Receiver});
    EXPECT_FALSE(placeholder.needs_storage);
    EXPECT_NE(placeholder.no_storage_reason.find("link down"), std::string::npos);
    // the fabric-wide wire map does not move when a link goes down
    const auto all_up = lower_with_perimeter(chip0_north({true, true}));
    EXPECT_EQ(
        build_inventory(all_up.graph, inventory_options(perimeter_options(all_up.ports, false))).wire.by_vc,
        inv.wire.by_vc);
}

TEST(FabricChannelInventory, AnInterDomainLinksNonVc2ReceiverHoldsNoStorage) {
    // with VC1, every perimeter router's structural graph keeps a VC1 receiver, but the peer
    // domain sends every VC into VC2, so no packet can reach it: no storage, wire position kept. Its VC1 forwarding
    // senders (out of the domain) stay.
    const auto lowered = lower_with_perimeter(chip0_north({true, true}), /*with_vc1=*/true);
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, true)));
    EXPECT_EQ(inv.wire.by_vc[0], 0u);
    EXPECT_EQ(inv.wire.by_vc[1], 1u);
    EXPECT_EQ(inv.wire.by_vc[2], 2u);
    for (uint32_t plane : {0u, 1u}) {
        const RouterKey perimeter{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, plane};
        const auto& vc1_rx = inv.at(ChannelKey{.router = perimeter, .vc = 1, .role = ChannelRole::Receiver});
        EXPECT_FALSE(vc1_rx.needs_storage);
        EXPECT_NE(vc1_rx.no_storage_reason.find("inter-domain"), std::string::npos);
        EXPECT_TRUE(vc1_rx.producers.empty() && vc1_rx.downstream.empty());
        EXPECT_TRUE(inv.at(ChannelKey{.router = perimeter, .vc = 2, .role = ChannelRole::Receiver}).needs_storage);
        size_t vc1_senders = 0;
        for (const auto& f : inv.channels) {
            if (f.key.router == perimeter && f.key.vc == 1 && f.key.role == ChannelRole::Forwarding) {
                EXPECT_TRUE(f.needs_storage) << to_string(f.key);
                ++vc1_senders;
            }
        }
        EXPECT_GT(vc1_senders, 0u) << "VC1 leaves the domain through the perimeter router";
    }
    // control: an ordinary in-domain VC1 receiver keeps its storage
    size_t ordinary = 0;
    for (const auto& f : inv.channels) {
        if (f.key.role == ChannelRole::Receiver && f.key.vc == 1) {
            const bool perimeter = to_string(f.key.router).starts_with("m0.c0.N.");
            EXPECT_EQ(f.needs_storage, !perimeter) << to_string(f.key);
            ordinary += !perimeter;
        }
    }
    EXPECT_GT(ordinary, 0u);
}

}  // namespace
}  // namespace tt::tt_fabric::graph
