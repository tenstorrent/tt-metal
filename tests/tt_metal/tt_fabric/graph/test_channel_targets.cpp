// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Full-rate depths by what a channel does and the packet size (graph/channel_targets.hpp).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

TEST(FabricChannelTargets, EveryChannelTheWiringBuildsHasOne) {
    const auto expect_targets = [](const std::string& what, const ChannelInventory& inv, bool is_2d) {
        ASSERT_FALSE(inv.channels.empty()) << what;
        for (const auto& f : inv.channels) {
            EXPECT_GE(full_rate_target(f, targets_for(is_2d)), kMinChannelSlots) << what << " " << to_string(f.key);
            EXPECT_LE(full_rate_target(f, targets_for(is_2d)), kMaxChannelSlots) << what << " " << to_string(f.key);
        }
    };
    const auto galaxy = metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto");
    const WiringOptions neighbor_exchange{.topology = Topology::Mesh, .vc_config = vc2_only()};
    expect_targets("mesh", build_inventory(lower(galaxy, k2D).graph, inventory_options(k2D)), true);
    expect_targets(
        "neighbour exchange",
        build_inventory(lower(galaxy, neighbor_exchange).graph, inventory_options(neighbor_exchange)),
        true);
    expect_targets("1D", build_inventory(lower(galaxy, k1D).graph, inventory_options(k1D)), false);
    expect_targets(
        "inter-mesh",
        build_inventory(lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh).graph, inventory_options(kInterMesh)),
        true);
    for (const auto& up : {std::vector<bool>{true, true, true}, std::vector<bool>{true, false}}) {
        for (const bool with_vc1 : {false, true}) {
            const auto l = lower_with_perimeter(chip0_north(up), with_vc1);
            expect_targets("perimeter", perimeter_inventory(l.graph), true);
        }
    }
}

// The measured depths, each up to the next size measured
TEST(FabricChannelTargets, FollowTheFabricsPacketSize) {
    const auto facts = [](uint32_t vc, ChannelRole role, bool on_ring = false) {
        ChannelFacts f{.key = {.router = kSomeRouter, .vc = vc, .role = role}, .on_ring = on_ring};
        if (role == ChannelRole::Injection) {
            f.key.endpoint = InjectionEndpoint::Worker;
        } else if (role == ChannelRole::Forwarding) {
            f.key.origin = PortDirection{RoutingDirection::N};
        }
        return f;
    };
    struct Row {
        uint32_t max_payload_bytes, worker, forwarding, ring_forwarding, receiver, vc1_forwarding, vc1_receiver;
        std::string source;
    };
    for (const auto& r : std::vector<Row>{
             {1024, 18, 17, 16, 16, 10, 8, "measured at 4352 B"},
             {4352, 18, 17, 16, 16, 10, 8, "measured at 4352 B"},
             {6207, 18, 17, 16, 16, 10, 8, "not measured, taken from 4352 B"},
             {6208, 13, 13, 13, 10, 8, 5, "measured at 6208 B"},
             {8191, 13, 13, 13, 10, 8, 5, "not measured, taken from 6208 B"},
             {8192, 10, 10, 10, 7, 6, 4, "measured at 8192 B"},
             {14336, 10, 10, 10, 7, 6, 4, "not measured, taken from 8192 B"}}) {
        SCOPED_TRACE(r.max_payload_bytes);
        const TargetConditions c{.max_payload_bytes = r.max_payload_bytes, .is_2d = true};
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Injection), c), r.worker);
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Forwarding), c), r.forwarding);
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Forwarding, /*on_ring=*/true), c), r.ring_forwarding);
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Receiver), c), r.receiver);
        EXPECT_EQ(full_rate_target(facts(1, ChannelRole::Forwarding), c), r.vc1_forwarding);
        EXPECT_EQ(full_rate_target(facts(1, ChannelRole::Receiver), c), r.vc1_receiver);
        EXPECT_EQ(full_rate_target(facts(2, ChannelRole::Receiver), c), 4u);
        EXPECT_NE(describe_targets(c).find(r.source), std::string::npos) << describe_targets(c);
    }
    // 1D: the stock allocator's small-packet depths, shrinking with the packet as 2D's do
    const std::vector<std::array<uint32_t, 4>> in_1d = {{4352, 24, 24, 32}, {6208, 18, 19, 20}, {8192, 14, 15, 14}};
    for (const auto& [bytes, worker, forwarding, receiver] : in_1d) {
        const TargetConditions c{.max_payload_bytes = bytes, .is_2d = false};
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Injection), c), worker) << bytes;
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Forwarding), c), forwarding) << bytes;
        EXPECT_EQ(full_rate_target(facts(0, ChannelRole::Receiver), c), receiver) << bytes;
    }
}

// The depths measured with 4 KB fabric packets; for a smaller target the same share of it, but never under the floor.
TEST(FabricChannelTargets, WhatIsEnoughFollowsTheTarget) {
    const auto enough = [](uint32_t vc, ChannelRole role, uint32_t full_rate, bool on_ring = false) {
        ChannelKey key{.router = kSomeRouter, .vc = vc, .role = role};
        if (role == ChannelRole::Injection) {
            key.endpoint = InjectionEndpoint::Worker;
        }
        return needs_at(key, on_ring, full_rate, kMeshTargets).enough;
    };
    EXPECT_EQ(enough(0, ChannelRole::Injection, 18), 12u);
    EXPECT_EQ(enough(0, ChannelRole::Injection, 10), 7u);
    EXPECT_EQ(enough(0, ChannelRole::Forwarding, 17), 9u);
    EXPECT_EQ(enough(0, ChannelRole::Forwarding, 16, /*on_ring=*/true), 9u);
    EXPECT_EQ(enough(0, ChannelRole::Forwarding, 10), 6u);
    EXPECT_EQ(enough(0, ChannelRole::Receiver, 16), 8u);
    EXPECT_EQ(enough(0, ChannelRole::Receiver, 16, /*on_ring=*/true), 9u);
    EXPECT_EQ(enough(0, ChannelRole::Receiver, 7, /*on_ring=*/true), kRingReceiverSlots);
    EXPECT_EQ(enough(1, ChannelRole::Forwarding, 10), 5u);
    EXPECT_EQ(enough(1, ChannelRole::Receiver, 8), 5u);
    EXPECT_EQ(enough(1, ChannelRole::Receiver, 8, /*on_ring=*/true), kRingReceiverSlots);
    EXPECT_EQ(enough(2, ChannelRole::Injection, 4), 3u);
    EXPECT_EQ(enough(2, ChannelRole::Forwarding, 4), 3u);
    EXPECT_EQ(enough(2, ChannelRole::Receiver, 4), 3u);
}

TEST(FabricChannelTargets, AChannelTheWiringNeverBuildsIsRefused) {
    // a new channel kind must not silently take another's target
    const auto worker_on = [](uint32_t vc) {
        return ChannelFacts{
            .key = ChannelKey{
                .router = kSomeRouter,
                .vc = vc,
                .role = ChannelRole::Injection,
                .endpoint = InjectionEndpoint::Worker}};
    };
    EXPECT_ANY_THROW(full_rate_target(worker_on(1), kMeshTargets));
    EXPECT_ANY_THROW(full_rate_target(worker_on(2), kMeshTargets));
}

// Ring membership is a router's own: on a torus, a router that runs bubble flow control keeps its receiver's floor
// under a tight budget; one that doesn't is shared as anywhere else.
TEST(FabricChannelTargets, RingMembershipIsTheRoutersOwn) {
    const auto l = lower(metal_mgd("single_bh_galaxy_torus_xy_graph_descriptor.textproto"), k2D);
    ASSERT_FALSE(l.graph.rings.empty());
    const auto east_west = [](RoutingDirection d) { return d == RoutingDirection::E || d == RoutingDirection::W; };
    auto options = inventory_options(k2D);
    options.runs_bubble_flow_control = [&](const LogicalRouter& r, uint32_t vc) {
        return vc == 0 && east_west(*r.port.direction);
    };
    constexpr uint32_t kTight = 24;
    const auto allocate = [&](const InventoryOptions& o) {
        const auto inv = build_inventory(l.graph, o);
        return allocate_routers(inv, depth_needs(inv, kMeshTargets), kTight);
    };
    const auto per_router = allocate(options);
    const auto none = allocate(inventory_options(k2D));
    const auto receiver_slots = [](const RouterAllocation& a) { return a.channels.front().slots; };  // first in order
    size_t raised = 0;
    for (const auto& [router, a] : per_router) {
        ASSERT_EQ(a.channels.front().key.role, ChannelRole::Receiver);
        if (east_west(*router.direction)) {
            EXPECT_GE(receiver_slots(a), kRingReceiverSlots) << to_string(router);
            raised += receiver_slots(none.at(router)) < kRingReceiverSlots;
        } else {
            EXPECT_EQ(receiver_slots(a), receiver_slots(none.at(router))) << to_string(router);
        }
    }
    EXPECT_GT(raised, 0u) << "the floor changes some router under this budget";
}

// Express meshes with VC1 have routers with three and with four forwarding channels per VC, chords along either axis.
// The VC0 receiver is filled on the former only: the latter have no slots left once every channel has enough. A 4 KB
// fabric has 81 slots; a few more or fewer do not turn that over.
TEST(FabricChannelTargets, ExpressReceiversAreNotFilledFromVc1) {
    for (const auto& [name, axis] : std::vector<std::pair<std::string, ExpressAxis>>{
             {"express_links_8x4", ExpressAxis::Y},
             {"express_links_32x4", ExpressAxis::Y},
             {"express_links_4x32", ExpressAxis::X}}) {
        const auto mesh_graph = express_mesh_graph(name);
        WiringOptions options{
            .topology = Topology::Torus,
            .vc_config = IntermeshVCConfig::full_mesh(),
            .express_axis = {{MeshId{0}, axis}}};
        options.ring_queries = ring_queries_of(mesh_graph, axis);
        const auto kept = lower_mesh_graph(mesh_graph, routed(options));
        const auto inventory = build_inventory(
            kept.graph, InventoryOptions{.runs_bubble_flow_control = [](const LogicalRouter& r, uint32_t vc) {
                return vc <= 1 && link_is_on_ring(r.port.capability);
            }});
        const TargetConditions conditions{.max_payload_bytes = 4352, .is_2d = true, .has_rings = true};
        for (const uint32_t budget : {78u, 79u, 80u, 81u, 82u, 84u}) {
            std::map<size_t, size_t> routers;  // by forwarding channels on VC1
            for (const auto& [router, a] : allocate_routers(inventory, depth_needs(inventory, conditions), budget)) {
                SCOPED_TRACE(fmt::format("{} {} at {} slots", name, to_string(router), budget));
                std::vector<uint32_t> vc1_forwards;
                uint32_t vc0_receiver = 0;
                for (const auto& c : a.channels) {
                    if (c.key.vc == 1 && c.key.role == ChannelRole::Forwarding) {
                        vc1_forwards.push_back(c.slots);
                    } else if (c.key.vc == 0 && c.key.role == ChannelRole::Receiver) {
                        vc0_receiver = c.slots;
                    }
                }
                ++routers[vc1_forwards.size()];
                for (const uint32_t slots : vc1_forwards) {
                    EXPECT_GE(slots, 5u);
                }
                EXPECT_GE(vc0_receiver, kRingReceiverSlots);
                if (vc1_forwards.size() == 3) {
                    EXPECT_EQ(vc0_receiver, 16u);
                }
            }
            EXPECT_GT(routers[3], 0u) << name;
            EXPECT_GT(routers[4], 0u) << name;
        }
    }
}

// Systems larger than any one host's: 65 meshes, over 64 of them
TEST(FabricChannelTargets, EveryRouterOfALargeSystemAllocates) {
    const auto mgd = MeshGraph(
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY,
        metal_path("tests/tt_metal/tt_fabric/custom_mesh_descriptors/disaggregated_prefill_64x_4x2_ring_loop.textproto")
            .string());
    ASSERT_GT(mgd.get_mesh_ids().size(), 64u);
    const auto l = lower_mesh_graph(mgd, k2D);
    const auto inv = build_inventory(l.graph, inventory_options(k2D));
    const auto allocated = allocate_routers(inv, depth_needs(inv, kMeshTargets), kSmallBudget.slots());
    std::set<MeshId> meshes;
    for (const auto& [router, a] : allocated) {
        meshes.insert(router.node.mesh_id);
        EXPECT_FALSE(a.channels.empty()) << to_string(router);
    }
    EXPECT_EQ(meshes.size(), mgd.get_mesh_ids().size());
}

}  // namespace
}  // namespace tt::tt_fabric::graph
