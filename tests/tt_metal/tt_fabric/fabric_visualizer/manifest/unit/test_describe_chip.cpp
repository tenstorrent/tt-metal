// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe_chip.hpp"

namespace tt::tt_fabric::manifest {
namespace {

// A chip is published once, with every router its builder initialized, and only within the chips the context holds.
// An unpublished chip can't be read.
TEST(ManifestPublishedChips, RejectsWhatItCannotHold) {
    // Two published chips
    manifest::PublishedChips chips(2);
    // num_routers, 2, does not match the chip's routers
    EXPECT_ANY_THROW(chips.publish(0, {.routers = {manifest::Router{}}}, 2));
    // chip id 2 is not in range
    EXPECT_ANY_THROW(chips.publish(2, {}, 0));
    // chip 0 and chip 2 are not published
    EXPECT_FALSE(chips.has(0));
    EXPECT_FALSE(chips.has(2));
    EXPECT_ANY_THROW(chips.get(0));
    // publish chip 0 with 0 routers
    chips.publish(0, {}, 0);
    EXPECT_TRUE(chips.has(0));
    // try publshing chip 0 again, which should fail since it's already published
    EXPECT_ANY_THROW(chips.publish(0, {}, 0));
}

const FabricNodeId k_node{MeshId{0}, 3};

// A router facing `direction` on k_node, plane 0, with one VC0 sender channel and an edge on VC0 to each of
// `landings`.
Router make_router(eth_chan_directions direction, std::vector<SenderChannelRef> landings = {}) {
    Router router{.key = {{.direction = direction}}};
    router.channels.senders = {ByChannel<SenderChannel>(1)};
    router.intra_chip_downstream_edges.resize(1);
    for (uint32_t edge = 0; edge < landings.size(); ++edge) {
        router.intra_chip_downstream_edges[0].push_back({.number = {edge + 1}, .downstream_channel = landings[edge]});
    }
    return router;
}

SenderChannelRef sender_of(eth_chan_directions direction, uint32_t channel = 0) {
    return {.router = {.node = k_node, .key = {.direction = direction}}, .channel = channel};
}

// Each edge that doesn't end at a tensix mux makes its router the producer of the channel it lands on.
TEST(ManifestDescribeChip, SetsSiblingProducersFromEdges) {
    std::vector<Router> routers{
        make_router(eth_chan_directions::EAST, {sender_of(eth_chan_directions::WEST)}),
        make_router(eth_chan_directions::WEST),
        make_router(eth_chan_directions::NORTH, {sender_of(eth_chan_directions::EAST)}),
    };
    routers[2].intra_chip_downstream_edges[0][0].through_tensix_mux = true;
    describe_sibling_producers(routers, k_node);

    const auto& west_producer = routers[1].channels.senders[0][0].producer;
    ASSERT_TRUE(west_producer.has_value());
    const RouterRef east{.node = k_node, .key = {.direction = eth_chan_directions::EAST}};
    EXPECT_EQ(std::get<SiblingRouter>(*west_producer).router, east);
    EXPECT_FALSE(routers[0].channels.senders[0][0].producer.has_value());
    EXPECT_FALSE(routers[2].channels.senders[0][0].producer.has_value());
}

// An edge that lands on no channel the chip has, or on a channel that already has a producer, fails.
TEST(ManifestDescribeChip, RejectsAnEdgeItCannotLand) {
    const auto describe = [](std::vector<Router> routers) { describe_sibling_producers(routers, k_node); };
    // No north router
    EXPECT_ANY_THROW(describe({make_router(eth_chan_directions::EAST, {sender_of(eth_chan_directions::NORTH)})}));
    // Another chip's west router
    EXPECT_ANY_THROW(describe(
        {make_router(
             eth_chan_directions::EAST,
             {{.router = {.node = FabricNodeId(MeshId{0}, 4), .key = {.direction = eth_chan_directions::WEST}}}}),
         make_router(eth_chan_directions::WEST)}));
    // Past the west router's channels
    EXPECT_ANY_THROW(describe(
        {make_router(eth_chan_directions::EAST, {sender_of(eth_chan_directions::WEST, 1)}),
         make_router(eth_chan_directions::WEST)}));
    // Two edges landing on one channel
    EXPECT_ANY_THROW(describe(
        {make_router(eth_chan_directions::EAST, {sender_of(eth_chan_directions::WEST)}),
         make_router(eth_chan_directions::NORTH, {sender_of(eth_chan_directions::WEST)}),
         make_router(eth_chan_directions::WEST)}));
    // A channel the local worker feeds
    auto worker_fed = make_router(eth_chan_directions::WEST);
    worker_fed.channels.senders[0][0].producer = Worker{};
    EXPECT_ANY_THROW(
        describe({make_router(eth_chan_directions::EAST, {sender_of(eth_chan_directions::WEST)}), worker_fed}));
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
