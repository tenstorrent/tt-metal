// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Mesh geometry: steps between chips by coordinate, wrapping on a torus axis, and the router that receives from a side
// of a chip. Against the manifest's hand-built facts. No device.

#include <gtest/gtest.h>

#include <optional>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

// make_facts' mesh M0 is one row of two chips, C0 then C1.
const FabricNodeId k_c0{MeshId{0}, 0};
const FabricNodeId k_c1{MeshId{0}, 1};

TEST(DecodeMeshGeometry, StepsToTheNextChipAndStopsAtAnEdgeThatDoesNotWrap) {
    const manifest::ManifestFacts facts = manifest::make_facts();
    const MeshGeometry geometry(facts);

    EXPECT_EQ(geometry.find_chip_coord(k_c1), (MeshCoord{.y = 0, .x = 1}));
    EXPECT_EQ(geometry.find_next_chip(k_c0, eth_chan_directions::EAST), k_c1);
    EXPECT_EQ(geometry.find_next_chip(k_c0, eth_chan_directions::WEST), std::nullopt);
    // One row: north and south go nowhere, and Z isn't a coordinate step.
    EXPECT_EQ(geometry.find_next_chip(k_c0, eth_chan_directions::NORTH), std::nullopt);
    EXPECT_EQ(geometry.find_next_chip(k_c0, eth_chan_directions::Z), std::nullopt);
    EXPECT_EQ(geometry.find_neighbor_directions(k_c0), Routing2DCodec::action_bit(eth_chan_directions::EAST));
}

TEST(DecodeMeshGeometry, StepsAroundATorusAxis) {
    // make_facts_with_every_part's M0 wraps on both axes.
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const MeshGeometry geometry(facts);

    EXPECT_EQ(geometry.find_next_chip(k_c0, eth_chan_directions::WEST), k_c1);
    EXPECT_EQ(geometry.find_next_chip(k_c1, eth_chan_directions::EAST), k_c0);
}

TEST(DecodeMeshGeometry, FindsTheRouterThatReceivesFromASide) {
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const MeshGeometry geometry(facts);

    const std::optional<manifest::RouterRef> east = geometry.find_receiving_router(k_c0, 0, eth_chan_directions::EAST);
    ASSERT_TRUE(east.has_value());
    EXPECT_EQ(east->key.direction, eth_chan_directions::EAST);
    const std::optional<manifest::RouterRef> z = geometry.find_receiving_router(k_c0, 0, eth_chan_directions::Z);
    ASSERT_TRUE(z.has_value());
    EXPECT_EQ(z->key.direction, eth_chan_directions::Z);
    // No router of C0 faces west, and C1 is another rank's chip.
    EXPECT_EQ(geometry.find_receiving_router(k_c0, 0, eth_chan_directions::WEST), std::nullopt);
    EXPECT_EQ(geometry.find_receiving_router(k_c1, 0, eth_chan_directions::WEST), std::nullopt);
}

}  // namespace
}  // namespace tt::tt_fabric::decode
