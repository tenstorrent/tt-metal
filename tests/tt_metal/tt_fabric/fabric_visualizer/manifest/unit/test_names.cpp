// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The keys, paths and enum spellings the manifest is written with, and parsing them back.

#include <gtest/gtest.h>

#include <optional>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::manifest {
namespace {

// The spellings the manifest's readers depend on, one case for each rule.
TEST(ManifestNames, Spellings) {
    // Mesh, chip, and router names.
    EXPECT_EQ(mesh_key(MeshId{0}), "M0");
    EXPECT_EQ(chip_key(7), "C7");
    EXPECT_EQ(router_key({eth_chan_directions::EAST, 0}), "E0");
    EXPECT_EQ(router_key({eth_chan_directions::WEST, 1}), "W1");
    EXPECT_EQ(router_key({eth_chan_directions::NORTH, 2}), "N2");
    EXPECT_EQ(router_key({eth_chan_directions::SOUTH, 3}), "S3");
    EXPECT_EQ(router_key({eth_chan_directions::Z, 0}), "Z0");

    // An enumerator in lower case, and a value with no enumerator as its number.
    EXPECT_EQ(visualizer::lower_enum_name(FabricConfig::FABRIC_2D), "fabric_2d");
    EXPECT_EQ(visualizer::lower_enum_name(static_cast<manifest::ChannelStatus>(200)), "200");

    // A variant alternative's type name in snake case.
    EXPECT_EQ(visualizer::kind_name<manifest::Worker>(), "worker");
    EXPECT_EQ(visualizer::kind_name<manifest::SiblingRouter>(), "sibling_router");
}

// Each key and path parses back to what it was written from, and anything the writer wouldn't write fails.
TEST(ManifestNames, KeysAndPathsParseBack) {
    // Mesh, chip, and router keys.
    EXPECT_EQ(manifest::parse_mesh_key("M12"), MeshId{12});
    EXPECT_EQ(manifest::parse_chip_key("C7"), 7u);
    const manifest::RouterKey key = manifest::parse_router_key("S3");
    EXPECT_EQ(key.direction, eth_chan_directions::SOUTH);
    EXPECT_EQ(key.routing_plane, 3);
    for (const std::string_view bad : {"", "M", "C7", "M07", "M-1", "M1x", "m1"}) {
        EXPECT_ANY_THROW(manifest::parse_mesh_key(bad)) << bad;
    }
    EXPECT_ANY_THROW(manifest::parse_router_key("X0"));
    EXPECT_ANY_THROW(manifest::parse_router_key("E256"));

    // Router paths.
    const FabricNodeId node(MeshId{1}, 7);
    const manifest::RouterRef router{.node = node, .key = {.direction = eth_chan_directions::WEST, .routing_plane = 2}};
    EXPECT_EQ(manifest::router_path(router), "M1/C7/W2");
    const manifest::RouterRef parsed = manifest::parse_router_path("M1/C7/W2");
    EXPECT_EQ(parsed.node, router.node);
    EXPECT_EQ(parsed.key.direction, router.key.direction);
    EXPECT_EQ(parsed.key.routing_plane, router.key.routing_plane);
    for (const std::string_view bad : {"M1/C7", "M1/C7/W2/", "/M1/C7/W2", "M1/C7/W2/E0"}) {
        EXPECT_ANY_THROW(manifest::parse_router_path(bad)) << bad;
    }

    // Sender channel paths.
    const manifest::SenderChannelRef channel{.router = router, .vc = 1, .channel = 3};
    EXPECT_EQ(manifest::sender_channel_path(channel), "M1/C7/W2/channels/senders/vc1/ch3");
    const manifest::SenderChannelRef parsed_channel =
        manifest::parse_sender_channel_path("M1/C7/W2/channels/senders/vc1/ch3");
    EXPECT_EQ(parsed_channel.router, router);
    EXPECT_EQ(parsed_channel.vc, 1u);
    EXPECT_EQ(parsed_channel.channel, 3u);
    for (const std::string_view bad :
         {"M1/C7/W2",
          "M1/C7/W2/channels/receivers/vc1/ch3",
          "M1/C7/W2/channels/senders/vc1",
          "M1/C7/W2/channels/senders/ch3/vc1",
          "M1/C7/W2/channels/senders/vc1/ch3/"}) {
        EXPECT_ANY_THROW(manifest::parse_sender_channel_path(bad)) << bad;
    }

    // An enum's spelling parses back, and a number only where no enumerator names the value.
    EXPECT_EQ(visualizer::parse_lower_enum_name<FabricConfig>("fabric_2d"), FabricConfig::FABRIC_2D);
    EXPECT_EQ(
        visualizer::parse_lower_enum_name<manifest::ChannelStatus>("200"), static_cast<manifest::ChannelStatus>(200));
    EXPECT_EQ(visualizer::parse_lower_enum_name<FabricConfig>("FABRIC_2D"), std::nullopt);
    EXPECT_EQ(visualizer::parse_lower_enum_name<manifest::ChannelStatus>("0"), std::nullopt);
    EXPECT_EQ(visualizer::parse_lower_enum_name<manifest::ChannelStatus>(""), std::nullopt);
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
