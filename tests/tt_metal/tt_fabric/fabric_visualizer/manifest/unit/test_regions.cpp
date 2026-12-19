// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The region walk and the paths it gives: each region comes typed and at its JSON pointer, and each part of its path
// reads back to what the walk wrote.

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../support/manifest_checks.hpp"
#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

TEST(ManifestRegions, MinimalFactsPathsHold) { expect_region_paths_hold(make_facts()); }

TEST(ManifestRegions, EveryPartPathsHold) { expect_region_paths_hold(make_facts_with_every_part()); }

// Each format_ function's part reads back through its find_ function, from a whole region path.
TEST(ManifestRegions, PathPartsReadBack) {
    const std::string vc_member = format_fields_member_region_path(format_vc_region_path(2), 0, "x");
    EXPECT_EQ(vc_member, "vcs/vc2/fields/erisc0/x");
    EXPECT_EQ(find_region_path_vc(vc_member), 2u);
    EXPECT_EQ(find_region_path_erisc(vc_member), 0u);
    EXPECT_EQ(find_region_path_channel(vc_member), std::nullopt);
    EXPECT_EQ(find_region_path_edge(vc_member), std::nullopt);

    const RegionPathChannel receiver{.is_receiver = true, .vc = 1, .channel = 3};
    const std::string receiver_path = format_channel_region_path(receiver);
    EXPECT_EQ(receiver_path, "vcs/vc1/receivers/ch3");
    EXPECT_EQ(find_region_path_vc(receiver_path + "/ring_buffer"), 1u);
    EXPECT_EQ(find_region_path_channel(receiver_path + "/ring_buffer"), receiver);

    const RegionPathChannel sender{.is_receiver = false, .vc = 0, .channel = 2};
    const std::string sender_member = format_fields_member_region_path(format_channel_region_path(sender), 1, "x");
    EXPECT_EQ(sender_member, "vcs/vc0/senders/ch2/fields/erisc1/x");
    EXPECT_EQ(find_region_path_vc(sender_member), 0u);
    EXPECT_EQ(find_region_path_channel(sender_member), sender);
    EXPECT_EQ(find_region_path_erisc(sender_member), 1u);
    EXPECT_EQ(find_region_path_edge(sender_member), std::nullopt);

    const RegionPathEdge edge{.vc = 1, .number = 2};
    const std::string edge_member = format_fields_member_region_path(format_edge_region_path(edge), 0, "free_slots");
    EXPECT_EQ(edge_member, "vcs/vc1/intra_chip_downstream_edges/edge2/fields/erisc0/free_slots");
    EXPECT_EQ(find_region_path_vc(edge_member), 1u);
    EXPECT_EQ(find_region_path_edge(edge_member), edge);
    EXPECT_EQ(find_region_path_erisc(edge_member), 0u);
    EXPECT_EQ(find_region_path_channel(edge_member), std::nullopt);

    const std::string router_member = format_fields_member_region_path("", 2, "edm_status");
    EXPECT_EQ(router_member, "fields/erisc2/edm_status");
    EXPECT_EQ(find_region_path_vc(router_member), std::nullopt);
    EXPECT_EQ(find_region_path_erisc(router_member), 2u);
}

// A path without a part, or with one the writer wouldn't write, gives null for it.
TEST(ManifestRegions, PathPartsAbsent) {
    for (const std::string_view path :
         {"credit_counters/to_sender_ack",
          "leftover_l1",
          "fields/erisc0/edm_status",
          "vcs",
          "vcs/vc01/fields/erisc0/x",
          "vcs/ch0/fields/erisc0/x"}) {
        EXPECT_EQ(find_region_path_vc(path), std::nullopt) << path;
    }
    for (const std::string_view path :
         {"credit_counters/to_sender_ack",
          "leftover_l1",
          "fields/erisc0/edm_status",
          "vcs/vc0/senders",
          "vcs/vc0/workers/ch0/ring_buffer",
          "vcs/vc01/senders/ch0/ring_buffer",
          "vcs/senders/vc0/ch0/ring_buffer"}) {
        EXPECT_EQ(find_region_path_channel(path), std::nullopt) << path;
    }
    for (const std::string_view path :
         {"credit_counters/to_sender_ack",
          "vcs/vc0/intra_chip_downstream_edges",
          "vcs/vc0/intra_chip_downstream_edges/e1/fields",
          "vcs/vc0/senders/ch0/fields/erisc0/x"}) {
        EXPECT_EQ(find_region_path_edge(path), std::nullopt) << path;
    }
    for (const std::string_view path :
         {"credit_counters/to_sender_ack",
          "leftover_l1",
          "vcs/vc0/senders/ch0/ring_buffer",
          "fields/erisc/x",
          "fields/erisc0",
          "fields/core0/x"}) {
        EXPECT_EQ(find_region_path_erisc(path), std::nullopt) << path;
    }
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
