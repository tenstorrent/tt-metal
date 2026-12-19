// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How the visualizer's files spell an enum value and a variant alternative's kind (fabric_visualizer_names.hpp),
// parsing an enum's spelling back, and a member's key from a pointer to it (fabric_visualizer_reflect.hpp).

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"

// Types for the spellings' cases. They're in a named namespace, since a kind is spelled from the type's name.
namespace tt::tt_fabric::visualizer::names_test {

enum class Mode : uint8_t { OFF = 0, FABRIC_2D = 1 };

struct Worker {};
struct SiblingRouter {};
struct EDMChannelWorkerLocationInfo {};
struct L1Elements {};
struct HTML {};
struct Routing1D {};
struct Routing2D {};
struct Vc2Domain {};

// A member whose constructor can't run at compile time, as a member the lookup never builds.
struct NodeId {
    NodeId(int mesh, int chip) : mesh(mesh), chip(chip) {}
    int mesh;
    int chip;
};

// Two members of one type, a list of lists, an optional, and a member after one that has no default constructor.
struct Channels {
    NodeId node{0, 0};
    std::vector<std::vector<int>> senders;
    std::vector<std::vector<int>> receivers;
    std::optional<std::string> label;
    uint32_t first = 0;
    uint32_t second = 0;
};

namespace {

// An enumerator in lower case, a value with no enumerator as its number, and a kind in snake case.
TEST(VisualizerNames, Spellings) {
    EXPECT_EQ(lower_enum_name(Mode::FABRIC_2D), "fabric_2d");
    EXPECT_EQ(lower_enum_name(static_cast<Mode>(200)), "200");

    EXPECT_EQ(kind_name<Worker>(), "worker");
    EXPECT_EQ(kind_name<SiblingRouter>(), "sibling_router");
    EXPECT_EQ(kind_name<EDMChannelWorkerLocationInfo>(), "edm_channel_worker_location_info");
    EXPECT_EQ(kind_name<L1Elements>(), "l1_elements");
    EXPECT_EQ(kind_name<HTML>(), "html");
    EXPECT_EQ(kind_name<Routing1D>(), "routing1d");
    EXPECT_EQ(kind_name<Routing2D>(), "routing2d");
    EXPECT_EQ(kind_name<Vc2Domain>(), "vc2_domain");
}

// An enum's spelling parses back, and a number only where no enumerator names the value.
TEST(VisualizerNames, EnumSpellingsParseBack) {
    EXPECT_EQ(parse_lower_enum_name<Mode>("fabric_2d"), Mode::FABRIC_2D);
    EXPECT_EQ(parse_lower_enum_name<Mode>("200"), static_cast<Mode>(200));
    EXPECT_EQ(parse_lower_enum_name<Mode>("0200"), std::nullopt);
    EXPECT_EQ(parse_lower_enum_name<Mode>("FABRIC_2D"), std::nullopt);
    EXPECT_EQ(parse_lower_enum_name<Mode>("0"), std::nullopt);
    EXPECT_EQ(parse_lower_enum_name<Mode>(""), std::nullopt);
}

// A member's key is the reflected name of the member a pointer names, including one of several members of one type.
TEST(VisualizerNames, MemberNameFromAPointer) {
    static_assert(get_member_name<&Channels::node>() == "node");
    static_assert(get_member_name<&Channels::senders>() == "senders");
    static_assert(get_member_name<&Channels::receivers>() == "receivers");
    static_assert(get_member_name<&Channels::label>() == "label");
    static_assert(get_member_name<&Channels::second>() == "second");
    EXPECT_EQ(get_member_name<&Channels::first>(), "first");
}

}  // namespace
}  // namespace tt::tt_fabric::visualizer::names_test
