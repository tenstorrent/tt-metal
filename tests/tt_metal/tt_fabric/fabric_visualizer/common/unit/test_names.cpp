// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How the visualizer's files spell an enum value and a variant alternative's kind (fabric_visualizer_names.hpp), and
// parsing an enum's spelling back.

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"

// Types for the spellings' cases. They're in a named namespace, since a kind is spelled from the type's name.
namespace tt::tt_fabric::visualizer::names_test {

enum class Mode : uint8_t { OFF = 0, FABRIC_2D = 1 };

struct Worker {};
struct SiblingRouter {};

namespace {

// An enumerator in lower case, a value with no enumerator as its number, and a kind in snake case.
TEST(VisualizerNames, Spellings) {
    EXPECT_EQ(lower_enum_name(Mode::FABRIC_2D), "fabric_2d");
    EXPECT_EQ(lower_enum_name(static_cast<Mode>(200)), "200");

    EXPECT_EQ(kind_name<Worker>(), "worker");
    EXPECT_EQ(kind_name<SiblingRouter>(), "sibling_router");
}

// An enum's spelling parses back, and a number only where no enumerator names the value.
TEST(VisualizerNames, EnumSpellingsParseBack) {
    EXPECT_EQ(parse_lower_enum_name<Mode>("fabric_2d"), Mode::FABRIC_2D);
    EXPECT_EQ(parse_lower_enum_name<Mode>("200"), static_cast<Mode>(200));
    EXPECT_EQ(parse_lower_enum_name<Mode>("FABRIC_2D"), std::nullopt);
    EXPECT_EQ(parse_lower_enum_name<Mode>("0"), std::nullopt);
    EXPECT_EQ(parse_lower_enum_name<Mode>(""), std::nullopt);
}

}  // namespace
}  // namespace tt::tt_fabric::visualizer::names_test
