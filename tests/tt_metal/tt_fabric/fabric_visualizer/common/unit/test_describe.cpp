// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Direct TypeScript emission from Rule<T>::emit_ts (fabric_visualizer_serialize.hpp) on test-only types.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <exception>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

namespace tt::tt_fabric::visualizer::describe_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };

struct Version {
    uint32_t major = 0;
};

struct Empty {};

struct Point {
    uint32_t x = 0;
    uint32_t y = 0;
};

struct Square {
    uint32_t side = 0;
};

struct Inner {
    bool flag = false;
};

// Members in an order that isn't alphabetical, so the test sees declaration order kept.
struct Outer {
    uint32_t zeta = 0;
    Inner inner;
    std::string alpha;
};

struct Scalars {
    bool flag = false;
    uint8_t small = 0;
    int32_t signed_value = 0;
    std::string text;
    std::string_view view;
    Shade shade = Shade::LIGHT;
};

struct Containers {
    std::optional<Point> maybe;
    std::vector<Point> points;
    std::vector<std::optional<uint32_t>> maybe_numbers;
    std::array<uint32_t, 2> pair{};
    std::vector<bool> bits;
};

struct Maps {
    Version version;
    std::map<std::string, Point> points;
    ByEnum<Shade, uint32_t> by_shade;
};

struct Choices {
    std::variant<Shade, Empty, Square> named_or_shaped;
    std::variant<Version, std::vector<uint32_t>, Point> value_list_or_shaped;
};

template <typename T>
struct Holder {
    T held;
};

struct TreeNode {
    uint32_t id = 0;
    std::vector<TreeNode> children;
};

namespace first {
struct Twin {
    uint32_t x = 0;
};
}  // namespace first

namespace second {
struct Twin {
    bool y = false;
};
}  // namespace second

struct HoldsTwins {
    first::Twin first;
    second::Twin second;
};

struct Layout {
    struct Channel {
        uint32_t base = 0;
    };
};

}  // namespace tt::tt_fabric::visualizer::describe_test

namespace tt::tt_fabric::visualizer {

template <>
struct Serializer<describe_test::Version> {
    using Wire = std::string;
    static Wire to_wire(const describe_test::Version& version) { return std::to_string(version.major); }
};

template <>
struct TsName<describe_test::Layout::Channel> {
    static constexpr std::string_view value = "LayoutChannel";
};

namespace describe_test {
namespace {

TEST(EmitTs, IntegersBoolsTextAndNamedEnums) {
    EXPECT_EQ(
        emit_ts<Scalars>("Root"),
        "export interface Scalars {\n"
        "    flag: boolean;\n"
        "    small: number;\n"
        "    signed_value: number;\n"
        "    text: string;\n"
        "    view: string;\n"
        "    shade: Shade;\n"
        "}\n"
        "\n"
        "export type Shade = \"light\" | \"dark_grey\";\n"
        "\n"
        "export type Root = Scalars;\n");
}

TEST(EmitTs, OptionalsVectorsAndArrays) {
    EXPECT_EQ(
        emit_ts<Containers>("Root"),
        "export interface Containers {\n"
        "    maybe: Point | null;\n"
        "    points: Point[];\n"
        "    maybe_numbers: (number | null)[];\n"
        "    pair: number[];\n"
        "    bits: boolean[];\n"
        "}\n"
        "\n"
        "export interface Point {\n"
        "    x: number;\n"
        "    y: number;\n"
        "}\n"
        "\n"
        "export type Root = Containers;\n");
}

TEST(EmitTs, WireTypesStringMapsAndByEnum) {
    EXPECT_EQ(
        emit_ts<Maps>("Root"),
        "export interface Maps {\n"
        "    version: string;\n"
        "    points: Record<string, Point>;\n"
        "    by_shade: Record<Shade, number>;\n"
        "}\n"
        "\n"
        "export interface Point {\n"
        "    x: number;\n"
        "    y: number;\n"
        "}\n"
        "\n"
        "export type Shade = \"light\" | \"dark_grey\";\n"
        "\n"
        "export type Root = Maps;\n");
}

TEST(EmitTs, VariantsByTheirAlternativesRules) {
    EXPECT_EQ(
        emit_ts<Choices>("Root"),
        "export interface Choices {\n"
        "    named_or_shaped: Shade | \"empty\" | { kind: \"square\"; side: number; };\n"
        "    value_list_or_shaped: string | number[] | { kind: \"point\"; x: number; y: number; };\n"
        "}\n"
        "\n"
        "export type Shade = \"light\" | \"dark_grey\";\n"
        "\n"
        "export type Root = Choices;\n");
}

TEST(EmitTs, StructsAreDefinitionsInFirstReachedOrder) {
    EXPECT_EQ(
        emit_ts<Outer>("Outer"),
        "export interface Outer {\n"
        "    zeta: number;\n"
        "    inner: Inner;\n"
        "    alpha: string;\n"
        "}\n"
        "\n"
        "export interface Inner {\n"
        "    flag: boolean;\n"
        "}\n");
}

TEST(EmitTs, TypeThatHoldsItselfIsOneDefinition) {
    EXPECT_EQ(
        emit_ts<TreeNode>("TreeNode"),
        "export interface TreeNode {\n"
        "    id: number;\n"
        "    children: TreeNode[];\n"
        "}\n");
}

TEST(EmitTs, TemplateInstanceIsNamedByItsArguments) {
    EXPECT_EQ(
        emit_ts<Holder<Point>>("Root"),
        "export interface HolderOfPoint {\n"
        "    held: Point;\n"
        "}\n"
        "\n"
        "export interface Point {\n"
        "    x: number;\n"
        "    y: number;\n"
        "}\n"
        "\n"
        "export type Root = HolderOfPoint;\n");
}

TEST(EmitTs, TwoTypesWithOneNameFail) {
    std::string error;
    try {
        (void)emit_ts<HoldsTwins>("Root");
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    EXPECT_NE(error.find("two types are both named Twin"), std::string::npos) << error;
}

TEST(EmitTs, TsNameOverridesNestedAndTemplateArgumentNames) {
    EXPECT_EQ(
        emit_ts<Holder<Layout::Channel>>("Root"),
        "export interface HolderOfLayoutChannel {\n"
        "    held: LayoutChannel;\n"
        "}\n"
        "\n"
        "export interface LayoutChannel {\n"
        "    base: number;\n"
        "}\n"
        "\n"
        "export type Root = HolderOfLayoutChannel;\n");
}

TEST(EmitTs, RootThatIsntAStructIsAType) {
    EXPECT_EQ((emit_ts<std::map<std::string, uint32_t>>("Root")), "export type Root = Record<string, number>;\n");
}

}  // namespace
}  // namespace describe_test
}  // namespace tt::tt_fabric::visualizer
