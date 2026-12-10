// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What describe (fabric_visualizer_describe.hpp) says the serializer writes, on test-only types: each rule's
// description as the TypeScript printer declares it, that what write_json writes matches it, and what the checker
// reports when JSON doesn't. A Serializer that writes its type itself and has no describe() fails the build, so it has
// no test here.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

#include "../support/serialize_checks.hpp"

// Types for the rules' cases. They're in a named namespace, since a kind is spelled from the type's name.
namespace tt::tt_fabric::visualizer::describe_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };

// A type with its own serializer, written as a string, and described as one.
struct Tag {
    uint32_t id = 0;
};

// A type whose serializer writes a string but describes an integer, so its JSON doesn't match its description.
struct Mislabeled {
    uint32_t id = 0;
};

// A type written as its wire type, a string, and so described as one.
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
    std::array<uint32_t, 2> pair{};
    std::vector<bool> bits;
};

struct Choices {
    // 6b, 6c and 6d.
    std::variant<Shade, Empty, Square> named_or_shaped;
    // 6a and 6d.
    std::variant<Tag, Point> written_or_shaped;
};

template <typename T>
struct Holder {
    T held;
};

// A type that holds itself, described once.
struct TreeNode {
    uint32_t id = 0;
    std::vector<TreeNode> children;
};

// A key a list writes, left out of its element's object.
struct ListKey {
    uint32_t value = 0;
};

struct ListEntry {
    ListKey key;
    uint32_t value = 0;
};

struct Keyed {
    Version version;
    // Under any names.
    NamedMembers<Point> points;
    // Under each of Shade's names.
    NamedMembers<uint32_t, Shade> by_shade;
    // Each element without the key the names stand for.
    NamedMembers<ListEntry> entries;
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

// Two types reflect names Twin.
struct HoldsTwins {
    first::Twin first;
    second::Twin second;
};

}  // namespace tt::tt_fabric::visualizer::describe_test

namespace tt::tt_fabric::visualizer {

template <>
struct Serializer<describe_test::Tag> {
    static SerializedJson to_json(const describe_test::Tag& tag) { return "tag" + std::to_string(tag.id); }
    static TypeDescription describe(TypeDefinitions& /*definitions*/) { return TypeDescription::make_string(); }
};

template <>
struct Serializer<describe_test::Mislabeled> {
    static SerializedJson to_json(const describe_test::Mislabeled& value) { return "m" + std::to_string(value.id); }
    static TypeDescription describe(TypeDefinitions& /*definitions*/) { return TypeDescription::make_integer(); }
};

template <>
struct Serializer<describe_test::Version> {
    using Wire = std::string;
    static Wire to_wire(const describe_test::Version& version) { return std::to_string(version.major); }
};

template <>
inline constexpr bool is_written_by_list_v<describe_test::ListKey> = true;

namespace describe_test {
namespace {

using serialize_checks::expect_written_as_described;

// T's description, as the TypeScript printer declares it, with the root named Root.
template <typename T>
std::string make_declarations() {
    return make_typescript_declarations(describe_type<T>(), "Root");
}

// Where `json_text` differs from T's description.
template <typename T>
std::vector<std::string> find_mismatches_with(std::string_view json_text) {
    const DescribedType described = describe_type<T>();
    return find_description_mismatches(SerializedJson::parse(json_text), described.root, described.definitions);
}

TEST(Describe, IntegersBoolsTextAndEnums) {
    EXPECT_EQ(
        make_declarations<Scalars>(),
        "export interface Scalars {\n"
        "    flag: boolean;\n"
        "    small: number;\n"
        "    signed_value: number;\n"
        "    text: string;\n"
        "    view: string;\n"
        "    shade: \"light\" | \"dark_grey\" | `${number}`;\n"
        "}\n"
        "\n"
        "export type Root = Scalars;\n");
}

TEST(Describe, OptionalsVectorsAndArrays) {
    EXPECT_EQ(
        make_declarations<Containers>(),
        "export interface Containers {\n"
        "    maybe: Point | null;\n"
        "    points: Point[];\n"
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

TEST(Describe, VariantsByTheirAlternativesRules) {
    EXPECT_EQ(
        make_declarations<Choices>(),
        "export interface Choices {\n"
        "    named_or_shaped: \"light\" | \"dark_grey\" | `${number}` | \"empty\" | "
        "{ kind: \"square\"; side: number; };\n"
        "    written_or_shaped: string | { kind: \"point\"; x: number; y: number; };\n"
        "}\n"
        "\n"
        "export type Root = Choices;\n");
}

// A wire type is described as its wire type, NamedMembers as an object under any names, or under each of its key enum's
// names, and an element with a member the names stand for as a definition without that member.
TEST(Describe, WireTypesAndNamedMembers) {
    EXPECT_EQ(
        make_declarations<Keyed>(),
        "export interface Keyed {\n"
        "    version: string;\n"
        "    points: Record<string, Point>;\n"
        "    by_shade: { light: number; dark_grey: number; };\n"
        "    entries: Record<string, ListEntry>;\n"
        "}\n"
        "\n"
        "export interface Point {\n"
        "    x: number;\n"
        "    y: number;\n"
        "}\n"
        "\n"
        "export interface ListEntry {\n"
        "    value: number;\n"
        "}\n"
        "\n"
        "export type Root = Keyed;\n");
}

TEST(Describe, StructsAreDefinitionsInTheOrderTheWalkReachesThem) {
    EXPECT_EQ(
        make_declarations<Outer>(),
        "export interface Outer {\n"
        "    zeta: number;\n"
        "    inner: Inner;\n"
        "    alpha: string;\n"
        "}\n"
        "\n"
        "export interface Inner {\n"
        "    flag: boolean;\n"
        "}\n"
        "\n"
        "export type Root = Outer;\n");
}

TEST(Describe, StructUsedTwiceIsOneDefinition) {
    const DescribedType described = describe_type<Containers>();
    ASSERT_EQ(described.definitions.get_definitions().size(), 2);
    EXPECT_EQ(described.definitions.get_definitions()[1].name, "Point");
}

TEST(Describe, TypeThatHoldsItselfIsOneDefinition) {
    EXPECT_EQ(
        make_declarations<TreeNode>(),
        "export interface TreeNode {\n"
        "    id: number;\n"
        "    children: TreeNode[];\n"
        "}\n"
        "\n"
        "export type Root = TreeNode;\n");
}

TEST(Describe, TemplateInstanceIsNamedByItsArguments) {
    EXPECT_EQ(make_definition_name<Holder<Point>>(), "HolderOfPoint");
    EXPECT_EQ(make_definition_name<Holder<Holder<Shade>>>(), "HolderOfHolderOfShade");
    EXPECT_EQ(make_definition_name<Holder<uint32_t>>(), "HolderOfUnsignedInt");
}

TEST(Describe, MemberAListWritesIsLeftOut) {
    TypeDefinitions definitions;
    const std::vector<MemberDescription> members = describe_struct_members<ListEntry>(definitions);
    ASSERT_EQ(members.size(), 1);
    EXPECT_EQ(members[0].name, "value");
}

TEST(Describe, TwoTypesWithOneNameFail) {
    std::string error;
    try {
        (void)describe_type<HoldsTwins>();
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    EXPECT_NE(error.find("two types are both named Twin"), std::string::npos) << error;
}

TEST(Describe, WhatWriteJsonWritesMatchesItsDescription) {
    expect_written_as_described(Scalars{.flag = true, .small = 7, .signed_value = -3, .text = "t", .view = "v"});
    // A value no enumerator names is written as its number.
    expect_written_as_described(Scalars{.shade = static_cast<Shade>(7)});
    expect_written_as_described(Containers{.maybe = Point{.x = 1, .y = 2}, .points = {{}, {}}, .bits = {true, false}});
    expect_written_as_described(Containers{});
    for (const auto& named_or_shaped :
         {std::variant<Shade, Empty, Square>(Shade::DARK_GREY),
          std::variant<Shade, Empty, Square>(Empty{}),
          std::variant<Shade, Empty, Square>(Square{.side = 4})}) {
        expect_written_as_described(Choices{.named_or_shaped = named_or_shaped, .written_or_shaped = Tag{.id = 1}});
    }
    expect_written_as_described(Choices{.written_or_shaped = Point{.x = 1, .y = 2}});
    expect_written_as_described(TreeNode{.id = 1, .children = {TreeNode{.id = 2, .children = {TreeNode{.id = 3}}}}});
    expect_written_as_described(Holder<Point>{.held = {.x = 1}});
    expect_written_as_described(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"});
    expect_written_as_described(Keyed{
        .version = {.major = 2},
        .points = {.members = {{"a", Point{.x = 1}}, {"b", Point{}}}},
        .by_shade = {.members = {{"light", 1}, {"dark_grey", 2}}},
        .entries = {.members = {{"first", ListEntry{.value = 3}}}}});
}

TEST(Describe, MismatchesNameWhereTheyAre) {
    EXPECT_EQ(
        find_mismatches_with<Outer>(R"({"zeta": "z", "inner": {"flag": 1}, "extra": true})"),
        (std::vector<std::string>{
            R"(/zeta is "z", not an integer)",
            "/inner/flag is 1, not a boolean",
            "/alpha is missing",
            "/extra is a key no member has"}));
    EXPECT_EQ(
        find_mismatches_with<Containers>(R"({"maybe": null, "points": [{"x": 1}], "pair": [1], "bits": [true]})"),
        (std::vector<std::string>{"/points/0/y is missing", "/pair is [1], not an array of 2 elements"}));
    EXPECT_EQ(
        find_mismatches_with<Scalars>(
            R"({"flag": true, "small": 1, "signed_value": 1, "text": "", "view": "", "shade": "purple"})"),
        (std::vector<std::string>{R"(/shade is "purple", not one of light, dark_grey, or a number as a string)"}));
    EXPECT_EQ(
        find_mismatches_with<Choices>(R"({"named_or_shaped": "square", "written_or_shaped": {"kind": "circle"}})"),
        (std::vector<std::string>{
            R"(/named_or_shaped is "square", not one of 3 alternatives)",
            R"(/written_or_shaped is {"kind":"circle"}, not one of 2 alternatives)"}));
    EXPECT_EQ(
        find_mismatches_with<Keyed>(
            R"({"version": "1", "points": {"a": {"x": 1}}, "by_shade": {"light": 1}, "entries": []})"),
        (std::vector<std::string>{
            "/points/a/y is missing", "/by_shade/dark_grey is missing", "/entries is [], not an object"}));
}

// The check is what keeps a Serializer's describe() honest: one that says something its to_json doesn't write fails.
TEST(Describe, DescriptionItsSerializerDoesntWriteFails) {
    const DescribedType described = describe_type<Mislabeled>();
    EXPECT_EQ(
        find_description_mismatches(write_json(Mislabeled{.id = 1}), described.root, described.definitions),
        std::vector<std::string>{R"(/ is "m1", not an integer)"});
}

// A root that isn't a definition is declared as a type of its own.
TEST(Describe, RootThatIsntAStructIsAType) {
    EXPECT_EQ(make_declarations<NamedMembers<uint32_t>>(), "export type Root = Record<string, number>;\n");
}

}  // namespace
}  // namespace describe_test
}  // namespace tt::tt_fabric::visualizer
