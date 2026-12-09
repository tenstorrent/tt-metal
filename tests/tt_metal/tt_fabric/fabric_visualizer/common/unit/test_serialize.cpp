// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The serializer's generic rules (fabric_visualizer_serialize.hpp), written and read back, on test-only types: each
// rule's writing, reading back what it wrote, and what a read refuses. A type no rule covers fails the build (rule 9),
// so it has no test here. The manifest's own serializers are tested with the manifest.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

#include "../support/serialize_checks.hpp"

// Types for the rules' cases. They're in a named namespace, since a kind is spelled from the type's name.
namespace tt::tt_fabric::visualizer::serialize_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };
enum class Size : uint8_t { SMALL, LARGE };
// Shares LIGHT with Shade, so a variant of the two can't tell which a name means.
enum class Tone : uint8_t { LIGHT };

// A type with its own serializer, written as a string instead of its members.
struct Tag {
    uint32_t id = 0;
};

// A type written as its wire type, a string such as "1.2".
struct Version {
    uint32_t major = 0;
    uint32_t minor = 0;
    bool operator==(const Version&) const = default;
};

struct Empty {
    bool operator==(const Empty&) const = default;
};

struct Point {
    uint32_t x = 0;
    uint32_t y = 0;
    bool operator==(const Point&) const = default;
};

struct SquareShape {
    uint32_t side = 0;
};

struct Inner {
    bool flag = false;
    bool operator==(const Inner&) const = default;
};

// Members in an order that isn't alphabetical, so the test sees declaration order kept.
struct Outer {
    uint32_t zeta = 0;
    Inner inner;
    std::string alpha;
    bool operator==(const Outer&) const = default;
};

}  // namespace tt::tt_fabric::visualizer::serialize_test

namespace tt::tt_fabric::visualizer {

template <>
struct Serializer<serialize_test::Tag> {
    static SerializedJson to_json(const serialize_test::Tag& tag) { return "tag" + std::to_string(tag.id); }
};

template <>
struct Serializer<serialize_test::Version> {
    using Wire = std::string;

    static Wire to_wire(const serialize_test::Version& version) {
        return std::to_string(version.major) + "." + std::to_string(version.minor);
    }

    static serialize_test::Version from_wire(const Wire& text, const JsonValueReader& value) {
        const size_t dot = text.find('.');
        if (dot == std::string::npos || dot == 0 || dot + 1 == text.size() ||
            text.find_first_not_of("0123456789.") != std::string::npos ||
            text.find('.', dot + 1) != std::string::npos) {
            value.fail("is \"{}\", not a version such as 1.2", text);
        }
        return {
            .major = static_cast<uint32_t>(std::stoul(text.substr(0, dot))),
            .minor = static_cast<uint32_t>(std::stoul(text.substr(dot + 1)))};
    }
};

namespace serialize_test {
namespace {

using serialize_checks::expect_json;
using serialize_checks::expect_read_fails_with;
using serialize_checks::expect_reads_back;
using serialize_checks::read_back;

// Rule 1: a serializer wins over the rules that would otherwise apply, here rule 8's members.
TEST(Serialize, UsesATypesSerializer) { expect_json(write_json(Tag{.id = 3}), R"("tag3")"); }

// Rule 1, a Serializer's wire form: the type is written and read as its wire type, and a from_wire failure names where
// the value is.
TEST(Serialize, WritesAndReadsATypeAsItsWireType) {
    expect_json(write_json(Version{.major = 1, .minor = 2}), R"("1.2")");
    expect_reads_back(Version{.major = 3, .minor = 14});
    expect_read_fails_with<std::vector<Version>>(R"(["1.2", "3"])", R"(Test: /1 is "3", not a version such as 1.2)");
    expect_read_fails_with<std::vector<Version>>("[12]", "Test: /0 is 12, not a string");
}

// Rule 2: integers, bool and text as they are. uint8_t is a number, not a character.
TEST(Serialize, WritesScalarsAsTheyAre) {
    expect_json(write_json(uint32_t{4096}), "4096");
    expect_json(write_json(uint64_t{0x123456789}), "4886718345");
    expect_json(write_json(int32_t{-1}), "-1");
    expect_json(write_json(uint8_t{7}), "7");
    expect_json(write_json(true), "true");
    expect_json(write_json(std::string("text")), R"("text")");
    expect_json(write_json(std::string_view("view")), R"("view")");
}

// Rule 3: an enum by lower_enum_name.
TEST(Serialize, WritesAnEnumByName) {
    expect_json(write_json(Shade::LIGHT), R"("light")");
    expect_json(write_json(Shade::DARK_GREY), R"("dark_grey")");
}

// Rule 4: an optional's value, or null.
TEST(Serialize, WritesAnOptionalAsItsValueOrNull) {
    expect_json(write_json(std::optional<uint32_t>{5}), "5");
    expect_json(write_json(std::optional<uint32_t>{}), "null");
    expect_json(write_json(std::optional<Point>{Point{.x = 1, .y = 2}}), R"({"x": 1, "y": 2})");
}

// Rule 5: vectors and std::arrays as arrays, of whatever their elements are written as.
TEST(Serialize, WritesSequencesAsArrays) {
    expect_json(write_json(std::vector<uint32_t>{}), "[]");
    expect_json(write_json(std::vector<Shade>{Shade::LIGHT, Shade::DARK_GREY}), R"(["light", "dark_grey"])");
    expect_json(write_json(std::array<uint32_t, 2>{1, 2}), "[1, 2]");
    expect_json(write_json(std::vector<std::optional<uint32_t>>{1, std::nullopt}), "[1, null]");
    expect_json(write_json(std::vector<std::vector<uint32_t>>{{1}, {}}), "[[1], []]");
    expect_json(write_json(std::vector<bool>{true, false}), "[true, false]");
}

// Rule 6: a variant writes the alternative it holds, by the first of 6a to 6d that fits.
TEST(Serialize, WritesAVariantsAlternative) {
    using Holder = std::variant<Tag, Shade, Size, Empty, Point>;
    // 6a: an alternative with a serializer.
    expect_json(write_json(Holder{Tag{.id = 1}}), R"("tag1")");
    // 6b: an enum, by its name alone.
    expect_json(write_json(Holder{Shade::DARK_GREY}), R"("dark_grey")");
    expect_json(write_json(Holder{Size::LARGE}), R"("large")");
    // 6c: an empty struct, by its kind_name.
    expect_json(write_json(Holder{Empty{}}), R"("empty")");
    // 6d: another struct, as its kind_name and its members.
    expect_json(write_json(Holder{Point{.x = 3, .y = 4}}), R"({"kind": "point", "x": 3, "y": 4})");
}

// 6c and 6d spell a type's name in snake case.
TEST(Serialize, SpellsAKindInSnakeCase) {
    expect_json(
        write_json(std::variant<SquareShape>{SquareShape{.side = 2}}), R"({"kind": "square_shape", "side": 2})");
}

// Rule 7: NamedMembers as an object keyed by its names, in their order. With a key enum, its names are the enum's, and
// writing anything else fails, as do two members with one name.
TEST(Serialize, WritesNamedMembersInOrder) {
    expect_json(write_json(NamedMembers<uint32_t>{.members = {{"zebra", 2}, {"ant", 1}}}), R"({"zebra": 2, "ant": 1})");
    expect_json(write_json(NamedMembers<Point>{}), "{}");
    expect_json(
        write_json(
            NamedMembers<std::optional<uint32_t>, Shade>{.members = {{"light", std::nullopt}, {"dark_grey", 7}}}),
        R"({"light": null, "dark_grey": 7})");

    EXPECT_ANY_THROW(write_json(NamedMembers<uint32_t>{.members = {{"ant", 1}, {"ant", 2}}}));
    EXPECT_ANY_THROW(write_json(NamedMembers<uint32_t, Shade>{.members = {{"light", 1}}}));
    EXPECT_ANY_THROW(write_json(NamedMembers<uint32_t, Shade>{.members = {{"dark_grey", 1}, {"light", 2}}}));
}

// Rule 8: a struct as an object of its members, in declaration order, with nested structs as nested objects.
TEST(Serialize, WritesAStructsMembersInOrder) {
    expect_json(
        write_json(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"}),
        R"({"zeta": 1, "inner": {"flag": true}, "alpha": "a"})");
    expect_json(write_json(Empty{}), "{}");
}

// ============ Reading ============

using Holder = std::variant<Shade, Size, Empty, Point>;

// Rules 2 to 8 from the serializer's rules, for each type it writes.
TEST(Serialize, ReadsBackWhatItWrites) {
    expect_reads_back(uint32_t{4096});
    expect_reads_back(uint64_t{0x123456789});
    expect_reads_back(int32_t{-1});
    expect_reads_back(uint8_t{7});
    expect_reads_back(true);
    expect_reads_back(std::string("text"));
    expect_reads_back(Shade::DARK_GREY);
    expect_reads_back(std::optional<Point>{Point{.x = 1, .y = 2}});
    expect_reads_back(std::optional<Point>{});
    expect_reads_back(std::vector<std::vector<uint32_t>>{{1}, {}});
    expect_reads_back(std::array<uint32_t, 2>{1, 2});
    expect_reads_back(std::vector<bool>{true, false});
    expect_reads_back(Holder{Shade::LIGHT});
    expect_reads_back(Holder{Size::LARGE});
    expect_reads_back(Holder{Empty{}});
    expect_reads_back(Holder{Point{.x = 3, .y = 4}});
    expect_reads_back(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"});
}

// NamedMembers read back in the object's order; with a key enum, each of its names must be there.
TEST(Serialize, ReadsBackNamedMembers) {
    const NamedMembers<Point> points{.members = {{"b", Point{.x = 1}}, {"a", Point{.y = 2}}}};
    EXPECT_EQ(read_back<NamedMembers<Point>>(write_json(points)).members, points.members);
    const NamedMembers<uint32_t, Shade> by_shade{.members = {{"light", 1}, {"dark_grey", 2}}};
    EXPECT_EQ((read_back<NamedMembers<uint32_t, Shade>>(write_json(by_shade)).members), by_shade.members);

    expect_read_fails_with<NamedMembers<uint32_t, Shade>>(R"({"light": 1})", "Test: /dark_grey is missing");
    expect_read_fails_with<NamedMembers<uint32_t, Shade>>(
        R"({"light": 1, "dark_grey": 2, "pale": 3})", "Test: the top level has keys this reader doesn't read: /pale");
    expect_read_fails_with<NamedMembers<uint32_t>>(R"({"a": "1"})", R"(Test: /a is "1", not an unsigned integer)");
}

// A struct's or a struct alternative's members out of an object that holds other keys too, as a field holds its
// category beside its content.
TEST(Serialize, TakesMembersOutOfALargerObject) {
    const SerializedJson json = SerializedJson::parse(R"({"category": "light", "kind": "point", "x": 3, "y": 4})");
    const auto [shade, holder] = JsonValueReader(json, "Test").read_object([](auto& object) {
        const Shade category = read_json<Shade>(object.take("category"));
        return std::pair{category, take_struct_members<Holder>(object)};
    });
    EXPECT_EQ(shade, Shade::LIGHT);
    EXPECT_EQ(holder, (Holder{Point{.x = 3, .y = 4}}));
}

// Every member's key must be there, and a key no member reads fails.
TEST(Serialize, FailsOnAMissingOrUnreadKey) {
    expect_read_fails_with<Outer>(R"({"zeta": 1, "inner": {"flag": true}})", "Test: /alpha is missing");
    expect_read_fails_with<Outer>(
        R"({"zeta": 1, "inner": {"flag": true, "extra": 0}, "alpha": "a"})",
        "Test: /inner has keys this reader doesn't read: /inner/extra");
}

TEST(Serialize, FailsOnAValueOfTheWrongType) {
    expect_read_fails_with<Outer>(
        R"({"zeta": "1", "inner": {"flag": true}, "alpha": "a"})", R"(Test: /zeta is "1", not an unsigned integer)");
    expect_read_fails_with<std::vector<uint32_t>>(R"({"0": 1})", "Test: the top level is");
}

TEST(Serialize, FailsOnANameItCannotRead) {
    expect_read_fails_with<std::vector<Shade>>(R"(["pale"])", R"(Test: /0 is "pale", which names no Shade)");
    expect_read_fails_with<std::vector<Holder>>(
        R"(["huge"])", R"(Test: /0 is "huge", which names no Shade or Size or Empty or Point)");
    expect_read_fails_with<std::vector<Holder>>(
        R"([{"kind": "circle"}])", R"(Test: /0/kind is "circle", which names no Shade or Size or Empty or Point)");
    expect_read_fails_with<std::vector<std::variant<Shade, Tone>>>(
        R"(["light"])", R"(Test: /0 is "light", which more than one of Shade or Tone name)");
}

TEST(Serialize, FailsOnAnArrayOfTheWrongLength) {
    expect_read_fails_with<std::array<uint32_t, 2>>("[1]", "Test: the top level holds 1 elements, not 2");
    expect_read_fails_with<std::array<uint32_t, 2>>("[1, 2, 3]", "Test: /2 is past the 2 elements the array holds");
}

}  // namespace
}  // namespace serialize_test
}  // namespace tt::tt_fabric::visualizer
