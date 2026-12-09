// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The serializer's generic rules (fabric_visualizer_serialize.hpp), written and read back, on test-only types: each
// rule's writing, reading back what it wrote, and what a read refuses. A type no rule covers fails the build (rule 10),
// so it has no test here. The manifest's own serializers are tested with the manifest.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

#include "../support/serialize_checks.hpp"

// Types for the rules' cases. They're in a named namespace, since a kind is spelled from the type's name.
namespace tt::tt_fabric::visualizer::serialize_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };
enum class Size : uint8_t { SMALL, LARGE };
// Shares LIGHT with Shade, so a variant of the two can't tell which a name means.
enum class Tone : uint8_t { LIGHT };

// A write-only Serializer (no from_wire).
struct Tag {
    uint32_t id = 0;
};

// A round-trip Serializer written as a string such as "1.2".
struct Version {
    uint32_t major = 0;
    uint32_t minor = 0;
    bool operator==(const Version&) const = default;
};

struct Empty {
    bool operator==(const Empty&) const = default;
};

// A member that holds JSON something else wrote.
struct HeldJson {
    SerializedJson value;
};

struct Point {
    uint32_t x = 0;
    uint32_t y = 0;
    bool operator==(const Point&) const = default;
};

struct SquareShape {
    uint32_t side = 0;
    bool operator==(const SquareShape&) const = default;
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
    using Wire = std::string;
    static Wire to_wire(const serialize_test::Tag& tag) { return "tag" + std::to_string(tag.id); }
};

template <>
struct Serializer<serialize_test::Version> {
    using Wire = std::string;

    static Wire to_wire(const serialize_test::Version& version) {
        return std::to_string(version.major) + "." + std::to_string(version.minor);
    }

    static serialize_test::Version from_wire(const Wire& text) {
        const size_t dot = text.find('.');
        if (dot == std::string::npos || dot == 0 || dot + 1 == text.size() ||
            text.find_first_not_of("0123456789.") != std::string::npos ||
            text.find('.', dot + 1) != std::string::npos) {
            throw std::invalid_argument(fmt::format("is \"{}\", not a version such as 1.2", text));
        }
        return {
            .major = static_cast<uint32_t>(std::stoul(text.substr(0, dot))),
            .minor = static_cast<uint32_t>(std::stoul(text.substr(dot + 1))),
        };
    }
};

namespace serialize_test {
namespace {

using serialize_checks::expect_json;
using serialize_checks::expect_read_fails_with;
using serialize_checks::expect_reads_back;

// ============ Writing ============

// Rule 1: a wire-only Serializer wins over the rules that would otherwise apply (here rule 9's struct members).
TEST(Serialize, WritesAndReadsATypeAsItsWireType) {
    expect_json(write_json(Tag{.id = 3}), R"("tag3")");
    expect_json(write_json(Version{.major = 1, .minor = 2}), R"("1.2")");
    expect_reads_back(Version{.major = 3, .minor = 14});
    expect_read_fails_with<std::vector<Version>>(R"(["1.2", "3"])", R"(Test: /1 is "3", not a version such as 1.2)");
    expect_read_fails_with<std::vector<Version>>("[12]", "Test: /0 is 12, not a string");
}

// Rule 1: a member that holds JSON is written as it is, keeping its keys' order.
TEST(Serialize, WritesHeldJsonAsItIs) {
    expect_json(
        write_json(HeldJson{.value = SerializedJson::parse(R"({"b": [1, null], "a": "x"})")}),
        R"({"value": {"b": [1, null], "a": "x"}})");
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

// Rule 6: std::map<std::string, V> as an object keyed by string.
TEST(Serialize, WritesStringMapsAsObjects) {
    expect_json(write_json(std::map<std::string, uint32_t>{{"a", 1}, {"b", 2}}), R"({"a": 1, "b": 2})");
    expect_json(write_json(std::map<std::string, Point>{}), "{}");
}

// Rule 7: ByEnum<E, V> as an object with every enumerator in enum order.
TEST(Serialize, WritesByEnumInEnumeratorOrder) {
    ByEnum<Shade, uint32_t> values;
    values.get(Shade::LIGHT) = 10;
    values.get(Shade::DARK_GREY) = 20;
    expect_json(write_json(values), R"({"light": 10, "dark_grey": 20})");
}

// Rule 8: a variant writes the alternative it holds, including write-only VALUE alternatives (scalar, Serializer,
// nested variant), enums, empty structs, lists, and tagged structs.
TEST(Serialize, WritesAVariantsAlternative) {
    using Nested = std::variant<uint32_t, std::string>;
    using Holder = std::variant<Tag, Shade, Size, Empty, std::vector<uint32_t>, Point, Nested>;
    expect_json(write_json(Holder{Tag{.id = 1}}), R"("tag1")");
    expect_json(write_json(Holder{Shade::DARK_GREY}), R"("dark_grey")");
    expect_json(write_json(Holder{Size::LARGE}), R"("large")");
    expect_json(write_json(Holder{Empty{}}), R"("empty")");
    expect_json(write_json(Holder{std::vector<uint32_t>{1, 2}}), "[1, 2]");
    expect_json(write_json(Holder{Point{.x = 3, .y = 4}}), R"({"kind": "point", "x": 3, "y": 4})");
    expect_json(write_json(Holder{Nested{uint32_t{9}}}), "9");
    expect_json(write_json(Holder{Nested{std::string("hi")}}), R"("hi")");
}

TEST(Serialize, SpellsAKindInSnakeCase) {
    expect_json(
        write_json(std::variant<SquareShape>{SquareShape{.side = 2}}), R"({"kind": "square_shape", "side": 2})");
}

// Rule 9: a struct as an object of its members, in declaration order, with nested structs as nested objects.
TEST(Serialize, WritesAStructsMembersInOrder) {
    expect_json(
        write_json(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"}),
        R"({"zeta": 1, "inner": {"flag": true}, "alpha": "a"})");
    expect_json(write_json(Empty{}), "{}");
}

// ============ Reading ============

using RoundTripHolder = std::variant<Shade, Size, Empty, std::vector<uint32_t>, Point>;

TEST(Serialize, ReadsBackWhatItWrites) {
    expect_reads_back(uint8_t{7});
    expect_reads_back(uint32_t{4096});
    expect_reads_back(uint64_t{0x123456789});
    expect_reads_back(int8_t{-128});
    expect_reads_back(int32_t{-1});
    expect_reads_back(std::numeric_limits<int64_t>::min());
    expect_reads_back(std::numeric_limits<uint64_t>::max());
    expect_reads_back(true);
    expect_reads_back(false);
    expect_reads_back(std::string("text"));
    expect_reads_back(Shade::DARK_GREY);
    expect_reads_back(std::optional<Point>{Point{.x = 1, .y = 2}});
    expect_reads_back(std::optional<Point>{});
    expect_reads_back(std::vector<std::vector<uint32_t>>{{1}, {}});
    expect_reads_back(std::array<uint32_t, 2>{1, 2});
    expect_reads_back(std::vector<bool>{true, false});
    expect_reads_back(std::map<std::string, Point>{{"a", Point{.x = 1}}, {"b", Point{.y = 2}}});

    ByEnum<Shade, uint32_t> by_shade;
    by_shade.get(Shade::LIGHT) = 1;
    by_shade.get(Shade::DARK_GREY) = 2;
    expect_reads_back(by_shade);

    expect_reads_back(RoundTripHolder{Shade::LIGHT});
    expect_reads_back(RoundTripHolder{Size::LARGE});
    expect_reads_back(RoundTripHolder{Empty{}});
    expect_reads_back(RoundTripHolder{std::vector<uint32_t>{3, 4}});
    expect_reads_back(RoundTripHolder{Point{.x = 3, .y = 4}});
    expect_reads_back(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"});
}

TEST(Serialize, ReadsStructMembersWithExtraKeys) {
    const SerializedJson json = SerializedJson::parse(R"({"file_kind": "demo", "x": 3, "y": 4})");
    require_exact_key(json, "file_kind", "demo", "Test");
    const Point point = read_struct_members<Point>(json, {"file_kind"}, "Test");
    EXPECT_EQ(point, (Point{.x = 3, .y = 4}));

    EXPECT_THROW(require_exact_key(json, "file_kind", "other", "Test"), std::exception);
    EXPECT_THROW(read_struct_members<Point>(json, {}, "Test"), std::exception);
}

TEST(Serialize, FailsOnAMissingOrUnreadKey) {
    expect_read_fails_with<Outer>(R"({"zeta": 1, "inner": {"flag": true}})", "Test: /alpha is missing");
    expect_read_fails_with<Outer>(
        R"({"zeta": 1, "inner": {"flag": true, "extra": 0}, "alpha": "a"})",
        "Test: /inner has keys this reader doesn't read: /inner/extra");
    expect_read_fails_with<ByEnum<Shade, uint32_t>>(R"({"light": 1})", "Test: /dark_grey is missing");
    expect_read_fails_with<ByEnum<Shade, uint32_t>>(
        R"({"light": 1, "dark_grey": 2, "pale": 3})", "Test: the top level has keys this reader doesn't read: /pale");
}

TEST(Serialize, FailsOnAValueOfTheWrongTypeOrWidth) {
    expect_read_fails_with<Outer>(
        R"({"zeta": "1", "inner": {"flag": true}, "alpha": "a"})", R"(Test: /zeta is "1", not an unsigned integer)");
    expect_read_fails_with<std::vector<uint32_t>>(R"({"0": 1})", "Test: the top level is");
    expect_read_fails_with<std::map<std::string, uint32_t>>(
        R"({"a": "1"})", R"(Test: /a is "1", not an unsigned integer)");
    expect_read_fails_with<uint32_t>("-1", "not an unsigned integer");
    expect_read_fails_with<uint32_t>("1.5", "not an unsigned integer");
    expect_read_fails_with<uint32_t>("true", "not an unsigned integer");
    expect_read_fails_with<bool>("1", "not a boolean");
    expect_read_fails_with<uint8_t>("256", "doesn't fit 8 bits");
    expect_read_fails_with<int8_t>("128", "doesn't fit 8 signed bits");
    expect_read_fails_with<int8_t>("-129", "doesn't fit 8 signed bits");
    expect_read_fails_with<int64_t>("18446744073709551615", "doesn't fit 64 signed bits");
}

TEST(Serialize, FailsOnANameItCannotRead) {
    expect_read_fails_with<std::vector<Shade>>(R"(["pale"])", R"(Test: /0 is "pale", which names no Shade)");
    expect_read_fails_with<std::vector<RoundTripHolder>>(
        R"(["huge"])", R"(Test: /0 is "huge", which names no Shade or Size or Empty or a list or Point)");
    expect_read_fails_with<std::vector<RoundTripHolder>>(
        R"([{"kind": "circle"}])",
        R"(Test: /0/kind is "circle", which names no Shade or Size or Empty or a list or Point)");
    expect_read_fails_with<std::vector<std::variant<Shade, Tone>>>(
        R"(["light"])", R"(Test: /0 is "light", which more than one of Shade or Tone name)");
}

TEST(Serialize, FailsOnAnArrayOfTheWrongLength) {
    expect_read_fails_with<std::array<uint32_t, 2>>("[1]", "Test: the top level holds 1 elements, not 2");
    expect_read_fails_with<std::array<uint32_t, 2>>("[1, 2, 3]", "Test: the top level holds 3 elements, not 2");
}

}  // namespace
}  // namespace serialize_test
}  // namespace tt::tt_fabric::visualizer
