// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The walker's rules and serializers (fabric_manifest_serialize.hpp), written and read back. The rules are tested on
// test-only types, so a model change touches none of them: each rule's writing, reading back what it wrote, and what a
// read refuses. A type no rule covers fails the build (rule 8), so it has no test here. What parse_manifest_json adds
// on top is test_reader.cpp's.

#include <gtest/gtest.h>
#include <fmt/format.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

// Dummy types for test purposes.
namespace tt::tt_fabric::manifest::serialize_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };
enum class Size : uint8_t { SMALL, LARGE };
// Shares LIGHT with Shade, so a variant of the two can't tell which a name means.
enum class Tone : uint8_t { LIGHT };

// A type with its own serializer, written as a string instead of its members.
struct Tag {
    uint32_t id = 0;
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

// An element of a KeyedList, with its key among other members.
struct Named {
    uint32_t size = 0;
    Key<std::string> name;
    bool operator==(const Named&) const = default;
};

}  // namespace tt::tt_fabric::manifest::serialize_test

namespace tt::tt_fabric::manifest {

template <>
struct ManifestSerializer<serialize_test::Tag> {
    static ManifestJson to_json(const serialize_test::Tag& tag) { return "tag" + std::to_string(tag.id); }
};

namespace serialize_test {
namespace {

// Compares through dump(), so the expected JSON's key order is checked too.
void expect_json(const ManifestJson& actual, std::string_view expected) {
    EXPECT_EQ(actual.dump(), ManifestJson::parse(expected).dump());
}

// Rule 1: a serializer wins over the rules that would otherwise apply, here rule 7's members.
TEST(ManifestSerialize, UsesATypesSerializer) { expect_json(to_manifest_json(Tag{.id = 3}), R"("tag3")"); }

// Rule 2: integers, bool and text as they are. uint8_t is a number, not a character.
TEST(ManifestSerialize, WritesScalarsAsTheyAre) {
    expect_json(to_manifest_json(uint32_t{4096}), "4096");
    expect_json(to_manifest_json(uint64_t{0x123456789}), "4886718345");
    expect_json(to_manifest_json(int32_t{-1}), "-1");
    expect_json(to_manifest_json(uint8_t{7}), "7");
    expect_json(to_manifest_json(true), "true");
    expect_json(to_manifest_json(std::string("text")), R"("text")");
    expect_json(to_manifest_json(std::string_view("view")), R"("view")");
}

// Rule 3: an enum by lower_enum_name.
TEST(ManifestSerialize, WritesAnEnumByName) {
    expect_json(to_manifest_json(Shade::LIGHT), R"("light")");
    expect_json(to_manifest_json(Shade::DARK_GREY), R"("dark_grey")");
}

// Rule 4: an optional's value, or null.
TEST(ManifestSerialize, WritesAnOptionalAsItsValueOrNull) {
    expect_json(to_manifest_json(std::optional<uint32_t>{5}), "5");
    expect_json(to_manifest_json(std::optional<uint32_t>{}), "null");
    expect_json(to_manifest_json(std::optional<Point>{Point{.x = 1, .y = 2}}), R"({"x": 1, "y": 2})");
}

// Rule 5: vectors and std::arrays as arrays, of whatever their elements are written as.
TEST(ManifestSerialize, WritesSequencesAsArrays) {
    expect_json(to_manifest_json(std::vector<uint32_t>{}), "[]");
    expect_json(to_manifest_json(std::vector<Shade>{Shade::LIGHT, Shade::DARK_GREY}), R"(["light", "dark_grey"])");
    expect_json(to_manifest_json(std::array<uint32_t, 2>{1, 2}), "[1, 2]");
    expect_json(to_manifest_json(std::vector<std::optional<uint32_t>>{1, std::nullopt}), "[1, null]");
    expect_json(to_manifest_json(std::vector<std::vector<uint32_t>>{{1}, {}}), "[[1], []]");
}

// Rule 6: a variant writes the alternative it holds, by the first of 6a to 6d that fits.
TEST(ManifestSerialize, WritesAVariantsAlternative) {
    using Holder = std::variant<Tag, Shade, Size, Empty, Point>;
    // 6a: an alternative with a serializer.
    expect_json(to_manifest_json(Holder{Tag{.id = 1}}), R"("tag1")");
    // 6b: an enum, by its name alone.
    expect_json(to_manifest_json(Holder{Shade::DARK_GREY}), R"("dark_grey")");
    expect_json(to_manifest_json(Holder{Size::LARGE}), R"("large")");
    // 6c: an empty struct, by its kind_name.
    expect_json(to_manifest_json(Holder{Empty{}}), R"("empty")");
    // 6d: another struct, as its kind_name and its members.
    expect_json(to_manifest_json(Holder{Point{.x = 3, .y = 4}}), R"({"kind": "point", "x": 3, "y": 4})");
}

// 6c and 6d spell a type's name in snake case.
TEST(ManifestSerialize, SpellsAKindInSnakeCase) {
    expect_json(
        to_manifest_json(std::variant<SquareShape>{SquareShape{.side = 2}}), R"({"kind": "square_shape", "side": 2})");
}

// Rule 7: a struct as an object of its members, in declaration order, with nested structs as nested objects.
TEST(ManifestSerialize, WritesAStructsMembersInOrder) {
    expect_json(
        to_manifest_json(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"}),
        R"({"zeta": 1, "inner": {"flag": true}, "alpha": "a"})");
    expect_json(to_manifest_json(Empty{}), "{}");
}

// ============ Reading ============

using Holder = std::variant<Shade, Size, Empty, Point>;

template <typename T>
T read_back(const ManifestJson& json) {
    return from_manifest_json<T>(visualizer::JsonValueReader(json, "Test"));
}

// Reading what to_manifest_json wrote gives the value back.
template <typename T>
void expect_reads_back(const T& value) {
    EXPECT_EQ(read_back<T>(to_manifest_json(value)), value) << to_manifest_json(value).dump();
}

// Reading `json_text` as a T fails, with a message holding `message`.
template <typename T>
void expect_read_fails_with(std::string_view json_text, std::string_view message) {
    const ManifestJson json = ManifestJson::parse(json_text);
    std::string error;
    try {
        (void)read_back<T>(json);
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    EXPECT_NE(error.find(message), std::string::npos) << "reading " << json_text << " gave: " << error;
}

// Rules 2 to 7 from the serializer's rules, for each type it writes.
TEST(ManifestSerialize, ReadsBackWhatItWrites) {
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
    expect_reads_back(Holder{Shade::LIGHT});
    expect_reads_back(Holder{Size::LARGE});
    expect_reads_back(Holder{Empty{}});
    expect_reads_back(Holder{Point{.x = 3, .y = 4}});
    expect_reads_back(Outer{.zeta = 1, .inner = {.flag = true}, .alpha = "a"});
}

// A struct's or a struct alternative's members out of an object that holds other keys too, as a field holds its
// category beside its content.
TEST(ManifestSerialize, TakesMembersOutOfALargerObject) {
    const ManifestJson json = ManifestJson::parse(R"({"category": "light", "kind": "point", "x": 3, "y": 4})");
    const auto [shade, holder] = visualizer::JsonValueReader(json, "Test").read_object([](auto& object) {
        const Shade category = from_manifest_json<Shade>(object.take("category"));
        return std::pair{category, take_manifest_members<Holder>(object)};
    });
    EXPECT_EQ(shade, Shade::LIGHT);
    EXPECT_EQ(holder, (Holder{Point{.x = 3, .y = 4}}));
}

// Every member's key must be there, and a key no member reads fails.
TEST(ManifestSerialize, FailsOnAMissingOrUnreadKey) {
    expect_read_fails_with<Outer>(R"({"zeta": 1, "inner": {"flag": true}})", "Test: /alpha is missing");
    expect_read_fails_with<Outer>(
        R"({"zeta": 1, "inner": {"flag": true, "extra": 0}, "alpha": "a"})",
        "Test: /inner has keys this reader doesn't read: /inner/extra");
}

TEST(ManifestSerialize, FailsOnAValueOfTheWrongType) {
    expect_read_fails_with<Outer>(
        R"({"zeta": "1", "inner": {"flag": true}, "alpha": "a"})", R"(Test: /zeta is "1", not an unsigned integer)");
    expect_read_fails_with<std::vector<uint32_t>>(R"({"0": 1})", "Test: the top level is");
}

TEST(ManifestSerialize, FailsOnANameItCannotRead) {
    expect_read_fails_with<std::vector<Shade>>(R"(["pale"])", R"(Test: /0 is "pale", which names no Shade)");
    expect_read_fails_with<std::vector<Holder>>(
        R"(["huge"])", R"(Test: /0 is "huge", which names no Shade or Size or Empty or Point)");
    expect_read_fails_with<std::vector<Holder>>(
        R"([{"kind": "circle"}])", R"(Test: /0/kind is "circle", which names no Shade or Size or Empty or Point)");
    expect_read_fails_with<std::vector<std::variant<Shade, Tone>>>(
        R"(["light"])", R"(Test: /0 is "light", which more than one of Shade or Tone name)");
}

TEST(ManifestSerialize, FailsOnAnArrayOfTheWrongLength) {
    expect_read_fails_with<std::array<uint32_t, 2>>("[1]", "Test: the top level holds 1 elements, not 2");
    expect_read_fails_with<std::array<uint32_t, 2>>("[1, 2, 3]", "Test: /2 is past the 2 elements the array holds");
}

// ============ Serializers ============

// A T for each enumerator, keyed by its name in the enum's order; reading takes every enumerator's key.
TEST(ManifestSerialize, WritesAndReadsByEnum) {
    ByEnum<Shade, std::optional<uint32_t>> by_shade;
    by_shade.get(Shade::DARK_GREY) = 7;
    expect_json(to_manifest_json(by_shade), R"({"light": null, "dark_grey": 7})");
    EXPECT_EQ(read_back<decltype(by_shade)>(to_manifest_json(by_shade)).entries, by_shade.entries);

    expect_read_fails_with<decltype(by_shade)>(R"({"light": null})", "Test: /dark_grey is missing");
}

// A T for each ERISC, keyed erisc<N> in ERISC id order; reading takes the keys in that order.
TEST(ManifestSerialize, WritesAndReadsByErisc) {
    using ForwardsOnVc = ByErisc<std::optional<uint32_t>>;
    const ForwardsOnVc forwards_on_vc{std::nullopt, 1};
    expect_json(to_manifest_json(forwards_on_vc), R"({"erisc0": null, "erisc1": 1})");
    const auto read = read_back<ForwardsOnVc>(to_manifest_json(forwards_on_vc));
    EXPECT_EQ(static_cast<const std::vector<std::optional<uint32_t>>&>(read), forwards_on_vc);
    expect_json(to_manifest_json(ByErisc<uint32_t>{}), "{}");

    expect_read_fails_with<ByErisc<uint32_t>>(
        R"({"erisc1": 1, "erisc0": 0})", "Test: /erisc1 is out of order: the key here is erisc0");
}

// Each VC's value is written under vc<N>, in VC order, and read back in that order only.
TEST(ManifestSerialize, WritesAndReadsByVc) {
    using LiveDownstreams = ByVc<std::vector<Shade>>;
    const LiveDownstreams by_vc{{Shade::DARK_GREY}, {}};
    expect_json(to_manifest_json(by_vc), R"({"vc0": ["dark_grey"], "vc1": []})");
    const auto read = read_back<LiveDownstreams>(to_manifest_json(by_vc));
    EXPECT_EQ(static_cast<const std::vector<std::vector<Shade>>&>(read), by_vc);

    expect_read_fails_with<ByVc<uint32_t>>(
        R"({"vc0": 0, "vc2": 2})", "Test: /vc2 is out of order: the key here is vc1");
}

// Each element is written under its key, without its Key member, in list order; reading puts the key back. Two
// elements with one key fail to write.
TEST(ManifestSerialize, WritesAndReadsAKeyedList) {
    using NamedList = KeyedList<Named>;
    const NamedList list{Named{.size = 2, .name = {"zebra"}}, Named{.size = 1, .name = {"ant"}}};
    expect_json(to_manifest_json(list), R"({"zebra": {"size": 2}, "ant": {"size": 1}})");
    const auto read = read_back<NamedList>(to_manifest_json(list));
    EXPECT_EQ(static_cast<const std::vector<Named>&>(read), list);
    expect_json(to_manifest_json(NamedList{}), "{}");

    EXPECT_ANY_THROW(to_manifest_json(NamedList{Named{.name = {"ant"}}, Named{.name = {"ant"}}}));
    expect_read_fails_with<NamedList>(
        R"({"ant": {"size": 1, "name": "ant"}})", "Test: /ant has keys this reader doesn't read: /ant/name");
}

// An element whose key isn't a string is keyed as its KeySpelling spells it: a downstream edge as edge<n>. A key that
// spelling doesn't read fails, naming the element.
TEST(ManifestSerialize, KeysADownstreamEdgeByItsNumber) {
    const RouterRef sibling{.node = FabricNodeId(MeshId{0}, 7), .key = {.direction = eth_chan_directions::NORTH}};
    const KeyedList<DownstreamEdge> edges{
        DownstreamEdge{.number = {2}, .downstream_channel = {.router = sibling, .vc = 0, .channel = 1}}};
    const ManifestJson written = to_manifest_json(edges);
    EXPECT_EQ(written.at("edge2").at("downstream_channel"), "M0/C7/N0/channels/senders/vc0/ch1");
    const auto read = read_back<KeyedList<DownstreamEdge>>(written);
    ASSERT_EQ(read.size(), 1);
    EXPECT_EQ(read.at(0).number.value, 2);
    EXPECT_EQ(read.at(0).downstream_channel, edges.at(0).downstream_channel);

    ManifestJson misspelled = ManifestJson::object();
    misspelled["edge_two"] = written.at("edge2");
    expect_read_fails_with<KeyedList<DownstreamEdge>>(misspelled.dump(), R"(Test: /edge_two is keyed "edge_two")");
}

// A router and a sender channel are written as their paths, read back, and a string that isn't one fails naming where.
TEST(ManifestSerialize, WritesAndReadsRefsAsPaths) {
    const RouterRef router{.node = FabricNodeId(MeshId{0}, 7), .key = {.direction = eth_chan_directions::NORTH}};
    const SenderChannelRef channel{.router = router, .vc = 1, .channel = 2};

    // Jsonification validation
    expect_json(to_manifest_json(router), R"("M0/C7/N0")");
    expect_json(to_manifest_json(channel), R"("M0/C7/N0/channels/senders/vc1/ch2")");

    // Model -> Json -> Model validation
    expect_reads_back(router);
    expect_reads_back(channel);
    expect_reads_back(std::optional<RouterRef>{});

    // Missing the router key
    expect_read_fails_with<std::vector<RouterRef>>(
        R"(["M0/C7"])", R"(Test: /0 is "M0/C7", which is not a router path)");
    // Receiver instead of sender channel
    expect_read_fails_with<std::vector<SenderChannelRef>>(
        R"(["M0/C7/N0/channels/receivers/vc1/ch2"])",
        R"(Test: /0 is "M0/C7/N0/channels/receivers/vc1/ch2", which is not a sender channel path)");
}

// A typed field's region and register are written as their content, and read back only with their member's type.
TEST(ManifestSerialize, WritesATypedFieldAsItsContent) {
    const L1At<uint32_t> region{register_l1_region<uint32_t>(0x100)};
    const ManifestJson written = to_manifest_json(region);
    EXPECT_EQ(written, to_manifest_json(static_cast<const content::L1&>(region)));
    EXPECT_EQ(read_back<L1At<uint32_t>>(written).address, 0x100);
    expect_read_fails_with<std::vector<L1At<EDMStatus>>>(
        ManifestJson::array({written}).dump(),
        fmt::format(
            R"(Test: /0 has type "{}", but the member holds {})",
            get_manifest_type_name<uint32_t>(),
            get_manifest_type_name<EDMStatus>()));

    const StreamReg<uint32_t> stream{content::StreamReg{
        .stream_id = 22,
        .role = StreamRole::DOWNSTREAM_FREE_SLOTS,
        .read_mask = stream_count_mask,
        .type = std::string(get_manifest_type_name<uint32_t>())}};
    EXPECT_EQ(to_manifest_json(stream), to_manifest_json(static_cast<const content::StreamReg&>(stream)));
    EXPECT_EQ(read_back<StreamReg<uint32_t>>(to_manifest_json(stream)).stream_id, 22);
}

// A ring buffer is written as its content, and read back only when its type names a packet header type.
TEST(ManifestSerialize, WritesARingBufferAsItsContent) {
    const RingBuffer ring_buffer = register_ring_buffer<LowLatencyPacketHeaderT<0>>(0x1000, 4, 0x100);
    const ManifestJson written = to_manifest_json(ring_buffer);
    EXPECT_EQ(written, to_manifest_json(static_cast<const content::L1&>(ring_buffer)));
    EXPECT_EQ(read_back<RingBuffer>(written).num_elements, 4);

    const L1At<uint32_t> words{register_l1_region<uint32_t>(0x1000)};
    expect_read_fails_with<std::vector<RingBuffer>>(
        ManifestJson::array({to_manifest_json(words)}).dump(),
        fmt::format(R"(Test: /0 has type "{}", which isn't a packet header type)", get_manifest_type_name<uint32_t>()));
}

// A HexU64 is written as 0x and 16 hex digits, and reads back only from that spelling.
TEST(ManifestSerialize, WritesAndReadsAHexU64) {
    expect_json(to_manifest_json(HexU64{0x1234}), R"("0x0000000000001234")");
    expect_reads_back(HexU64{0xfedcba9876543210});
    expect_read_fails_with<std::vector<HexU64>>(R"(["0x1234"])", R"(Test: /0 is "0x1234", not 0x and 16 hex digits)");
    expect_read_fails_with<std::vector<HexU64>>(R"([4660])", "Test: /0 is");
}

// A chip is keyed C<chip_id>, and a remote chip writes its local part as null.
TEST(ManifestSerialize, KeysAChipByItsIdInItsMesh) {
    const KeyedList<Chip> chips{
        Chip{.chip_id = {3}, .mesh_coord = {0, 3}, .host_rank = 1},
        Chip{.chip_id = {7}, .mesh_coord = {1, 3}, .local = LocalChip{.physical_chip_id = 2, .asic_id = {0xab}}},
    };
    const ManifestJson written = to_manifest_json(chips);
    expect_json(written.at("C3"), R"({"mesh_coord": [0, 3], "host_rank": 1, "local": null})");
    EXPECT_EQ(written.at("C7").at("local").at("asic_id"), "0x00000000000000ab");
    const auto read = read_back<KeyedList<Chip>>(written);
    ASSERT_EQ(read.size(), 2);
    EXPECT_EQ(read.at(0).chip_id.value, 3);
    EXPECT_FALSE(read.at(0).local.has_value());
    EXPECT_EQ(read.at(1).chip_id.value, 7);
    ASSERT_TRUE(read.at(1).local.has_value());
    EXPECT_EQ(read.at(1).local->physical_chip_id, 2);
    EXPECT_EQ(read.at(1).local->asic_id, HexU64{0xab});
}

// A build identity reads back only as this build's own: the types a manifest names are its writing build's.
TEST(ManifestSerialize, ReadsBackOnlyThisBuildsIdentity) {
    const ManifestJson written = to_manifest_json(visualizer::get_build_identity());
    const visualizer::BuildIdentity read = read_back<visualizer::BuildIdentity>(written);
    EXPECT_EQ(read.git_sha, visualizer::get_build_identity().git_sha);

    ManifestJson other_build = written;
    other_build["git_sha"] = "0000000";
    expect_read_fails_with<visualizer::BuildIdentity>(
        other_build.dump(), R"(Test: /git_sha is "0000000", not this build's)");
}

}  // namespace
}  // namespace serialize_test
}  // namespace tt::tt_fabric::manifest
