// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The manifest's own serializers (fabric_manifest_serialize.hpp), written and read back: its wrapper types, the Key a
// KeyedList writes, and the types written as a path or a hex string. The generic rules they build on are tested with
// the serializer, in common/unit/test_serialize.cpp. What parse_manifest_json adds on top is test_reader.cpp's.

#include <gtest/gtest.h>
#include <fmt/format.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

#include "../../common/support/serialize_checks.hpp"

namespace tt::tt_fabric::manifest::serialize_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };

// An element of a KeyedList, with its key among other members.
struct Named {
    uint32_t size = 0;
    Key<std::string> name;
    bool operator==(const Named&) const = default;
};

namespace {

using visualizer::serialize_checks::expect_json;
using visualizer::serialize_checks::expect_read_fails_with;
using visualizer::serialize_checks::expect_reads_back;
using visualizer::serialize_checks::read_back;

// A T for each enumerator, keyed by its name in the enum's order; reading takes every enumerator's key.
TEST(ManifestSerialize, WritesAndReadsByEnum) {
    ByEnum<Shade, std::optional<uint32_t>> by_shade;
    by_shade.get(Shade::DARK_GREY) = 7;
    expect_json(visualizer::write_json(by_shade), R"({"light": null, "dark_grey": 7})");
    EXPECT_EQ(read_back<decltype(by_shade)>(visualizer::write_json(by_shade)).entries, by_shade.entries);

    expect_read_fails_with<decltype(by_shade)>(R"({"light": null})", "Test: /dark_grey is missing");
}

// A T for each ERISC, keyed erisc<N> in ERISC id order; reading takes the keys in that order.
TEST(ManifestSerialize, WritesAndReadsByErisc) {
    using ForwardsOnVc = ByErisc<std::optional<uint32_t>>;
    const ForwardsOnVc forwards_on_vc{std::nullopt, 1};
    expect_json(visualizer::write_json(forwards_on_vc), R"({"erisc0": null, "erisc1": 1})");
    const auto read = read_back<ForwardsOnVc>(visualizer::write_json(forwards_on_vc));
    EXPECT_EQ(static_cast<const std::vector<std::optional<uint32_t>>&>(read), forwards_on_vc);
    expect_json(visualizer::write_json(ByErisc<uint32_t>{}), "{}");

    expect_read_fails_with<ByErisc<uint32_t>>(
        R"({"erisc1": 1, "erisc0": 0})", "Test: /erisc1 is out of order: the key here is erisc0");
}

// Each VC's value is written under vc<N>, in VC order, and read back in that order only.
TEST(ManifestSerialize, WritesAndReadsByVc) {
    using LiveDownstreams = ByVc<std::vector<Shade>>;
    const LiveDownstreams by_vc{{Shade::DARK_GREY}, {}};
    expect_json(visualizer::write_json(by_vc), R"({"vc0": ["dark_grey"], "vc1": []})");
    const auto read = read_back<LiveDownstreams>(visualizer::write_json(by_vc));
    EXPECT_EQ(static_cast<const std::vector<std::vector<Shade>>&>(read), by_vc);

    expect_read_fails_with<ByVc<uint32_t>>(
        R"({"vc0": 0, "vc2": 2})", "Test: /vc2 is out of order: the key here is vc1");
}

// Each element is written under its key, without its Key member, in list order; reading puts the key back. Two
// elements with one key fail to write.
TEST(ManifestSerialize, WritesAndReadsAKeyedList) {
    using NamedList = KeyedList<Named>;
    const NamedList list{Named{.size = 2, .name = {"zebra"}}, Named{.size = 1, .name = {"ant"}}};
    expect_json(visualizer::write_json(list), R"({"zebra": {"size": 2}, "ant": {"size": 1}})");
    const auto read = read_back<NamedList>(visualizer::write_json(list));
    EXPECT_EQ(static_cast<const std::vector<Named>&>(read), list);
    expect_json(visualizer::write_json(NamedList{}), "{}");

    EXPECT_ANY_THROW(visualizer::write_json(NamedList{Named{.name = {"ant"}}, Named{.name = {"ant"}}}));
    expect_read_fails_with<NamedList>(
        R"({"ant": {"size": 1, "name": "ant"}})", "Test: /ant has keys this reader doesn't read: /ant/name");
}

// An element whose key isn't a string is keyed as its KeySpelling spells it: a downstream edge as edge<n>. A key that
// spelling doesn't read fails, naming the element.
TEST(ManifestSerialize, KeysADownstreamEdgeByItsNumber) {
    const RouterRef sibling{.node = FabricNodeId(MeshId{0}, 7), .key = {.direction = eth_chan_directions::NORTH}};
    const KeyedList<DownstreamEdge> edges{
        DownstreamEdge{.number = {2}, .downstream_channel = {.router = sibling, .vc = 0, .channel = 1}}};
    const visualizer::SerializedJson written = visualizer::write_json(edges);
    EXPECT_EQ(written.at("edge2").at("downstream_channel"), "M0/C7/N0/channels/senders/vc0/ch1");
    const auto read = read_back<KeyedList<DownstreamEdge>>(written);
    ASSERT_EQ(read.size(), 1);
    EXPECT_EQ(read.at(0).number.value, 2);
    EXPECT_EQ(read.at(0).downstream_channel, edges.at(0).downstream_channel);

    visualizer::SerializedJson misspelled = visualizer::SerializedJson::object();
    misspelled["edge_two"] = written.at("edge2");
    expect_read_fails_with<KeyedList<DownstreamEdge>>(misspelled.dump(), R"(Test: /edge_two is keyed "edge_two")");
}

// A router and a sender channel are written as their paths, read back, and a string that isn't one fails naming where.
TEST(ManifestSerialize, WritesAndReadsRefsAsPaths) {
    const RouterRef router{.node = FabricNodeId(MeshId{0}, 7), .key = {.direction = eth_chan_directions::NORTH}};
    const SenderChannelRef channel{.router = router, .vc = 1, .channel = 2};

    // Jsonification validation
    expect_json(visualizer::write_json(router), R"("M0/C7/N0")");
    expect_json(visualizer::write_json(channel), R"("M0/C7/N0/channels/senders/vc1/ch2")");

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
    const visualizer::SerializedJson written = visualizer::write_json(region);
    EXPECT_EQ(written, visualizer::write_json(static_cast<const content::L1&>(region)));
    EXPECT_EQ(read_back<L1At<uint32_t>>(written).address, 0x100);
    expect_read_fails_with<std::vector<L1At<EDMStatus>>>(
        visualizer::SerializedJson::array({written}).dump(),
        fmt::format(
            R"(Test: /0 has type "{}", but the member holds {})",
            get_manifest_type_name<uint32_t>(),
            get_manifest_type_name<EDMStatus>()));

    const StreamReg<uint32_t> stream{content::StreamReg{
        .stream_id = 22,
        .role = StreamRole::DOWNSTREAM_FREE_SLOTS,
        .read_mask = stream_count_mask,
        .type = std::string(get_manifest_type_name<uint32_t>())}};
    EXPECT_EQ(visualizer::write_json(stream), visualizer::write_json(static_cast<const content::StreamReg&>(stream)));
    EXPECT_EQ(read_back<StreamReg<uint32_t>>(visualizer::write_json(stream)).stream_id, 22);
}

// A ring buffer is written as its content, and read back only when its type names a packet header type.
TEST(ManifestSerialize, WritesARingBufferAsItsContent) {
    const RingBuffer ring_buffer = register_ring_buffer<LowLatencyPacketHeaderT<0>>(0x1000, 4, 0x100);
    const visualizer::SerializedJson written = visualizer::write_json(ring_buffer);
    EXPECT_EQ(written, visualizer::write_json(static_cast<const content::L1&>(ring_buffer)));
    EXPECT_EQ(read_back<RingBuffer>(written).num_elements, 4);

    const L1At<uint32_t> words{register_l1_region<uint32_t>(0x1000)};
    expect_read_fails_with<std::vector<RingBuffer>>(
        visualizer::SerializedJson::array({visualizer::write_json(words)}).dump(),
        fmt::format(R"(Test: /0 has type "{}", which isn't a packet header type)", get_manifest_type_name<uint32_t>()));
}

// A HexU64 is written as 0x and 16 hex digits, and reads back only from that spelling.
TEST(ManifestSerialize, WritesAndReadsAHexU64) {
    expect_json(visualizer::write_json(HexU64{0x1234}), R"("0x0000000000001234")");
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
    const visualizer::SerializedJson written = visualizer::write_json(chips);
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
    const visualizer::SerializedJson written = visualizer::write_json(visualizer::get_build_identity());
    const visualizer::BuildIdentity read = read_back<visualizer::BuildIdentity>(written);
    EXPECT_EQ(read.git_sha, visualizer::get_build_identity().git_sha);

    visualizer::SerializedJson other_build = written;
    other_build["git_sha"] = "0000000";
    expect_read_fails_with<visualizer::BuildIdentity>(
        other_build.dump(), R"(Test: /git_sha is "0000000", not this build's)");
}

}  // namespace
}  // namespace tt::tt_fabric::manifest::serialize_test
