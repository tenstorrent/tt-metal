// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The manifest's own serializers (fabric_manifest_serialize.hpp), written and read back: MeshId, MeshHostRankId,
// RouterRef, SenderChannelRef, L1At, StreamReg, RingBuffer, and AsicID. The generic rules they build on are tested with
// the serializer, in common/unit/test_serialize.cpp. What parse_manifest_json adds on top is test_reader.cpp's.

#include <gtest/gtest.h>
#include <fmt/format.h>

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

#include "../../common/support/serialize_checks.hpp"

namespace tt::tt_fabric::manifest::serialize_test {

enum class Shade : uint8_t { LIGHT, DARK_GREY };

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

// MeshId is written and read as its uint32_t wire value.
TEST(ManifestSerialize, WritesAndReadsMeshId) {
    expect_json(visualizer::write_json(MeshId{3}), "3");
    expect_reads_back(MeshId{7});
    expect_read_fails_with<std::vector<MeshId>>(R"(["M0"])", R"(Test: /0 is "M0", not an unsigned integer)");
}

// MeshHostRankId writes MESH_HOST_RANK_UNSET as null and any other value as its uint32_t; reading rejects the raw
// sentinel so round-tripping stays bijective.
TEST(ManifestSerialize, WritesAndReadsMeshHostRankId) {
    expect_json(visualizer::write_json(MeshHostRankId{2}), "2");
    expect_json(visualizer::write_json(MESH_HOST_RANK_UNSET), "null");
    expect_reads_back(MeshHostRankId{0});
    expect_reads_back(MeshHostRankId{5});
    expect_reads_back(MESH_HOST_RANK_UNSET);
    expect_read_fails_with<std::vector<MeshHostRankId>>(
        fmt::format("[{}]", *MESH_HOST_RANK_UNSET), "which is the unset sentinel");
    expect_read_fails_with<std::vector<MeshHostRankId>>(R"(["0"])", R"(Test: /0 is "0", not an unsigned integer)");
}

// Routing writes each mode as a tagged struct and reads it back strictly.
TEST(ManifestSerialize, WritesAndReadsRouting) {
    const Routing routing_1d = Routing1D{.extension_words = 2};
    const Routing routing_2d = Routing2D{.route_buffer_size = 32};
    expect_json(visualizer::write_json(routing_1d), R"({"kind": "routing1d", "extension_words": 2})");
    expect_json(visualizer::write_json(routing_2d), R"({"kind": "routing2d", "route_buffer_size": 32})");
    EXPECT_EQ(std::get<Routing1D>(read_back<Routing>(visualizer::write_json(routing_1d))).extension_words, 2u);
    EXPECT_EQ(std::get<Routing2D>(read_back<Routing>(visualizer::write_json(routing_2d))).route_buffer_size, 32u);
    expect_read_fails_with<Routing>(R"({"kind": "routing3d"})", R"(Test: /kind is "routing3d")");
}

// A router and a sender channel are written as their paths, read back, and a string that isn't one fails naming where.
TEST(ManifestSerialize, WritesAndReadsRefsAsPaths) {
    const RouterRef router{.node = FabricNodeId(MeshId{0}, 7), .key = {.direction = eth_chan_directions::NORTH}};
    const SenderChannelRef channel{.router = router, .vc = 1, .channel = 2};

    expect_json(visualizer::write_json(router), R"("M0/C7/N0")");
    expect_json(visualizer::write_json(channel), R"("M0/C7/N0/vcs/vc1/senders/ch2")");

    expect_reads_back(router);
    expect_reads_back(channel);
    expect_reads_back(std::optional<RouterRef>{});

    // Missing the router key
    expect_read_fails_with<std::vector<RouterRef>>(
        R"(["M0/C7"])", R"(Test: /0 is "M0/C7", which is not a router path)");
    // Receiver instead of sender channel
    expect_read_fails_with<std::vector<SenderChannelRef>>(
        R"(["M0/C7/N0/vcs/vc1/receivers/ch2"])",
        R"(Test: /0 is "M0/C7/N0/vcs/vc1/receivers/ch2", which is not a sender channel path)");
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

// AsicID is written as 0x and 16 lowercase hex digits, and reads back only from that spelling.
TEST(ManifestSerialize, WritesAndReadsAsicID) {
    expect_json(visualizer::write_json(tt::tt_metal::AsicID{0x1234}), R"("0x0000000000001234")");
    expect_reads_back(tt::tt_metal::AsicID{0xfedcba9876543210});
    expect_read_fails_with<std::vector<tt::tt_metal::AsicID>>(
        R"(["0x1234"])", R"(Test: /0 is "0x1234", not 0x and 16 hex digits)");
    expect_read_fails_with<std::vector<tt::tt_metal::AsicID>>(
        R"(["0x00000000000000AB"])", R"(Test: /0 is "0x00000000000000AB", not 0x and 16 hex digits)");
    expect_read_fails_with<std::vector<tt::tt_metal::AsicID>>(R"([4660])", "Test: /0 is");
}

// RouterChannelLayout::Channel emits under its TsName override rather than colliding as Channel.
TEST(ManifestSerialize, EmitsRouterChannelSlotsTsName) {
    EXPECT_EQ(
        visualizer::emit_ts<RouterChannelLayout::Channel>("RouterChannelSlots"),
        "export interface RouterChannelSlots {\n"
        "    base_address: number;\n"
        "    num_slots: number;\n"
        "    credit_register: number;\n"
        "}\n");
}

// Chips serialize as plain objects in an array, and a remote chip writes its local part as null.
TEST(ManifestSerialize, WritesAndReadsChips) {
    const std::vector<Chip> chips{
        Chip{.chip_id = 3, .mesh_coord = {0, 3}, .host_rank = 1},
        Chip{
            .chip_id = 7,
            .mesh_coord = {1, 3},
            .local = LocalChip{.physical_chip_id = 2, .asic_id = tt::tt_metal::AsicID{0xab}}},
    };
    const visualizer::SerializedJson written = visualizer::write_json(chips);
    expect_json(written.at(0), R"({"chip_id": 3, "mesh_coord": [0, 3], "host_rank": 1, "local": null})");
    EXPECT_EQ(written.at(1).at("local").at("asic_id"), "0x00000000000000ab");
    const auto read = read_back<std::vector<Chip>>(written);
    ASSERT_EQ(read.size(), 2);
    EXPECT_EQ(read.at(0).chip_id, 3);
    EXPECT_FALSE(read.at(0).local.has_value());
    EXPECT_EQ(read.at(1).chip_id, 7);
    ASSERT_TRUE(read.at(1).local.has_value());
    EXPECT_EQ(read.at(1).local->physical_chip_id, 2);
    EXPECT_EQ(read.at(1).local->asic_id, tt::tt_metal::AsicID{0xab});
}

}  // namespace
}  // namespace tt::tt_fabric::manifest::serialize_test
