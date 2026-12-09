// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Stream registers: the facts a register is read against, from where its path puts it, and uncredited_at_peer, read
// from two routers' captures. Against the manifest's hand-built facts, with captures written by capture's own .bin
// writer. No device.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_files.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_load.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

using manifest::format_channel_region_path;
using manifest::format_edge_region_path;
using manifest::format_fields_member_region_path;

// make_facts_with_every_part's E0 and Z0, on M0/C0. Z0 feeds E0's VC0 sender channel through its VC0 edge1, and
// E0's VC0 edge1 ends at Z0's tensix mux.
const manifest::RouterRef k_e0{.node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::EAST}};
const manifest::RouterRef k_z0{.node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::Z}};

// Where Z0's edge into E0 keeps its free_slots register, which make_facts_with_every_part doesn't give it.
constexpr uint32_t k_z0_edge_free_slots_address = 0xffb59000;
// E0's VC0 sender channel's free_slots register, as make_facts_with_every_part places it.
constexpr uint32_t k_e0_sender_free_slots_address = 0xffb58000;
// Both channels E0's VC0 sender channel and Z0's edge count are 8 slots deep.
constexpr uint32_t k_depth = 8;

// The captured L1, which the stream registers are outside.
constexpr manifest::EthCoreL1 k_l1{.address = 0x1000, .size_bytes = 0x100};

TEST(DecodeStreamRegisterFacts, SenderChannelRegisterHasItsChannelsDepth) {
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const std::string path = format_fields_member_region_path(
        format_channel_region_path({.is_receiver = false, .vc = 0, .channel = 0}), 0, "free_slots");

    const StreamRegisterFacts register_facts =
        describe_stream_register_facts(facts, *manifest::find_router(facts, k_e0), path);

    EXPECT_EQ(register_facts.depth, k_depth);
    EXPECT_EQ(register_facts.credit_mode, std::nullopt);
}

TEST(DecodeStreamRegisterFacts, ReceiverRegisterHasItsEriscsCreditMode) {
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const std::string path = format_fields_member_region_path(
        format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}), 0, "pkts_sent");

    const StreamRegisterFacts register_facts =
        describe_stream_register_facts(facts, *manifest::find_router(facts, k_e0), path);

    EXPECT_EQ(register_facts.depth, k_depth);
    // E0's VC0 sender channel takes packets at first-level ack on ERISC 0.
    EXPECT_EQ(register_facts.credit_mode, CreditMode::FIRST_LEVEL_ACK);
}

TEST(DecodeStreamRegisterFacts, EdgeRegisterHasItsLandingChannelsDepth) {
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const std::string path =
        format_fields_member_region_path(format_edge_region_path({.vc = 0, .number = 1}), 0, "free_slots");

    // Z0's edge lands on E0's VC0 sender channel.
    EXPECT_EQ(describe_stream_register_facts(facts, *manifest::find_router(facts, k_z0), path).depth, k_depth);
    // E0's edge ends at Z0's tensix mux, whose slots the manifest doesn't give.
    EXPECT_EQ(describe_stream_register_facts(facts, *manifest::find_router(facts, k_e0), path).depth, std::nullopt);
}

TEST(DecodeStreamRegisterFacts, RouterFieldsRegisterHasNoFacts) {
    const manifest::ManifestFacts facts = manifest::make_facts_with_every_part();
    const StreamRegisterFacts register_facts = describe_stream_register_facts(
        facts, *manifest::find_router(facts, k_e0), format_fields_member_region_path("", 0, "erisc_sync"));

    EXPECT_EQ(register_facts.depth, std::nullopt);
    EXPECT_EQ(register_facts.credit_mode, std::nullopt);
}

// E0 and Z0 captured, each a full read of its L1 and the one free_slots register uncredited_at_peer reads: E0's VC0
// sender channel's, and Z0's edge's into it.
class DecodeUncreditedAtPeerTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory_ = std::filesystem::temp_directory_path() /
                     ("fabric_decode_stream_registers_" + std::to_string(::getpid()) + "_" +
                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(directory_);
        std::filesystem::create_directories(directory_);
        manifest::get_router(facts_, k_z0).intra_chip_downstream_edges.at(0).at(0).fields.at(0).free_slots =
            manifest::StreamReg<uint32_t>{manifest::stream_reg_at(
                22, k_z0_edge_free_slots_address, StreamRole::DOWNSTREAM_FREE_SLOTS)};
    }
    void TearDown() override { std::filesystem::remove_all(directory_); }

    // Captures E0 with its sender channel's free_slots reading `sender_count` at `sender_t_ns`, and Z0 with its edge's
    // reading `edge_count` at `edge_t_ns`.
    RankCapture capture_routers(uint32_t sender_count, uint64_t sender_t_ns, uint32_t edge_count, uint64_t edge_t_ns) {
        const std::filesystem::path bin_path = directory_ / "capture.bin";
        capture::CaptureRecord record;
        record.chips.push_back(
            capture::ChipRecord{.path = FabricNodeId(MeshId{0}, 0), .location = capture::ChipLocation::FOUND});
        {
            capture::CaptureBinWriter writer(bin_path);
            record.chips[0].routers.push_back(writer.append_router(
                capture::RouterTarget{
                    .router = {.path = manifest::parse_router_path("M0/C0/E0")},
                    .location = capture::CoreLocation::FOUND},
                {},
                make_full_read(k_e0_sender_free_slots_address, sender_count, sender_t_ns)));
            record.chips[0].routers.push_back(writer.append_router(
                capture::RouterTarget{
                    .router = {.path = manifest::parse_router_path("M0/C0/Z0")},
                    .location = capture::CoreLocation::FOUND},
                {},
                make_full_read(k_z0_edge_free_slots_address, edge_count, edge_t_ns)));
            const capture::FinishedBin finished = writer.finish();
            record.bin_size_bytes = finished.size_bytes;
            record.bin_blake3 = finished.blake3;
        }
        loaded_.emplace(std::move(record), bin_path);
        const capture::ChipRecord& chip_record = loaded_->get_record().chips[0];
        RankCapture rank_capture;
        rank_capture.routers.push_back(pair_router(k_e0, "M0/C0/E0", chip_record, chip_record.routers[0]));
        rank_capture.routers.push_back(pair_router(k_z0, "M0/C0/Z0", chip_record, chip_record.routers[1]));
        return rank_capture;
    }

    manifest::ManifestFacts facts_ = manifest::make_facts_with_every_part();

private:
    // A full read: the L1, then one register reading `count`.
    static capture::CapturedCore make_full_read(uint32_t register_address, uint32_t count, uint64_t t_ns) {
        std::vector<std::byte> word(sizeof(count));
        std::memcpy(word.data(), &count, sizeof(count));
        return {
            .reads = {
                {.address = k_l1.address,
                 .size_bytes = static_cast<uint32_t>(k_l1.size_bytes),
                 .t_ns = 1,
                 .bytes = std::vector<std::byte>(k_l1.size_bytes)},
                {.address = register_address, .size_bytes = 4, .t_ns = t_ns, .bytes = std::move(word)},
            }};
    }

    RouterCapture pair_router(
        const manifest::RouterRef& ref,
        const std::string& path,
        const capture::ChipRecord& chip_record,
        const capture::RouterRecord& router_record) {
        return RouterCapture(
            PairedRouter{
                .ref = ref,
                .path = path,
                .router = manifest::find_router(facts_, ref),
                .chip_record = &chip_record,
                .record = &router_record},
            *loaded_,
            k_l1);
    }

    std::filesystem::path directory_;
    std::optional<capture::LoadedCapture> loaded_;
};

TEST_F(DecodeUncreditedAtPeerTest, IsTheProducersUncreditedLessTheChannelsUnsent) {
    // 3 unsent in E0's channel, and 5 slots Z0 hasn't had credited back.
    const RankCapture rank_capture = capture_routers(k_depth - 3, 100, k_depth - 5, 130);

    const std::optional<UncreditedAtPeer> uncredited =
        find_uncredited_at_peer(rank_capture.routers[0], 0, 0, rank_capture.routers[1]);

    ASSERT_TRUE(uncredited.has_value());
    EXPECT_EQ(uncredited->value, 2);
    EXPECT_EQ(uncredited->unsent, 3u);
    EXPECT_EQ(uncredited->producer_uncredited, 5u);
    EXPECT_EQ(uncredited->read_apart_ns, 30u);
    EXPECT_EQ(
        uncredited->producer_edge,
        "M0/C0/Z0/" + format_fields_member_region_path(format_edge_region_path({.vc = 0, .number = 1}), 0, "free_slots"));
}

TEST_F(DecodeUncreditedAtPeerTest, CountAboveTheDepthHasNone) {
    const RankCapture rank_capture = capture_routers(k_depth + 1, 100, 0, 100);

    EXPECT_EQ(find_uncredited_at_peer(rank_capture.routers[0], 0, 0, rank_capture.routers[1]), std::nullopt);
}

TEST_F(DecodeUncreditedAtPeerTest, RankAnalysisCoversEverySenderChannelAndFindsANegativeOne) {
    // 6 unsent, but only 4 uncredited at the producer: read while the routers moved.
    const RankCapture rank_capture = capture_routers(k_depth - 6, 100, k_depth - 4, 100);
    std::vector<Finding> findings;

    const std::vector<SenderChannelUncredited> channels = analyze_uncredited_at_peer(rank_capture, findings);

    // E0's VC0 and VC1 sender channels, then Z0's two VC0 sender channels.
    ASSERT_EQ(channels.size(), 4u);
    EXPECT_EQ(channels[0].channel, (manifest::SenderChannelRef{.router = k_e0, .vc = 0, .channel = 0}));
    ASSERT_TRUE(channels[0].uncredited_at_peer.has_value());
    EXPECT_EQ(channels[0].uncredited_at_peer->value, -2);
    // No other channel is fed by a sibling.
    for (size_t index = 1; index < channels.size(); ++index) {
        EXPECT_EQ(channels[index].uncredited_at_peer, std::nullopt) << index;
    }
    ASSERT_EQ(findings.size(), 1u);
    EXPECT_EQ(findings[0].code, FindingCode::UNCREDITED_AT_PEER_NEGATIVE);
    EXPECT_EQ(findings[0].paths.at(0), "M0/C0/E0/" + format_channel_region_path({.vc = 0, .channel = 0}));
}

}  // namespace
}  // namespace tt::tt_fabric::decode
