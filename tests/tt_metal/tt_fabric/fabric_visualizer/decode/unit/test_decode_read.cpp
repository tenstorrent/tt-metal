// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Typed read: a router's capture, written by capture's own .bin writer, read back region by region as each region's
// type; and the router analyses that read a region of it. No device.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include <unistd.h>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_files.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_load.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

namespace tt::tt_fabric::decode {
namespace {

using manifest::L1At;
using manifest::StreamReg;

// The captured L1: 0x400 bytes from 0x1000, each byte the low byte of its offset into the L1.
constexpr manifest::L1Range k_l1{.address = 0x1000, .size_bytes = 0x400};
constexpr uint64_t k_register_address = 0xffb40028;
constexpr uint64_t k_l1_read_t_ns = 20;
constexpr uint64_t k_register_read_t_ns = 30;

std::vector<std::byte> make_l1_bytes() {
    std::vector<std::byte> bytes(k_l1.size_bytes);
    for (size_t offset = 0; offset < bytes.size(); ++offset) {
        bytes[offset] = static_cast<std::byte>(offset);
    }
    return bytes;
}

std::vector<std::byte> make_word_bytes(uint32_t word) {
    std::vector<std::byte> bytes(sizeof(word));
    std::memcpy(bytes.data(), &word, sizeof(word));
    return bytes;
}

// The uint32_t make_l1_bytes puts at `offset` into the L1.
uint32_t get_l1_word(uint32_t offset) {
    uint32_t word = 0;
    for (uint32_t byte = 0; byte < sizeof(word); ++byte) {
        word |= ((offset + byte) & 0xff) << (8 * byte);
    }
    return word;
}

capture::CapturedRead make_l1_read() {
    return {.address = k_l1.address, .size_bytes = k_l1.size_bytes, .t_ns = k_l1_read_t_ns, .bytes = make_l1_bytes()};
}

capture::CapturedRead make_register_read(uint32_t word) {
    return {
        .address = k_register_address, .size_bytes = 4, .t_ns = k_register_read_t_ns, .bytes = make_word_bytes(word)};
}

// The full read of a router whose register at k_register_address holds `word`: the L1, then the register.
capture::CapturedCore make_full_read(uint32_t word) { return {.reads = {make_l1_read(), make_register_read(word)}}; }

L1At<uint32_t> make_words(uint64_t address, uint32_t num_elements, uint32_t element_size = 4) {
    return manifest::register_l1_region<uint32_t>(static_cast<uint32_t>(address), num_elements, element_size);
}

StreamReg<uint32_t> make_stream_register(uint32_t read_mask) {
    StreamReg<uint32_t> stream_register;
    stream_register.address = static_cast<uint32_t>(k_register_address);
    stream_register.read_mask = read_mask;
    stream_register.type = std::string(manifest::get_manifest_type_name<uint32_t>());
    return stream_register;
}

// Captures one router, E0 on M0/C0, with capture's own .bin writer, and loads it back as decode does. Each test gets a
// directory of its own.
class DecodeReadTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory_ =
            std::filesystem::temp_directory_path() / ("fabric_decode_read_" + std::to_string(::getpid()) + "_" +
                                                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(directory_);
        std::filesystem::create_directories(directory_);
    }
    void TearDown() override { std::filesystem::remove_all(directory_); }

    // The router's capture, from its rounds and full read. Without `in_record`, the record has no entry for it.
    const RouterCapture& capture_router(
        const std::vector<capture::CapturedRound>& rounds, const capture::CapturedCore& core, bool in_record = true) {
        const std::filesystem::path bin_path = directory_ / "capture.bin";
        capture::CaptureRecord record;
        record.chips.push_back(
            capture::ChipRecord{.path = FabricNodeId(MeshId{0}, 0), .location = capture::ChipLocation::FOUND});
        {
            capture::CaptureBinWriter writer(bin_path);
            if (in_record) {
                record.chips[0].routers.push_back(writer.append_router(
                    capture::RouterTarget{
                        .router = {.path = manifest::parse_router_path("M0/C0/E0")},
                        .location = capture::CoreLocation::FOUND},
                    rounds,
                    core));
            }
            record.bin = writer.finish();
        }
        loaded_.emplace(std::move(record), bin_path);
        const capture::ChipRecord& chip_record = loaded_->get_record().chips[0];
        capture_.emplace(
            PairedRouter{
                .ref = {.node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::EAST}},
                .path = "M0/C0/E0",
                .router = &router_,
                .chip_record = &chip_record,
                .record = in_record ? chip_record.routers.data() : nullptr},
            *loaded_,
            k_l1);
        return *capture_;
    }

    std::filesystem::path directory_;
    manifest::Router router_;
    std::optional<capture::LoadedCapture> loaded_;
    std::optional<RouterCapture> capture_;
};

// The reads in `values`, failing the test when it holds none.
template <typename T>
RegionReads<T> get_reads(const RegionValues<T>& values) {
    const RegionReads<T>* reads = std::get_if<RegionReads<T>>(&values);
    if (reads == nullptr) {
        const Unread* unread = std::get_if<Unread>(&values);
        throw std::runtime_error(
            unread != nullptr ? "the region is unread: " + unread->message : std::string("the region is inactive"));
    }
    return *reads;
}

// Why `values` is unread, failing the test when it isn't.
template <typename T>
Unread get_unread(const RegionValues<T>& values) {
    const Unread* unread = std::get_if<Unread>(&values);
    if (unread == nullptr) {
        throw std::runtime_error("the region isn't unread");
    }
    return *unread;
}

// An L1 region reads each element at its stride, from the full read's L1 read, at its place in the .bin.
TEST_F(DecodeReadTest, L1RegionReadsEachElementAtItsStride) {
    const RouterCapture& capture = capture_router({}, make_full_read(0));
    ASSERT_EQ(capture.get_read_status(), RouterReadStatus::COMPLETE);

    const RegionReads<uint32_t> reads = get_reads(read_region(capture, make_words(k_l1.address + 0x10, 3, 8)));
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads[0].round, std::nullopt);
    EXPECT_EQ(reads[0].t_ns, k_l1_read_t_ns);
    EXPECT_EQ(reads[0].word, std::nullopt);
    EXPECT_EQ(reads[0].bin_offset, *capture.find_l1_read()->bin_offset + 0x10);
    EXPECT_EQ(reads[0].elements, (std::vector<uint32_t>{get_l1_word(0x10), get_l1_word(0x18), get_l1_word(0x20)}));
}

// A multi-sampled region reads each round that read it, in round order, then the full read.
TEST_F(DecodeReadTest, MultiSampledRegionReadsEachRoundThenTheFullRead) {
    const uint64_t address = k_l1.address + 0x40;
    const std::vector<capture::CapturedRound> rounds = {
        {.round = 0,
         .t_ns = 1,
         .reads = {{.address = address, .size_bytes = 4, .t_ns = 2, .bytes = make_word_bytes(7)}}},
        {.round = 1,
         .t_ns = 3,
         .reads = {{.address = address, .size_bytes = 4, .t_ns = 4, .bytes = make_word_bytes(9)}}},
    };
    const RouterCapture& capture = capture_router(rounds, make_full_read(0));
    L1At<uint32_t> heartbeat = make_words(address, 1);
    heartbeat.multi_sampled = manifest::MultiSampleRole::LOOP_HEARTBEAT;

    const RegionReads<uint32_t> reads = get_reads(read_region(capture, heartbeat));
    ASSERT_EQ(reads.size(), 3u);
    EXPECT_EQ(reads[0].round, 0u);
    EXPECT_EQ(reads[0].t_ns, 2u);
    EXPECT_EQ(reads[0].elements, std::vector<uint32_t>{7});
    EXPECT_EQ(reads[1].round, 1u);
    EXPECT_EQ(reads[1].elements, std::vector<uint32_t>{9});
    EXPECT_EQ(reads[2].round, std::nullopt);
    EXPECT_EQ(reads[2].elements, std::vector<uint32_t>{get_l1_word(0x40)});
}

// An inactive region keeps its bytes as they are, unread as values.
TEST_F(DecodeReadTest, InactiveRegionKeepsItsBytes) {
    const RouterCapture& capture = capture_router({}, make_full_read(0));
    L1At<std::byte> leftover =
        manifest::register_l1_region<std::byte>(static_cast<uint32_t>(k_l1.address + 0x100), 8, 1);
    leftover.active = false;

    const RegionValues<std::byte> values = read_region(capture, leftover);
    const auto* inactive = std::get_if<InactiveRegion>(&values);
    ASSERT_NE(inactive, nullptr);
    const auto* l1 = std::get_if<InactiveL1>(inactive);
    ASSERT_NE(l1, nullptr);
    ASSERT_EQ(l1->bytes.size(), 8u);
    EXPECT_EQ(l1->bytes[0], std::byte{0x00});
    EXPECT_EQ(l1->bytes[7], std::byte{0x07});
    EXPECT_EQ(l1->bin_offset, *capture.find_l1_read()->bin_offset + 0x100);
}

// A region that runs off the captured L1, or whose elements are smaller than its type, has a reason of its own.
TEST_F(DecodeReadTest, RegionUnreadForAReasonOfItsOwn) {
    const RouterCapture& capture = capture_router({}, make_full_read(0));
    EXPECT_EQ(
        get_unread(read_region(capture, make_words(k_l1.address + k_l1.size_bytes - 4, 2))).code,
        UnreadCode::OUTSIDE_CAPTURED_L1);
    EXPECT_EQ(get_unread(read_region(capture, make_words(k_l1.address - 4, 1))).code, UnreadCode::OUTSIDE_CAPTURED_L1);
    EXPECT_EQ(
        get_unread(read_region(capture, make_words(k_l1.address, 2, 2))).code, UnreadCode::TYPE_LARGER_THAN_ELEMENT);
}

// A stream register's value is its word under the read mask, and the whole word is kept.
TEST_F(DecodeReadTest, StreamRegisterIsItsWordUnderTheReadMask) {
    const RouterCapture& capture = capture_router({}, make_full_read(0x12345678));
    const RegionReads<uint32_t> reads = get_reads(read_region(capture, make_stream_register(0x00ffffff)));
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads[0].word, 0x12345678u);
    EXPECT_EQ(reads[0].t_ns, k_register_read_t_ns);
    EXPECT_EQ(reads[0].elements, std::vector<uint32_t>{0x345678});
}

// An inactive register keeps its word, and a register capture didn't read is unread.
TEST_F(DecodeReadTest, StreamRegisterInactiveOrNotCaptured) {
    const RouterCapture& capture = capture_router({}, make_full_read(0xabcd));
    StreamReg<uint32_t> inactive = make_stream_register(0xffffffff);
    inactive.active = false;
    const RegionValues<uint32_t> values = read_region(capture, inactive);
    const auto* region = std::get_if<InactiveRegion>(&values);
    ASSERT_NE(region, nullptr);
    ASSERT_TRUE(std::holds_alternative<InactiveRegister>(*region));
    EXPECT_EQ(std::get<InactiveRegister>(*region).word, 0xabcdu);

    StreamReg<uint32_t> elsewhere = make_stream_register(0xffffffff);
    elsewhere.address += 4;
    EXPECT_EQ(get_unread(read_region(capture, elsewhere)).code, UnreadCode::REGISTER_NOT_CAPTURED);
}

// A router the record has no entry for leaves every region unread for that reason.
TEST_F(DecodeReadTest, RouterNotInRecordLeavesEveryRegionUnread) {
    const RouterCapture& capture = capture_router({}, {}, /*in_record=*/false);
    EXPECT_EQ(capture.get_read_status(), RouterReadStatus::NOT_READ);
    EXPECT_EQ(get_unread(read_region(capture, make_words(k_l1.address, 1))).code, UnreadCode::NOT_IN_RECORD);
    EXPECT_EQ(get_unread(read_region(capture, make_stream_register(0xffffffff))).code, UnreadCode::NOT_IN_RECORD);
}

// A full read whose L1 read failed is partial, and its regions are unread for that reason. A multi-sampled region
// keeps its rounds' reads.
TEST_F(DecodeReadTest, FailedL1ReadLeavesRegionsUnreadButKeepsRounds) {
    const uint64_t address = k_l1.address + 0x40;
    const std::vector<capture::CapturedRound> rounds = {
        {.round = 0,
         .t_ns = 1,
         .reads = {{.address = address, .size_bytes = 4, .t_ns = 2, .bytes = make_word_bytes(5)}}},
    };
    const RouterCapture& capture = capture_router(
        rounds, {.reads = {{.address = k_l1.address, .size_bytes = k_l1.size_bytes, .t_ns = 3, .error = "timed out"}}});
    EXPECT_EQ(capture.get_read_status(), RouterReadStatus::PARTIAL);
    EXPECT_EQ(get_unread(read_region(capture, make_words(address, 1))).code, UnreadCode::L1_READ_FAILED);

    L1At<uint32_t> heartbeat = make_words(address, 1);
    heartbeat.multi_sampled = manifest::MultiSampleRole::LOOP_HEARTBEAT;
    const RegionReads<uint32_t> reads = get_reads(read_region(capture, heartbeat));
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads[0].round, 0u);
    EXPECT_EQ(reads[0].elements, std::vector<uint32_t>{5});
}

// A ring buffer reads each slot as the run's header type, which the manifest names.
TEST_F(DecodeReadTest, RingBufferReadsEachSlotAsTheRunsHeader) {
    using Header = LowLatencyPacketHeaderT<0>;
    const RouterCapture& capture = capture_router({}, make_full_read(0));
    const uint32_t slot_size = 0x100;
    ASSERT_LE(sizeof(Header), slot_size);
    const manifest::RingBuffer ring_buffer =
        manifest::register_ring_buffer<Header>(static_cast<uint32_t>(k_l1.address + 0x100), 2, slot_size);

    manifest::FabricInfo fabric;
    fabric.packet_header = std::string(manifest::get_manifest_type_name<Header>());
    bool visited = false;
    visit_run_packet_header_type(fabric, [&]<typename RunHeader>(std::type_identity<RunHeader>) {
        visited = true;
        EXPECT_TRUE((std::is_same_v<RunHeader, Header>));
        const RegionReads<RunHeader> reads = get_reads(read_ring_buffer<RunHeader>(capture, ring_buffer));
        ASSERT_EQ(reads.size(), 1u);
        ASSERT_EQ(reads[0].elements.size(), 2u);
        const std::vector<std::byte> l1 = make_l1_bytes();
        EXPECT_TRUE(std::ranges::equal(
            std::as_bytes(std::span(&reads[0].elements[1], 1)),
            std::span(l1).subspan(0x100 + slot_size, sizeof(Header))));
    });
    EXPECT_TRUE(visited);

    // A ring buffer holding another header than the run's, and a packet header no header type has, both fail.
    manifest::RingBuffer other_header = ring_buffer;
    other_header.type = "AnotherPacketHeader";
    EXPECT_ANY_THROW(read_ring_buffer<Header>(capture, other_header));
    fabric.packet_header = std::string(manifest::get_manifest_type_name<uint32_t>());
    EXPECT_ANY_THROW(visit_run_packet_header_type(fabric, [](auto) {}));
}

TEST_F(DecodeReadTest, HandshakeIsCompleteWhereThePeerWroteItsMagic) {
    using erisc::datamover::handshake::handshake_info_t;
    // ERISC 0's handshake holds the peer's magic, ERISC 1's the L1's own bytes, and ERISC 2 has no handshake region.
    constexpr uint32_t k_erisc0_handshake = 0x1100;
    constexpr uint32_t k_erisc1_handshake = 0x1120;
    router_.fields.resize(3);
    router_.fields[0].handshake = manifest::register_l1_region<handshake_info_t>(k_erisc0_handshake);
    router_.fields[1].handshake = manifest::register_l1_region<handshake_info_t>(k_erisc1_handshake);
    std::vector<std::byte> l1 = make_l1_bytes();
    const uint32_t magic = erisc::datamover::handshake::MAGIC_HANDSHAKE_VALUE;
    std::memcpy(l1.data() + (k_erisc0_handshake - k_l1.address), &magic, sizeof(magic));
    const RouterCapture& capture = capture_router(
        {},
        {.reads = {
             {.address = k_l1.address,
              .size_bytes = k_l1.size_bytes,
              .t_ns = k_l1_read_t_ns,
              .bytes = std::move(l1)}}});

    const std::vector<EriscHandshake> handshakes = analyze_handshakes(capture);

    ASSERT_EQ(handshakes.size(), 2u);
    EXPECT_EQ(handshakes[0].erisc, 0u);
    EXPECT_TRUE(handshakes[0].analysis.complete);
    EXPECT_EQ(handshakes[1].erisc, 1u);
    EXPECT_FALSE(handshakes[1].analysis.complete);
}

}  // namespace
}  // namespace tt::tt_fabric::decode
