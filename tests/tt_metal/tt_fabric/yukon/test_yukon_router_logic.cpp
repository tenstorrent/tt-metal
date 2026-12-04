// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests for the Yukon router logic. No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fabric/fabric_edm_packet_header.hpp"
#include "fabric/hw/inc/yukon/router_types.hpp"

namespace tt::tt_fabric {
namespace {

// YukonPacketHeader inherits its common prefix from PacketHeaderBase, so it is not standard-layout.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
TEST(YukonHeader, SizeAndLayout) {
    EXPECT_EQ(sizeof(YukonPacketHeader), 64u);
    EXPECT_EQ(alignof(YukonPacketHeader), 16u);
    EXPECT_EQ(offsetof(YukonPacketHeader, command_fields), 0u);
    EXPECT_EQ(offsetof(YukonPacketHeader, payload_size_bytes), 40u);
    EXPECT_EQ(offsetof(YukonPacketHeader, peer_mask), 44u);
    EXPECT_EQ(offsetof(YukonPacketHeader, src_l1_address), 48u);
}
#pragma GCC diagnostic pop

// The header has no usable constructor (device code builds it in place in L1), so tests view zeroed storage as one.
struct ZeroedHeader {
    alignas(16) unsigned char storage[sizeof(YukonPacketHeader)] = {};
    YukonPacketHeader& get() { return *reinterpret_cast<YukonPacketHeader*>(storage); }
};

TEST(YukonHeader, PeerMaskRoundTrip) {
    ZeroedHeader storage;
    auto& header = storage.get();
    header.to_chip_peer_multicast(0b10100110);
    EXPECT_EQ(header.peer_mask, 0xA6u);
}

TEST(YukonHeader, PullFieldsSurviveCopy) {
    ZeroedHeader storage;
    auto& header = storage.get();
    header.src_l1_address = 0x1234'5678;
    header.transaction_id = 7;
    header.src_noc_x = 3;
    header.src_noc_y = 9;
    header.peer_mask = 0xA6;

    ZeroedHeader copy_storage;
    auto& copy = copy_storage.get();
    std::memcpy(&copy, &header, sizeof(header));
    EXPECT_EQ(copy.src_l1_address, 0x1234'5678u);
    EXPECT_EQ(copy.transaction_id, 7u);
    EXPECT_EQ(copy.src_noc_x, 3u);
    EXPECT_EQ(copy.src_noc_y, 9u);
    EXPECT_EQ(copy.peer_mask, 0xA6u);
}

TEST(RouterTypes, DescriptorIs24Bytes) {
    EXPECT_EQ(sizeof(yukon::FWWriteDMADescriptor), 24u);
    yukon::FWWriteDMADescriptor d{};
    d.cmd_idx = 0xAB;
    d.transfer_size = 0x7FFFF;
    d.src_addr = 0x1122'3344'5566'7788ull;
    d.dest_addr = 0x99AA'BBCC'DDEE'FF00ull;
    d.target = 5;
    d.completion_sw = 1;
    EXPECT_EQ(d.cmd_idx, 0xABu);
    EXPECT_EQ(d.transfer_size, 0x7FFFFu);
    EXPECT_EQ(d.src_addr, 0x1122'3344'5566'7788ull);
    EXPECT_EQ(d.dest_addr, 0x99AA'BBCC'DDEE'FF00ull);
    EXPECT_EQ(d.target, 5u);
    EXPECT_EQ(d.completion_sw, 1u);
    uint8_t raw[24];
    std::memcpy(raw, &d, sizeof(d));
    uint64_t src = 0;
    std::memcpy(&src, raw + 4, sizeof(src));
    EXPECT_EQ(src, 0x1122'3344'5566'7788ull);
}

TEST(RouterTypes, Constants) {
    EXPECT_EQ(yukon::kNumDmaQueues, 8u);
    EXPECT_EQ(yukon::kDmaQueueDepth, 8u);
    EXPECT_EQ(yukon::kCommonQueueDepth, 200u);
    EXPECT_EQ(yukon::kMaxChunkBytes, 4352u);
    EXPECT_EQ(yukon::kMaxScatterChunks, 4u);
    EXPECT_EQ(yukon::kMaxModules, 8u);
    EXPECT_EQ(yukon::kMaxClustersPerModule, 3u);
}

TEST(RouterTypes, SlotPick) {
    EXPECT_EQ(yukon::pick_slots_per_worker(64 * 1024, 12, 64), 32u);
    EXPECT_EQ(yukon::pick_slots_per_worker(4096, 12, 64), 2u);
    EXPECT_EQ(yukon::pick_slots_per_worker(1000, 12, 64), 0u);
    // Exact fit and one-byte-short boundary for 1 slot: 12 * 1 * 64 * 2 = 1536.
    EXPECT_EQ(yukon::pick_slots_per_worker(1536, 12, 64), 1u);
    EXPECT_EQ(yukon::pick_slots_per_worker(1535, 12, 64), 0u);
}

TEST(RouterTypes, SlotPickDegenerateInputs) {
    EXPECT_EQ(yukon::pick_slots_per_worker(64 * 1024, 0, 64), 0u);
    EXPECT_EQ(yukon::pick_slots_per_worker(64 * 1024, 12, 0), 0u);
    // Must not overflow 32-bit math.
    EXPECT_EQ(yukon::pick_slots_per_worker(0xFFFF'FFFFu, 0xFFFF'FFFFu, 0xFFFF'FFFFu), 0u);
}

TEST(RouterTypes, StatusBlockAndStatusEnum) {
    EXPECT_EQ(static_cast<uint32_t>(yukon::RouterStatus::Ok), 0u);
    EXPECT_EQ(static_cast<uint32_t>(yukon::RouterStatus::ScatterTooManyChunks), 5u);
    EXPECT_EQ(sizeof(yukon::ErrorStatusBlock), 16u);
}

}  // namespace
}  // namespace tt::tt_fabric
