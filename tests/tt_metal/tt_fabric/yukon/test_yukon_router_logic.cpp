// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests for the Yukon router logic. No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fabric/fabric_edm_packet_header.hpp"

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

}  // namespace
}  // namespace tt::tt_fabric
