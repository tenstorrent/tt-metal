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
#include "fabric/hw/inc/yukon/address_patcher.hpp"
#include "fabric/hw/inc/yukon/request_expander.hpp"
#include "fabric/hw/inc/yukon/inflight_tracker.hpp"
#include <vector>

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

// Test-local cluster policy: cluster = column group (noc_x / 4).
uint8_t TestClusterOfNoc(uint8_t noc_x, uint8_t /*noc_y*/) { return noc_x / 4; }
uint8_t BadClusterOfNoc(uint8_t /*noc_x*/, uint8_t /*noc_y*/) { return yukon::kMaxClustersPerModule; }

yukon::AddressTable MakeTable() {
    yukon::AddressTable t{};
    for (uint32_t m = 0; m < yukon::kMaxModules; m++) {
        for (uint32_t c = 0; c < yukon::kMaxClustersPerModule; c++) {
            t.base[m][c] = (uint64_t(m + 1) << 40) | (uint64_t(c + 1) << 32);
        }
    }
    t.atomics_offset = 0x1000'0000ull;
    t.valid_module_mask = 0b0000'1111;
    return t;
}

TEST(AddressPatcher, DestUsesClusterBase) {
    const auto t = MakeTable();
    uint64_t out = 0;
    // noc_x=5 -> cluster 1; module 2.
    ASSERT_TRUE(yukon::translate(t, TestClusterOfNoc, 2, 5, 3, 0x1234, false, out));
    EXPECT_EQ(out, t.base[2][1] + yukon::core_offset(5, 3) + 0x1234);
    EXPECT_EQ(yukon::core_offset(5, 3), ((uint64_t(3) << 8) | 5) * (4ull << 20));
}

TEST(AddressPatcher, AtomicAddsOffset) {
    const auto t = MakeTable();
    uint64_t w = 0, a = 0;
    ASSERT_TRUE(yukon::translate(t, TestClusterOfNoc, 1, 9, 2, 0x40, false, w));
    ASSERT_TRUE(yukon::translate(t, TestClusterOfNoc, 1, 9, 2, 0x40, true, a));
    EXPECT_EQ(a - w, t.atomics_offset);
}

TEST(AddressPatcher, InvalidModuleRejected) {
    const auto t = MakeTable();
    uint64_t out = 0xDEAD;
    EXPECT_FALSE(yukon::translate(t, TestClusterOfNoc, 4, 1, 1, 0, false, out));
    EXPECT_FALSE(yukon::translate(t, TestClusterOfNoc, 200, 1, 1, 0, false, out));
    EXPECT_EQ(out, 0xDEADu);
}

TEST(AddressPatcher, OutOfRangeClusterRejected) {
    const auto t = MakeTable();
    uint64_t out = 0xDEAD;
    EXPECT_FALSE(yukon::translate(t, BadClusterOfNoc, 0, 1, 1, 0, false, out));
    EXPECT_EQ(out, 0xDEADu);
}

TEST(AddressPatcher, SrcUsesLocalModule) {
    const auto t = MakeTable();
    const uint8_t local = 3;
    uint64_t src = 0, dst = 0;
    ASSERT_TRUE(yukon::translate(t, TestClusterOfNoc, local, 1, 1, 0x80, false, src));
    ASSERT_TRUE(yukon::translate(t, TestClusterOfNoc, 0, 1, 1, 0x80, false, dst));
    EXPECT_EQ(src, t.base[local][0] + yukon::core_offset(1, 1) + 0x80);
    EXPECT_NE(src, dst);
}

// ---- Request expander ----

// Test-local NoC address encoding: x in bits 48-55, y in 56-63, l1 in the low 32 bits.
uint64_t EncodeNoc(uint8_t x, uint8_t y, uint32_t l1) { return (uint64_t(y) << 56) | (uint64_t(x) << 48) | l1; }
void DecodeNoc(uint64_t a, uint8_t& x, uint8_t& y, uint32_t& l1) {
    x = (a >> 48) & 0xFF;
    y = (a >> 56) & 0xFF;
    l1 = static_cast<uint32_t>(a);
}

constexpr uint8_t kLocal = 0;
constexpr uint8_t kSrcX = 2, kSrcY = 1;
constexpr uint32_t kSrcL1 = 0x1000;
constexpr uint8_t kDstX = 5, kDstY = 3;
constexpr uint32_t kDstL1 = 0x8000;

yukon::AddressTable MakeFullTable() {
    auto t = MakeTable();
    t.valid_module_mask = 0xFF;
    return t;
}

struct Emitted {
    yukon::FWWriteDMADescriptor desc;
    uint8_t dest;
    bool last;
};

struct ExpandResult {
    std::vector<Emitted> out;
    yukon::RouterStatus err = yukon::RouterStatus::Ok;
};

// Drains `ex` (already reset); any error stops the loop and is returned.
ExpandResult Drain(yukon::RequestExpander& ex, const yukon::AddressTable& t) {
    ExpandResult r;
    yukon::FWWriteDMADescriptor d{};
    uint8_t dest = 0;
    bool last = false;
    while (ex.next(t, TestClusterOfNoc, DecodeNoc, d, dest, last, r.err)) {
        r.out.push_back({d, dest, last});
    }
    return r;
}

void FillCommon(YukonPacketHeader& h, NocSendType type, uint16_t size, uint32_t mask) {
    h.noc_send_type = type;
    h.payload_size_bytes = size;
    h.peer_mask = mask;
    h.src_l1_address = kSrcL1;
    h.src_noc_x = kSrcX;
    h.src_noc_y = kSrcY;
}

void MakeWrite(YukonPacketHeader& h, uint16_t size, uint32_t mask) {
    FillCommon(h, NOC_UNICAST_WRITE, size, mask);
    h.command_fields.unicast_write.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
}

uint64_t Xlate(const yukon::AddressTable& t, uint8_t module, uint8_t x, uint8_t y, uint32_t l1, bool atomic) {
    uint64_t out = 0;
    EXPECT_TRUE(yukon::translate(t, TestClusterOfNoc, module, x, y, l1, atomic, out));
    return out;
}

TEST(Expander, UnicastOneChunk) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 4096, 0b10);
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    EXPECT_EQ(ex.num_destinations(), 1u);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, yukon::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 1u);
    const auto& e = r.out[0];
    EXPECT_EQ(e.desc.transfer_size, 4096u);
    EXPECT_EQ(e.desc.target, 1u);
    EXPECT_EQ(e.dest, 1u);
    EXPECT_TRUE(e.last);
    EXPECT_EQ(e.desc.end_data_in_desc, 0u);
    EXPECT_EQ(e.desc.src_addr, Xlate(t, kLocal, kSrcX, kSrcY, kSrcL1, false));
    EXPECT_EQ(e.desc.dest_addr, Xlate(t, 1, kDstX, kDstY, kDstL1, false));
}

TEST(Expander, SplitBoundaries) {
    const auto t = MakeFullTable();
    struct Case {
        NocSendType type;
        uint16_t size;
        size_t chunks;
    };
    const Case cases[] = {
        {NOC_UNICAST_ATOMIC_INC, 0, 1}, {NOC_UNICAST_WRITE, 4352, 1}, {NOC_UNICAST_WRITE, 4353, 2},
        {NOC_UNICAST_WRITE, 13056, 3},
    };
    for (const auto& c : cases) {
        ZeroedHeader s;
        MakeWrite(s.get(), c.size, 0b10);
        s.get().noc_send_type = c.type;
        s.get().command_fields.unicast_seminc.val = 1;
        yukon::RequestExpander ex;
        ex.reset(&s.get(), kLocal);
        auto r = Drain(ex, t);
        ASSERT_EQ(r.err, yukon::RouterStatus::Ok) << c.size;
        ASSERT_EQ(r.out.size(), c.chunks) << c.size;
        if (c.type != NOC_UNICAST_WRITE) {
            continue;
        }
        const uint64_t src0 = Xlate(t, kLocal, kSrcX, kSrcY, kSrcL1, false);
        const uint64_t dst0 = Xlate(t, 1, kDstX, kDstY, kDstL1, false);
        uint32_t total = 0;
        for (size_t i = 0; i < r.out.size(); i++) {
            EXPECT_EQ(r.out[i].desc.src_addr, src0 + i * 4352u);
            EXPECT_EQ(r.out[i].desc.dest_addr, dst0 + i * 4352u);
            EXPECT_EQ(r.out[i].last, i + 1 == r.out.size());
            total += r.out[i].desc.transfer_size;
        }
        EXPECT_EQ(total, c.size);
        if (c.size == 4353) {
            EXPECT_EQ(r.out[0].desc.transfer_size, 4352u);
            EXPECT_EQ(r.out[1].desc.transfer_size, 1u);
        }
    }
}

TEST(Expander, AtomicAndInlineCarryDataInDescriptor) {
    const auto t = MakeFullTable();
    {
        ZeroedHeader s;
        FillCommon(s.get(), NOC_UNICAST_ATOMIC_INC, 0, 0b100);
        s.get().command_fields.unicast_seminc.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
        s.get().command_fields.unicast_seminc.val = 0xCAFE;
        yukon::RequestExpander ex;
        ex.reset(&s.get(), kLocal);
        auto r = Drain(ex, t);
        ASSERT_EQ(r.out.size(), 1u);
        EXPECT_EQ(r.out[0].desc.end_data_in_desc, 1u);
        EXPECT_EQ(r.out[0].desc.transfer_size, 4u);
        EXPECT_EQ(r.out[0].desc.target, 2u);
        EXPECT_EQ(uint32_t(r.out[0].desc.src_addr), 0xCAFEu);
        EXPECT_EQ(r.out[0].desc.dest_addr, Xlate(t, 2, kDstX, kDstY, kDstL1, true));
        EXPECT_TRUE(r.out[0].last);
    }
    {
        ZeroedHeader s;
        FillCommon(s.get(), NOC_UNICAST_INLINE_WRITE, 0, 0b100);
        s.get().command_fields.unicast_inline_write.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
        s.get().command_fields.unicast_inline_write.value = 0xBEEF;
        yukon::RequestExpander ex;
        ex.reset(&s.get(), kLocal);
        auto r = Drain(ex, t);
        ASSERT_EQ(r.out.size(), 1u);
        EXPECT_EQ(r.out[0].desc.end_data_in_desc, 1u);
        EXPECT_EQ(uint32_t(r.out[0].desc.src_addr), 0xBEEFu);
        EXPECT_EQ(r.out[0].desc.dest_addr, Xlate(t, 2, kDstX, kDstY, kDstL1, false));
    }
}

TEST(Expander, MulticastOrder) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 8704, 0b1011'0000);
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    EXPECT_EQ(ex.num_destinations(), 3u);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, yukon::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 6u);
    const uint8_t expected_dest[] = {4, 4, 5, 5, 7, 7};
    for (size_t i = 0; i < 6; i++) {
        EXPECT_EQ(r.out[i].dest, expected_dest[i]);
        EXPECT_EQ(r.out[i].desc.target, expected_dest[i]);
        EXPECT_EQ(r.out[i].last, i % 2 == 1);
        EXPECT_EQ(r.out[i].desc.transfer_size, 4352u);
    }
}

TEST(Expander, FusedWriteThenAtomic) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    FillCommon(s.get(), NOC_FUSED_UNICAST_ATOMIC_INC, 5000, 0b110);
    auto& f = s.get().command_fields.unicast_seminc_fused;
    f.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
    f.semaphore_noc_address = EncodeNoc(7, 4, 0x40);
    f.val = 9;
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, yukon::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 6u);  // per dest: 2 write chunks + 1 atomic
    const uint8_t dests[] = {1, 2};
    for (size_t d = 0; d < 2; d++) {
        const auto& w0 = r.out[d * 3];
        const auto& w1 = r.out[d * 3 + 1];
        const auto& a = r.out[d * 3 + 2];
        EXPECT_EQ(w0.desc.end_data_in_desc, 0u);
        EXPECT_FALSE(w0.last);
        EXPECT_FALSE(w1.last);
        EXPECT_EQ(w1.desc.transfer_size, 5000u - 4352u);
        EXPECT_EQ(a.dest, dests[d]);
        EXPECT_TRUE(a.last);
        EXPECT_EQ(a.desc.end_data_in_desc, 1u);
        EXPECT_EQ(a.desc.transfer_size, 4u);
        EXPECT_EQ(uint32_t(a.desc.src_addr), 9u);
        EXPECT_EQ(a.desc.dest_addr, Xlate(t, dests[d], 7, 4, 0x40, true));
    }
}

TEST(Expander, ScatterContiguousSource) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    FillCommon(s.get(), NOC_UNICAST_SCATTER_WRITE, 700, 0b10);
    auto& sc = s.get().command_fields.unicast_scatter_write;
    sc.chunk_count = 3;
    sc.noc_address[0] = EncodeNoc(5, 3, 0x100);
    sc.noc_address[1] = EncodeNoc(6, 3, 0x200);
    sc.noc_address[2] = EncodeNoc(7, 3, 0x300);
    sc.chunk_size[0] = 100;
    sc.chunk_size[1] = 200;  // last chunk implicit: 400
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, yukon::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 3u);
    const uint32_t sizes[] = {100, 200, 400};
    const uint32_t offs[] = {0, 100, 300};
    const uint8_t xs[] = {5, 6, 7};
    const uint32_t l1s[] = {0x100, 0x200, 0x300};
    for (size_t i = 0; i < 3; i++) {
        EXPECT_EQ(r.out[i].desc.transfer_size, sizes[i]);
        EXPECT_EQ(r.out[i].desc.src_addr, Xlate(t, kLocal, kSrcX, kSrcY, kSrcL1 + offs[i], false));
        EXPECT_EQ(r.out[i].desc.dest_addr, Xlate(t, 1, xs[i], 3, l1s[i], false));
        EXPECT_EQ(r.out[i].last, i == 2);
    }
}

TEST(Expander, ScatterChunkLargerThanMaxIsSplit) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    FillCommon(s.get(), NOC_UNICAST_SCATTER_WRITE, 5000, 0b10);
    auto& sc = s.get().command_fields.unicast_scatter_write;
    sc.chunk_count = 2;
    sc.noc_address[0] = EncodeNoc(5, 3, 0x100);
    sc.noc_address[1] = EncodeNoc(6, 3, 0x200);
    sc.chunk_size[0] = 4400;  // splits into 4352 + 48; second chunk 600
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, yukon::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 3u);
    EXPECT_EQ(r.out[0].desc.transfer_size, 4352u);
    EXPECT_EQ(r.out[1].desc.transfer_size, 48u);
    EXPECT_EQ(r.out[1].desc.dest_addr, Xlate(t, 1, 5, 3, 0x100 + 4352, false));
    EXPECT_EQ(r.out[1].desc.src_addr, Xlate(t, kLocal, kSrcX, kSrcY, kSrcL1 + 4352, false));
    EXPECT_EQ(r.out[2].desc.transfer_size, 600u);
    EXPECT_EQ(r.out[2].desc.dest_addr, Xlate(t, 1, 6, 3, 0x200, false));
    EXPECT_EQ(r.out[2].desc.src_addr, Xlate(t, kLocal, kSrcX, kSrcY, kSrcL1 + 4400, false));
}

TEST(Expander, ScatterFiveChunksRejected) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    FillCommon(s.get(), NOC_UNICAST_SCATTER_WRITE, 500, 0b10);
    s.get().command_fields.unicast_scatter_write.chunk_count = 5;
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    EXPECT_TRUE(r.out.empty());
    EXPECT_EQ(r.err, yukon::RouterStatus::ScatterTooManyChunks);
}

TEST(Expander, SelfBitAndEmptyMaskRejected) {
    const auto t = MakeFullTable();
    for (uint32_t mask : {0b0110u, 0u, 0x100u}) {
        ZeroedHeader s;
        MakeWrite(s.get(), 64, mask);
        yukon::RequestExpander ex;
        ex.reset(&s.get(), 1);
        auto r = Drain(ex, t);
        EXPECT_TRUE(r.out.empty()) << mask;
        EXPECT_EQ(r.err, yukon::RouterStatus::BadPeerMask) << mask;
    }
}

TEST(Expander, UnsupportedOpcodeRejected) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 0b10);
    s.get().noc_send_type = NOC_MULTICAST_WRITE;
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    EXPECT_EQ(r.err, yukon::RouterStatus::BadOpcode);
}

TEST(Expander, InvalidDestModuleRejected) {
    auto t = MakeFullTable();
    t.valid_module_mask = 0b0001;  // module 1 not valid
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 0b10);
    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    auto r = Drain(ex, t);
    EXPECT_TRUE(r.out.empty());
    EXPECT_EQ(r.err, yukon::RouterStatus::BadPeerMask);
}

TEST(Expander, ResumeAfterStop) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 8704, 0b1011'0000);
    yukon::RequestExpander full;
    full.reset(&s.get(), kLocal);
    auto expected = Drain(full, t);
    ASSERT_EQ(expected.out.size(), 6u);

    yukon::RequestExpander ex;
    ex.reset(&s.get(), kLocal);
    yukon::FWWriteDMADescriptor d{};
    uint8_t dest = 0;
    bool last = false;
    yukon::RouterStatus err = yukon::RouterStatus::Ok;
    ASSERT_TRUE(ex.next(t, TestClusterOfNoc, DecodeNoc, d, dest, last, err));
    yukon::RequestExpander resumed = ex;  // router stopped here under backpressure; value-copy the state
    auto rest = Drain(resumed, t);
    ASSERT_EQ(rest.out.size(), 5u);
    EXPECT_EQ(std::memcmp(&d, &expected.out[0].desc, sizeof(d)), 0);
    for (size_t i = 0; i < 5; i++) {
        EXPECT_EQ(std::memcmp(&rest.out[i].desc, &expected.out[i + 1].desc, sizeof(d)), 0);
        EXPECT_EQ(rest.out[i].dest, expected.out[i + 1].dest);
        EXPECT_EQ(rest.out[i].last, expected.out[i + 1].last);
    }
    // The original is independent of the copy and still yields the same remainder.
    auto rest2 = Drain(ex, t);
    EXPECT_EQ(rest2.out.size(), 5u);
}

using yukon::InflightRecord;
using yukon::InflightTracker;
using yukon::kCommonQueueDepth;
using yukon::kDmaQueueDepth;
using yukon::kNumDmaQueues;
using yukon::RouterStatus;

TEST(Tracker, FifoPerQueue) {
    InflightTracker t;
    t.push(0, {1, 10, true, true});
    t.push(0, {2, 11, true, true});
    t.push(3, {9, 99, true, true});
    EXPECT_EQ(t.outstanding(0), 2u);
    EXPECT_EQ(t.outstanding(3), 1u);
    InflightRecord p{};
    bool credit = false;
    RouterStatus err = RouterStatus::Ok;
    ASSERT_TRUE(t.on_completion(0, false, p, credit, err));
    EXPECT_EQ(p.worker, 1);
    EXPECT_EQ(p.txn_id, 10);
    ASSERT_TRUE(t.on_completion(0, false, p, credit, err));
    EXPECT_EQ(p.worker, 2);
    EXPECT_EQ(p.txn_id, 11);
    EXPECT_EQ(t.outstanding(0), 0u);
    EXPECT_EQ(t.outstanding(3), 1u);
}

TEST(Tracker, CreditOnlyOnLastChunk) {
    InflightTracker t;
    t.push(1, {4, 7, false, true});
    t.push(1, {4, 7, false, true});
    t.push(1, {4, 7, true, true});
    InflightRecord p{};
    bool credit = true;
    RouterStatus err = RouterStatus::Ok;
    ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
    EXPECT_FALSE(credit);
    ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
    EXPECT_FALSE(credit);
    ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
    EXPECT_TRUE(credit);
}

TEST(Tracker, HeaderOnlyNoCredit) {
    InflightTracker t;
    t.push(2, {4, 0, true, false});
    InflightRecord p{};
    bool credit = true;
    RouterStatus err = RouterStatus::Ok;
    ASSERT_TRUE(t.on_completion(2, false, p, credit, err));
    EXPECT_FALSE(credit);
    EXPECT_FALSE(p.counted);
}

TEST(Tracker, ErrorCompletionPopsWithoutCredit) {
    InflightTracker t;
    t.push(2, {5, 6, true, true});
    InflightRecord p{};
    bool credit = true;
    RouterStatus err = RouterStatus::Ok;
    ASSERT_TRUE(t.on_completion(2, true, p, credit, err));
    EXPECT_FALSE(credit);
    EXPECT_EQ(p.worker, 5);
    EXPECT_EQ(p.txn_id, 6);
    EXPECT_EQ(t.outstanding(2), 0u);
}

TEST(Tracker, SpuriousCompletionIsError) {
    InflightTracker t;
    InflightRecord p{42, 43, false, false};
    bool credit = true;
    RouterStatus err = RouterStatus::Ok;
    EXPECT_FALSE(t.on_completion(5, false, p, credit, err));
    EXPECT_EQ(err, RouterStatus::SpuriousCompletion);
    EXPECT_TRUE(credit);  // outputs other than err untouched
    EXPECT_EQ(p.worker, 42);
    // Out-of-range queue is treated the same way.
    err = RouterStatus::Ok;
    EXPECT_FALSE(t.on_completion(kNumDmaQueues, false, p, credit, err));
    EXPECT_EQ(err, RouterStatus::SpuriousCompletion);
}

TEST(Tracker, CapacityHonoursCommonQueueKnob) {
    InflightTracker off;
    for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
        ASSERT_TRUE(off.can_push(0));
        off.push(0, {0, static_cast<uint8_t>(i), true, true});
    }
    EXPECT_FALSE(off.can_push(0));
    off.push(0, {0, 99, true, true});  // caller bug: guarded no-op
    EXPECT_EQ(off.outstanding(0), kDmaQueueDepth);
    EXPECT_TRUE(off.can_push(1));  // other queues unaffected

    InflightTracker on(true);
    for (uint32_t i = 0; i < kDmaQueueDepth + 5; i++) {
        ASSERT_TRUE(on.can_push(0)) << i;
        on.push(0, {0, static_cast<uint8_t>(i), true, true});
    }
    EXPECT_EQ(on.outstanding(0), kDmaQueueDepth + 5);
    EXPECT_FALSE(on.can_push(kNumDmaQueues));
}

TEST(Tracker, CommonPoolIsSharedAndFreedOnCompletion) {
    InflightTracker t(true);
    // Queue 0 takes its own 8 plus the entire 200-slot pool.
    for (uint32_t i = 0; i < kDmaQueueDepth + kCommonQueueDepth; i++) {
        ASSERT_TRUE(t.can_push(0)) << i;
        t.push(0, {0, static_cast<uint8_t>(i), true, true});
    }
    EXPECT_FALSE(t.can_push(0));
    // Queue 1 still has its own 8, then none (pool exhausted by queue 0).
    for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
        ASSERT_TRUE(t.can_push(1));
        t.push(1, {1, 0, true, true});
    }
    EXPECT_FALSE(t.can_push(1));
    // A completion on queue 0 returns one common slot, which queue 1 can use.
    InflightRecord p{};
    bool credit = false;
    RouterStatus err = RouterStatus::Ok;
    ASSERT_TRUE(t.on_completion(0, false, p, credit, err));
    EXPECT_TRUE(t.can_push(1));
    t.push(1, {1, 1, true, true});
    EXPECT_FALSE(t.can_push(1));
    EXPECT_FALSE(t.can_push(0));
    // Draining queue 1 below its own depth does not free a common slot.
    for (uint32_t i = 0; i < 3; i++) {
        ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
    }
    EXPECT_EQ(t.outstanding(1), kDmaQueueDepth + 1 - 3);
    // Queue 1's single spilled entry freed exactly one common slot: one more push fits, then the pool is full.
    EXPECT_TRUE(t.can_push(0));
    t.push(0, {0, 0, true, true});
    EXPECT_FALSE(t.can_push(0));
}

}  // namespace
}  // namespace tt::tt_fabric
