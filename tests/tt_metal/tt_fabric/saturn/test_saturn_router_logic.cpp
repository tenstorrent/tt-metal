// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests for the Saturn router logic. No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "fabric/hw/inc/saturn/router_types.hpp"
#include "fabric/hw/inc/saturn/address_patcher.hpp"
#include "fabric/hw/inc/saturn/request_expander.hpp"
#include "fabric/hw/inc/saturn/inflight_tracker.hpp"
#include "fabric/hw/inc/saturn/descriptor_pool.hpp"
#include "fabric/hw/inc/saturn/router_core.hpp"
#include "fabric/hw/inc/saturn/soft_dma_interface.hpp"
#include <algorithm>
#include <deque>
#include <vector>

namespace tt::tt_fabric {
namespace {

TEST(SaturnHeader, SizeAndLayout) {
    EXPECT_EQ(sizeof(SaturnPacketHeader), 64u);
    EXPECT_EQ(alignof(SaturnPacketHeader), 16u);
    EXPECT_EQ(offsetof(SaturnPacketHeader, command_fields), 0u);
    EXPECT_EQ(offsetof(SaturnPacketHeader, payload_size_bytes), 40u);
    EXPECT_EQ(offsetof(SaturnPacketHeader, peer_mask), 44u);
    EXPECT_EQ(offsetof(SaturnPacketHeader, src_l1_address), 48u);
}

TEST(SaturnHeader, NoSrcChId) {
    static_assert(!std::is_base_of_v<PacketHeaderBase<SaturnPacketHeader>, SaturnPacketHeader>);
    static_assert(std::is_standard_layout_v<SaturnPacketHeader>);
    EXPECT_EQ(offsetof(SaturnPacketHeader, noc_send_type), 42u);
    EXPECT_EQ(offsetof(SaturnPacketHeader, reserved0), 43u);
}

// The header has no usable constructor (device code builds it in place in L1), so tests view zeroed storage as one.
struct ZeroedHeader {
    alignas(16) unsigned char storage[sizeof(SaturnPacketHeader)] = {};
    SaturnPacketHeader& get() { return *reinterpret_cast<SaturnPacketHeader*>(storage); }
};

TEST(SaturnHeader, PeerMaskRoundTrip) {
    ZeroedHeader storage;
    auto& header = storage.get();
    header.to_chip_peer_multicast(0b10100110);
    EXPECT_EQ(header.peer_mask, 0xA6u);
}

TEST(SaturnHeader, SettersSetSendType) {
    ZeroedHeader storage;
    auto& h = storage.get();

    h.to_noc_unicast_write(NocUnicastCommandHeader{0x1000}, 96);
    EXPECT_EQ(h.noc_send_type, NOC_UNICAST_WRITE);
    EXPECT_EQ(h.command_fields.unicast_write.noc_address, 0x1000u);
    EXPECT_EQ(h.payload_size_bytes, 96u);

    h.to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{0x2000, 5, false});
    EXPECT_EQ(h.noc_send_type, NOC_UNICAST_ATOMIC_INC);
    EXPECT_EQ(h.command_fields.unicast_seminc.noc_address, 0x2000u);
    EXPECT_EQ(h.command_fields.unicast_seminc.val, 5u);
    EXPECT_FALSE(h.command_fields.unicast_seminc.flush);
    EXPECT_EQ(h.payload_size_bytes, 0u);

    h.to_noc_unicast_inline_write(NocUnicastInlineWriteCommandHeader{0x3000, 0xCAFE});
    EXPECT_EQ(h.noc_send_type, NOC_UNICAST_INLINE_WRITE);
    EXPECT_EQ(h.command_fields.unicast_inline_write.noc_address, 0x3000u);
    EXPECT_EQ(h.command_fields.unicast_inline_write.value, 0xCAFEu);
    EXPECT_EQ(h.payload_size_bytes, 0u);

    h.to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{0x4000, 0x4100, 3, true}, 64);
    EXPECT_EQ(h.noc_send_type, NOC_FUSED_UNICAST_ATOMIC_INC);
    EXPECT_EQ(h.command_fields.unicast_seminc_fused.noc_address, 0x4000u);
    EXPECT_EQ(h.command_fields.unicast_seminc_fused.semaphore_noc_address, 0x4100u);
    EXPECT_EQ(h.command_fields.unicast_seminc_fused.val, 3u);
    EXPECT_TRUE(h.command_fields.unicast_seminc_fused.flush);
    EXPECT_EQ(h.payload_size_bytes, 64u);

    h.to_noc_unicast_scatter_write(NocUnicastScatterCommandHeader({0x5000, 0x5100}, {32}), 64);
    EXPECT_EQ(h.noc_send_type, NOC_UNICAST_SCATTER_WRITE);
    EXPECT_EQ(h.command_fields.unicast_scatter_write.chunk_count, 2u);
    EXPECT_EQ(h.command_fields.unicast_scatter_write.noc_address[0], 0x5000u);
    EXPECT_EQ(h.command_fields.unicast_scatter_write.noc_address[1], 0x5100u);
    EXPECT_EQ(h.command_fields.unicast_scatter_write.chunk_size[0], 32u);
    EXPECT_EQ(h.payload_size_bytes, 64u);

    h.to_chip_peer_multicast(0x0Cu);
    EXPECT_EQ(h.peer_mask, 0x0Cu);
}

TEST(SaturnHeader, PullFieldsSurviveCopy) {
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
    EXPECT_EQ(sizeof(saturn::FWWriteDMADescriptor), 24u);
    saturn::FWWriteDMADescriptor d{};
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

// Credits are NoC atomics, which only reach word 0 of a 16 B block: every txn counter and publish counter owns 16 B.
TEST(RouterTypes, CreditCounterAddressesAre16ByteStrided) {
    EXPECT_EQ(saturn::kTxnCounterBytes, 16u);
    EXPECT_EQ(saturn::kPublishCounterStride % 16, 0u);
    constexpr uint32_t kBase = 0x1000;
    for (uint32_t txn = 0; txn < 16; txn++) {
        EXPECT_EQ(saturn::txn_counter_addr(kBase, txn), kBase + txn * 16) << "txn " << txn;
        EXPECT_EQ(saturn::txn_counter_addr(kBase, txn) % 16, 0u) << "txn " << txn;
    }
    EXPECT_EQ(offsetof(saturn::SaturnWorkerConnectionL1, free_slots) % 16, 0u);
}

// The worker connection record (one per sender DM at MEM_T6_NEO_WORKER_CONN_BASE): the router's free-slot atomic target
// and the a2a API's header staging slot (a NoC source) are both 16 B aligned.
TEST(RouterTypes, WorkerConnectionRecordLayout) {
    EXPECT_EQ(sizeof(saturn::SaturnWorkerConnectionL1), 128u);
    EXPECT_EQ(offsetof(saturn::SaturnWorkerConnectionL1, free_slots), 16u);
    EXPECT_EQ(offsetof(saturn::SaturnWorkerConnectionL1, published), 28u);
    EXPECT_EQ(offsetof(saturn::SaturnWorkerConnectionL1, local_node), 32u);
    EXPECT_EQ(offsetof(saturn::SaturnWorkerConnectionL1, header_staging), 64u);
    EXPECT_GE(sizeof(saturn::SaturnWorkerConnectionL1::header_staging), sizeof(SaturnPacketHeader));
}

TEST(RouterTypes, Constants) {
    EXPECT_EQ(saturn::kNumDmaQueues, 8u);
    EXPECT_EQ(saturn::kDmaQueueDepth, 8u);
    EXPECT_EQ(saturn::kCommonQueueDepth, 200u);
    EXPECT_EQ(saturn::kMaxChunkBytes, 4352u);
    EXPECT_EQ(saturn::kMaxScatterChunks, 4u);
    EXPECT_EQ(saturn::kMaxModules, 8u);
    EXPECT_EQ(saturn::kMaxClustersPerModule, 3u);
}

TEST(RouterTypes, SlotPick) {
    // Per slot: 64 B inbound + 64 B staging = 128 B.
    EXPECT_EQ(saturn::pick_slots_per_worker(64 * 1024, 12, 64, 64), 32u);
    EXPECT_EQ(saturn::pick_slots_per_worker(4096, 12, 64, 64), 2u);
    EXPECT_EQ(saturn::pick_slots_per_worker(1000, 12, 64, 64), 0u);
    // Exact fit and one-byte-short boundary for 1 slot: 12 * 1 * (64 + 64) = 1536.
    EXPECT_EQ(saturn::pick_slots_per_worker(1536, 12, 64, 64), 1u);
    EXPECT_EQ(saturn::pick_slots_per_worker(1535, 12, 64, 64), 0u);
    // The staging entry is counted at its own size, not as a second header: 12 * 2 * (64 + 128) = 4608 > 4096.
    EXPECT_EQ(saturn::pick_slots_per_worker(4096, 12, 64, 128), 1u);
    EXPECT_EQ(saturn::pick_slots_per_worker(4608, 12, 64, 128), 2u);
}

// The builder sizes slots with the real staging entry; the TT-sim sender counts keep their slot counts.
TEST(RouterTypes, SlotPickWithRouterStagingEntry) {
    constexpr uint32_t kBudget = 24 * 1024;
    const uint32_t staging = sizeof(saturn::RouterStagedEntry);
    EXPECT_GT(staging, saturn::kInboundSlotBytes);
    EXPECT_EQ(saturn::pick_slots_per_worker(kBudget, 24, saturn::kInboundSlotBytes, staging), 4u);  // Column modules
    EXPECT_EQ(saturn::pick_slots_per_worker(kBudget, 56, saturn::kInboundSlotBytes, staging), 2u);  // Row modules
}

TEST(RouterTypes, SlotPickDegenerateInputs) {
    EXPECT_EQ(saturn::pick_slots_per_worker(64 * 1024, 0, 64, 64), 0u);
    EXPECT_EQ(saturn::pick_slots_per_worker(64 * 1024, 12, 0, 0), 0u);
    // Must not overflow 32-bit math.
    EXPECT_EQ(saturn::pick_slots_per_worker(0xFFFF'FFFFu, 0xFFFF'FFFFu, 0xFFFF'FFFFu, 0xFFFF'FFFFu), 0u);
}

TEST(RouterTypes, StatusBlockAndStatusEnum) {
    EXPECT_EQ(static_cast<uint32_t>(saturn::RouterStatus::Ok), 0u);
    EXPECT_EQ(static_cast<uint32_t>(saturn::RouterStatus::ScatterTooManyChunks), 5u);
    EXPECT_EQ(static_cast<uint32_t>(saturn::RouterStatus::BadTxnId), 7u);
    EXPECT_EQ(sizeof(saturn::ErrorStatusBlock), 16u);
}

// Test-local cluster policy: cluster = column group (noc_x / 4).
uint8_t TestClusterOfNoc(uint8_t noc_x, uint8_t /*noc_y*/) { return noc_x / 4; }
uint8_t BadClusterOfNoc(uint8_t /*noc_x*/, uint8_t /*noc_y*/) { return saturn::kMaxClustersPerModule; }

saturn::AddressTable MakeTable() {
    saturn::AddressTable t{};
    for (uint32_t m = 0; m < saturn::kMaxModules; m++) {
        for (uint32_t c = 0; c < saturn::kMaxClustersPerModule; c++) {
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
    ASSERT_TRUE(saturn::translate(t, TestClusterOfNoc, 2, 5, 3, 0x1234, false, out));
    EXPECT_EQ(out, t.base[2][1] + saturn::core_offset(5, 3) + 0x1234);
    EXPECT_EQ(saturn::core_offset(5, 3), ((uint64_t(3) << 8) | 5) * (4ull << 20));
}

TEST(AddressPatcher, AtomicAddsOffset) {
    const auto t = MakeTable();
    uint64_t w = 0, a = 0;
    ASSERT_TRUE(saturn::translate(t, TestClusterOfNoc, 1, 9, 2, 0x40, false, w));
    ASSERT_TRUE(saturn::translate(t, TestClusterOfNoc, 1, 9, 2, 0x40, true, a));
    EXPECT_EQ(a - w, t.atomics_offset);
}

TEST(AddressPatcher, InvalidModuleRejected) {
    const auto t = MakeTable();
    uint64_t out = 0xDEAD;
    EXPECT_FALSE(saturn::translate(t, TestClusterOfNoc, 4, 1, 1, 0, false, out));
    EXPECT_FALSE(saturn::translate(t, TestClusterOfNoc, 200, 1, 1, 0, false, out));
    EXPECT_EQ(out, 0xDEADu);
}

TEST(AddressPatcher, OutOfRangeClusterRejected) {
    const auto t = MakeTable();
    uint64_t out = 0xDEAD;
    EXPECT_FALSE(saturn::translate(t, BadClusterOfNoc, 0, 1, 1, 0, false, out));
    EXPECT_EQ(out, 0xDEADu);
}

TEST(AddressPatcher, SrcUsesLocalModule) {
    const auto t = MakeTable();
    const uint8_t local = 3;
    uint64_t src = 0, dst = 0;
    ASSERT_TRUE(saturn::translate(t, TestClusterOfNoc, local, 1, 1, 0x80, false, src));
    ASSERT_TRUE(saturn::translate(t, TestClusterOfNoc, 0, 1, 1, 0x80, false, dst));
    EXPECT_EQ(src, t.base[local][0] + saturn::core_offset(1, 1) + 0x80);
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

// Node i -> queue i, module i, all of the 8 modules valid; the local node is kLocal.
saturn::NodeRouteTable IdentityRoutes() {
    saturn::NodeRouteTable r{};
    r.local_node = kLocal;
    r.valid_node_mask = 0xFF;
    for (uint32_t i = 0; i < saturn::kMaxFabricNodes; i++) {
        r.queue_of_node[i] = static_cast<uint8_t>(i);
        r.module_of_node[i] = static_cast<uint8_t>(i);
    }
    return r;
}
const saturn::NodeRouteTable kRoutes = IdentityRoutes();

saturn::AddressTable MakeFullTable() {
    auto t = MakeTable();
    t.valid_module_mask = 0xFF;
    return t;
}

struct Emitted {
    saturn::FWWriteDMADescriptor desc;
    uint8_t dest;
    bool last;
};

struct ExpandResult {
    std::vector<Emitted> out;
    saturn::RouterStatus err = saturn::RouterStatus::Ok;
};

// Drains one destination's stream; returns false (with r.err set) on an error.
bool DrainNode(saturn::RequestExpander& ex, const saturn::AddressTable& t, uint8_t node, ExpandResult& r) {
    saturn::FWWriteDMADescriptor d{};
    uint8_t dest = 0;
    bool last = false;
    while (ex.next_for(node, t, TestClusterOfNoc, DecodeNoc, d, dest, last, r.err)) {
        r.out.push_back({d, dest, last});
    }
    return r.err == saturn::RouterStatus::Ok;
}

// Drains `ex` (already reset) destination by destination in ascending node order; any error stops and is returned.
ExpandResult Drain(saturn::RequestExpander& ex, const saturn::AddressTable& t) {
    ExpandResult r;
    r.err = ex.status();
    for (uint32_t m = ex.pending_nodes(); m != 0 && r.err == saturn::RouterStatus::Ok; m &= m - 1) {
        DrainNode(ex, t, static_cast<uint8_t>(__builtin_ctz(m)), r);
    }
    return r;
}

void FillCommon(SaturnPacketHeader& h, NocSendType type, uint16_t size, uint32_t mask) {
    h.noc_send_type = type;
    h.payload_size_bytes = size;
    h.peer_mask = mask;
    h.src_l1_address = kSrcL1;
    h.src_noc_x = kSrcX;
    h.src_noc_y = kSrcY;
}

void MakeWrite(SaturnPacketHeader& h, uint16_t size, uint32_t mask) {
    FillCommon(h, NOC_UNICAST_WRITE, size, mask);
    h.command_fields.unicast_write.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
}

uint64_t Xlate(const saturn::AddressTable& t, uint8_t module, uint8_t x, uint8_t y, uint32_t l1, bool atomic) {
    uint64_t out = 0;
    EXPECT_TRUE(saturn::translate(t, TestClusterOfNoc, module, x, y, l1, atomic, out));
    return out;
}

TEST(Expander, DescriptorStaticFields) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 8000, 0b0110);  // two destinations, multiple chunks each
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
    ASSERT_GT(r.out.size(), 2u);
    for (const auto& e : r.out) {
        EXPECT_EQ(e.desc.dma_types, saturn::kDmaTypesValue);
        EXPECT_EQ(e.desc.completion_sw, saturn::kCompletionSwRouter);
    }
}

TEST(Expander, UnicastOneChunk) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 4096, 0b10);
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    EXPECT_EQ(ex.num_destinations(), 1u);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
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
        {NOC_UNICAST_ATOMIC_INC, 0, 1},
        {NOC_UNICAST_WRITE, 4352, 1},
        {NOC_UNICAST_WRITE, 4353, 2},
        {NOC_UNICAST_WRITE, 13056, 3},
    };
    for (const auto& c : cases) {
        ZeroedHeader s;
        MakeWrite(s.get(), c.size, 0b10);
        s.get().noc_send_type = c.type;
        s.get().command_fields.unicast_seminc.val = 1;
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        auto r = Drain(ex, t);
        ASSERT_EQ(r.err, saturn::RouterStatus::Ok) << c.size;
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
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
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
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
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
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    EXPECT_EQ(ex.num_destinations(), 3u);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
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
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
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
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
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
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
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
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    EXPECT_TRUE(r.out.empty());
    EXPECT_EQ(r.err, saturn::RouterStatus::ScatterTooManyChunks);
}

TEST(Expander, NodeTableMapsQueueAndModule) {
    const auto t = MakeFullTable();
    auto routes = IdentityRoutes();
    routes.valid_node_mask = (routes.valid_node_mask & ~(1u << 2)) | (1u << 5);  // node 5 takes queue 2 from node 2
    routes.queue_of_node[5] = 2;
    routes.module_of_node[5] = 3;
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 1u << 5);
    saturn::RequestExpander ex;
    ex.reset(&s.get(), routes);
    auto r = Drain(ex, t);
    ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 1u);
    EXPECT_EQ(r.out[0].desc.target, 2u);
    EXPECT_EQ(r.out[0].dest, 2u);
    EXPECT_EQ(r.out[0].desc.dest_addr, Xlate(t, 3, kDstX, kDstY, kDstL1, false));
}

TEST(Expander, SelfBitSkipped) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 64, (1u << kLocal) | (1u << 4));
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    EXPECT_EQ(ex.num_destinations(), 1u);
    auto r = Drain(ex, t);
    EXPECT_EQ(r.err, saturn::RouterStatus::Ok);
    ASSERT_EQ(r.out.size(), 1u);
    EXPECT_EQ(r.out[0].dest, 4u);
    EXPECT_TRUE(r.out[0].last);
}

TEST(Expander, SharedQueueRejected) {
    const auto t = MakeFullTable();
    auto routes = IdentityRoutes();
    routes.queue_of_node[4] = 2;  // nodes 2 and 4 both on queue 2: one queue per destination device is required
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 1u << 4);
    saturn::RequestExpander ex;
    ex.reset(&s.get(), routes);
    auto r = Drain(ex, t);
    EXPECT_TRUE(r.out.empty());
    EXPECT_EQ(r.err, saturn::RouterStatus::BadPeerMask);
    EXPECT_EQ(ex.pending_queues(), 0u);
    EXPECT_EQ(ex.pending_nodes(), 0u);
    EXPECT_EQ(ex.num_destinations(), 0u);
}

TEST(RouteTypes, RemoteNodeMaskStripsLocal) {
    EXPECT_EQ(saturn::remote_node_mask(0b10110u, 1), 0b10100u);
    EXPECT_EQ(saturn::remote_node_mask(0b10110u, 0), 0b10110u);
    EXPECT_EQ(saturn::remote_node_mask(1u << 31, 31), 0u);
}

TEST(Expander, SelfOnlyIsNoop) {
    const auto t = MakeFullTable();
    for (uint32_t mask : {1u << kLocal, 0u}) {
        ZeroedHeader s;
        MakeWrite(s.get(), 64, mask);
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        auto r = Drain(ex, t);
        EXPECT_TRUE(r.out.empty()) << mask;
        EXPECT_EQ(r.err, saturn::RouterStatus::Ok) << mask;
    }
}

TEST(Expander, InvalidNodeRejected) {
    const auto t = MakeFullTable();
    // Node 8 is outside valid_node_mask; node 3 is valid but its queue is out of range.
    auto bad_queue = IdentityRoutes();
    bad_queue.queue_of_node[3] = static_cast<uint8_t>(saturn::kNumDmaQueues);
    auto bad_module = IdentityRoutes();
    bad_module.module_of_node[3] = static_cast<uint8_t>(saturn::kMaxModules);
    struct Case {
        const saturn::NodeRouteTable* routes;
        uint32_t mask;
    };
    const auto identity = IdentityRoutes();
    for (const Case& c : {Case{&identity, 1u << 8}, Case{&bad_queue, 1u << 3}, Case{&bad_module, 1u << 3}}) {
        ZeroedHeader s;
        MakeWrite(s.get(), 64, c.mask);
        saturn::RequestExpander ex;
        ex.reset(&s.get(), *c.routes);
        auto r = Drain(ex, t);
        EXPECT_TRUE(r.out.empty()) << c.mask;
        EXPECT_EQ(r.err, saturn::RouterStatus::BadPeerMask) << c.mask;
    }
}

TEST(Expander, UnsupportedOpcodeRejected) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 0b10);
    s.get().noc_send_type = NOC_MULTICAST_WRITE;
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    EXPECT_EQ(r.err, saturn::RouterStatus::BadOpcode);
}

// Regression (final review I-4): a counted op's transaction id indexes the worker's counter bank, so an id past the
// bank would make the router decrement unrelated worker L1. Header-only ops carry no transaction id.
TEST(Expander, TransactionIdOutOfRangeRejected) {
    const auto t = MakeFullTable();
    for (const NocSendType type : {NOC_UNICAST_WRITE, NOC_FUSED_UNICAST_ATOMIC_INC, NOC_UNICAST_SCATTER_WRITE}) {
        for (const uint8_t txn :
             {uint8_t(saturn::kMaxTransactionIds - 1), uint8_t(saturn::kMaxTransactionIds), uint8_t(0xFF)}) {
            ZeroedHeader s;
            MakeWrite(s.get(), 64, 0b10);
            s.get().noc_send_type = type;
            s.get().transaction_id = txn;
            if (type == NOC_UNICAST_SCATTER_WRITE) {
                auto& sc = s.get().command_fields.unicast_scatter_write;
                sc.chunk_count = 2;
                sc.noc_address[0] = EncodeNoc(5, 3, 0x100);
                sc.noc_address[1] = EncodeNoc(6, 3, 0x200);
                sc.chunk_size[0] = 32;
            }
            saturn::RequestExpander ex;
            ex.reset(&s.get(), kRoutes);
            auto r = Drain(ex, t);
            if (txn < saturn::kMaxTransactionIds) {
                EXPECT_EQ(r.err, saturn::RouterStatus::Ok) << int(type) << " txn " << int(txn);
                EXPECT_FALSE(r.out.empty());
            } else {
                EXPECT_EQ(r.err, saturn::RouterStatus::BadTxnId) << int(type) << " txn " << int(txn);
                EXPECT_TRUE(r.out.empty());
            }
        }
    }
    // Header-only ops ignore the field.
    for (const NocSendType type : {NOC_UNICAST_ATOMIC_INC, NOC_UNICAST_INLINE_WRITE}) {
        ZeroedHeader s;
        FillCommon(s.get(), type, 0, 0b10);
        s.get().transaction_id = 0xFF;
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        EXPECT_EQ(Drain(ex, t).err, saturn::RouterStatus::Ok) << int(type);
    }
}

// Final review M13: a payload op never emits a 0-byte DMA descriptor. A 0-byte write (or a scatter with an empty
// chunk) is rejected; a 0-byte fused write+atomic sends only the atomic.
TEST(Expander, ZeroByteWritesEmitNoEmptyDescriptor) {
    const auto t = MakeFullTable();
    {
        ZeroedHeader s;
        MakeWrite(s.get(), 0, 0b10);
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        auto r = Drain(ex, t);
        EXPECT_EQ(r.err, saturn::RouterStatus::BadOpcode);
        EXPECT_TRUE(r.out.empty());
    }
    {
        ZeroedHeader s;
        FillCommon(s.get(), NOC_FUSED_UNICAST_ATOMIC_INC, 0, 0b110);
        auto& f = s.get().command_fields.unicast_seminc_fused;
        f.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
        f.semaphore_noc_address = EncodeNoc(7, 4, 0x40);
        f.val = 3;
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        auto r = Drain(ex, t);
        ASSERT_EQ(r.err, saturn::RouterStatus::Ok);
        ASSERT_EQ(r.out.size(), 2u);  // one atomic per destination, no data descriptor
        for (size_t i = 0; i < 2; i++) {
            EXPECT_EQ(r.out[i].desc.end_data_in_desc, 1u);
            EXPECT_EQ(uint32_t(r.out[i].desc.src_addr), 3u);
            EXPECT_EQ(r.out[i].desc.dest_addr, Xlate(t, static_cast<uint8_t>(i + 1), 7, 4, 0x40, true));
            EXPECT_TRUE(r.out[i].last);
        }
    }
    // Scatter: an empty middle chunk, or chunks that leave the last one empty.
    for (const uint16_t first : {uint16_t(0), uint16_t(100)}) {
        ZeroedHeader s;
        FillCommon(s.get(), NOC_UNICAST_SCATTER_WRITE, 100, 0b10);
        auto& sc = s.get().command_fields.unicast_scatter_write;
        sc.chunk_count = 2;
        sc.noc_address[0] = EncodeNoc(5, 3, 0x100);
        sc.noc_address[1] = EncodeNoc(6, 3, 0x200);
        sc.chunk_size[0] = first;
        saturn::RequestExpander ex;
        ex.reset(&s.get(), kRoutes);
        auto r = Drain(ex, t);
        EXPECT_EQ(r.err, saturn::RouterStatus::BadOpcode) << first;
        EXPECT_TRUE(r.out.empty());
    }
}

TEST(Expander, InvalidDestModuleRejected) {
    auto t = MakeFullTable();
    t.valid_module_mask = 0b0001;  // module 1 not valid
    ZeroedHeader s;
    MakeWrite(s.get(), 64, 0b10);
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    auto r = Drain(ex, t);
    EXPECT_TRUE(r.out.empty());
    EXPECT_EQ(r.err, saturn::RouterStatus::BadPeerMask);
}

TEST(Expander, ResumeAfterStop) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 8704, 0b1011'0000);
    saturn::RequestExpander full;
    full.reset(&s.get(), kRoutes);
    auto expected = Drain(full, t);
    ASSERT_EQ(expected.out.size(), 6u);

    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    saturn::FWWriteDMADescriptor d{};
    uint8_t dest = 0;
    bool last = false;
    saturn::RouterStatus err = saturn::RouterStatus::Ok;
    ASSERT_TRUE(ex.next_for(4, t, TestClusterOfNoc, DecodeNoc, d, dest, last, err));
    saturn::RequestExpander resumed = ex;  // router stopped here under backpressure; value-copy the state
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

// Each destination is its own stream: draining them in any interleaving yields, per destination, exactly the serial
// sequence (chunks, then the fused atomic last), with last_for_dest once per destination.
TEST(Expander, PerDestinationStreamsIndependent) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    FillCommon(s.get(), NOC_FUSED_UNICAST_ATOMIC_INC, 8704, 0b1011'0000);
    auto& f = s.get().command_fields.unicast_seminc_fused;
    f.noc_address = EncodeNoc(kDstX, kDstY, kDstL1);
    f.semaphore_noc_address = EncodeNoc(7, 4, 0x40);
    f.val = 2;
    saturn::RequestExpander serial;
    serial.reset(&s.get(), kRoutes);
    const auto expected = Drain(serial, t);
    ASSERT_EQ(expected.out.size(), 9u);  // 3 destinations x (2 chunks + atomic)

    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    EXPECT_EQ(ex.pending_nodes(), 0b1011'0000u);
    EXPECT_EQ(ex.pending_queues(), 0b1011'0000u);
    std::vector<Emitted> per_node[8];
    const uint8_t schedule[] = {7, 5, 7, 4, 7, 5, 4, 5, 4};  // round-robin-ish, highest node first
    for (uint8_t node : schedule) {
        Emitted e{};
        saturn::RouterStatus err = saturn::RouterStatus::Ok;
        ASSERT_TRUE(ex.next_for(node, t, TestClusterOfNoc, DecodeNoc, e.desc, e.dest, e.last, err)) << int(node);
        per_node[node].push_back(e);
        if (e.last) {
            EXPECT_EQ((ex.pending_nodes() >> node) & 1u, 0u);
            EXPECT_EQ((ex.pending_queues() >> node) & 1u, 0u);
        }
    }
    EXPECT_EQ(ex.pending_nodes(), 0u);
    EXPECT_EQ(ex.pending_queues(), 0u);
    size_t i = 0;
    for (uint8_t node : {4, 5, 7}) {
        ASSERT_EQ(per_node[node].size(), 3u);
        for (const auto& e : per_node[node]) {
            EXPECT_EQ(std::memcmp(&e.desc, &expected.out[i].desc, sizeof(e.desc)), 0) << i;
            EXPECT_EQ(e.dest, expected.out[i].dest);
            EXPECT_EQ(e.last, expected.out[i].last);
            i++;
        }
    }
    // A finished or never-targeted destination yields nothing and is not an error.
    Emitted e{};
    saturn::RouterStatus err = saturn::RouterStatus::Ok;
    EXPECT_FALSE(ex.next_for(4, t, TestClusterOfNoc, DecodeNoc, e.desc, e.dest, e.last, err));
    EXPECT_EQ(err, saturn::RouterStatus::Ok);
    EXPECT_FALSE(ex.next_for(2, t, TestClusterOfNoc, DecodeNoc, e.desc, e.dest, e.last, err));
    EXPECT_EQ(err, saturn::RouterStatus::Ok);
}

// peek_for builds the next descriptor without consuming it; advance_for consumes it. A refused descriptor is
// therefore rebuilt identically on retry and never lost or duplicated.
TEST(Expander, PeekDoesNotConsume) {
    const auto t = MakeFullTable();
    ZeroedHeader s;
    MakeWrite(s.get(), 8704, 0b100);
    saturn::RequestExpander ex;
    ex.reset(&s.get(), kRoutes);
    Emitted a{}, b{};
    saturn::RouterStatus err = saturn::RouterStatus::Ok;
    ASSERT_TRUE(ex.peek_for(2, t, TestClusterOfNoc, DecodeNoc, a.desc, a.dest, a.last, err));
    ASSERT_TRUE(ex.peek_for(2, t, TestClusterOfNoc, DecodeNoc, b.desc, b.dest, b.last, err));
    EXPECT_EQ(std::memcmp(&a.desc, &b.desc, sizeof(a.desc)), 0);
    EXPECT_FALSE(a.last);
    ex.advance_for(2);
    ASSERT_TRUE(ex.peek_for(2, t, TestClusterOfNoc, DecodeNoc, b.desc, b.dest, b.last, err));
    EXPECT_EQ(b.desc.dest_addr, a.desc.dest_addr + 4352u);
    EXPECT_TRUE(b.last);
    EXPECT_EQ(ex.pending_nodes(), 0b100u);
    ex.advance_for(2);
    EXPECT_EQ(ex.pending_nodes(), 0u);
}

using saturn::InflightRecord;
using saturn::InflightTracker;
using saturn::kCommonQueueDepth;
using saturn::kDmaQueueDepth;
using saturn::kNumDmaQueues;
using saturn::RouterStatus;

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
    // Queue 0's first 8 completions are its own-depth records: they free no common slot.
    InflightRecord p{};
    bool credit = false;
    RouterStatus err = RouterStatus::Ok;
    for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
        ASSERT_TRUE(t.on_completion(0, false, p, credit, err));
        EXPECT_FALSE(p.spilled);
        EXPECT_FALSE(t.can_push(1)) << i;
    }
    // Its first spilled record completing returns one common slot, which queue 1 can use.
    ASSERT_TRUE(t.on_completion(0, false, p, credit, err));
    EXPECT_TRUE(p.spilled);
    EXPECT_TRUE(t.can_push(1));
    t.push(1, {1, 1, true, true});
    EXPECT_FALSE(t.can_push(1));
    EXPECT_FALSE(t.can_push(0));
    // Draining queue 1's own-depth records frees no common slot: its spilled record is still outstanding.
    for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
        ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
        EXPECT_FALSE(p.spilled);
    }
    EXPECT_EQ(t.outstanding(1), 1u);
    EXPECT_FALSE(t.can_push(0));
    EXPECT_FALSE(t.can_push(1)) << "queue 1 is below its depth but its earlier entry may still wait in common";
    // Queue 1's spilled record completing frees exactly one common slot: one more push fits, then the pool is full.
    ASSERT_TRUE(t.on_completion(1, false, p, credit, err));
    EXPECT_TRUE(p.spilled);
    EXPECT_TRUE(t.can_push(0));
    t.push(0, {0, 0, true, true});
    EXPECT_FALSE(t.can_push(0));
}

// A queue below its own depth still spills while an earlier spilled record of it is outstanding (the engine would
// queue the new descriptor behind it in the common queue), and returns to its own depth once that record completes.
TEST(Tracker, PushBehindOutstandingSpillIsSpilled) {
    InflightTracker t(true);
    for (uint32_t i = 0; i < kDmaQueueDepth + 1; i++) {
        t.push(3, {0, 0, true, true});
    }
    InflightRecord p{};
    bool credit = false;
    RouterStatus err = RouterStatus::Ok;
    for (uint32_t i = 0; i < kDmaQueueDepth; i++) {
        ASSERT_TRUE(t.on_completion(3, false, p, credit, err));
    }
    ASSERT_EQ(t.outstanding(3), 1u);
    // Below depth, but the spilled record is outstanding: these pushes take common slots too.
    for (uint32_t i = 0; i < kCommonQueueDepth - 1; i++) {
        ASSERT_TRUE(t.can_push(3)) << i;
        t.push(3, {0, 0, true, true});
    }
    EXPECT_FALSE(t.can_push(3));
    EXPECT_TRUE(t.can_push(4));
    // Drain queue 3 completely: every record but none of its own-depth slots was spilled.
    uint32_t spilled = 0;
    while (t.outstanding(3) != 0) {
        ASSERT_TRUE(t.on_completion(3, false, p, credit, err));
        spilled += p.spilled ? 1 : 0;
    }
    EXPECT_EQ(spilled, kCommonQueueDepth);
    // With nothing spilled outstanding, the queue is back to its own depth first.
    t.push(3, {0, 0, true, true});
    ASSERT_TRUE(t.on_completion(3, false, p, credit, err));
    EXPECT_FALSE(p.spilled);
}

// ---- Router core ----

struct Submission {
    uint8_t queue;
    saturn::FWWriteDMADescriptor desc;
};

// Fake DMA backend modelling engine backpressure: a queue holds up to kDmaQueueDepth descriptors not yet completed,
// plus the shared common pool (when enabled). submit() never refuses (real hardware stalls); a submit while the engine
// is full is recorded in `stalls` and accepted. A correctly configured router never causes one. Tests complete
// descriptors explicitly with complete(); poll_completion() then reports them in order.
struct FakeBackend {
    bool common_enabled;
    std::array<uint32_t, saturn::kNumDmaQueues> unacked{};
    std::array<std::deque<bool>, saturn::kNumDmaQueues> completions;  // scripted error flags
    std::vector<Submission> log;
    uint32_t stalls = 0;

    explicit FakeBackend(bool common = false) : common_enabled(common) {}

    uint32_t spilled() const {
        uint32_t n = 0;
        for (uint32_t u : unacked) {
            n += u > saturn::kDmaQueueDepth ? u - saturn::kDmaQueueDepth : 0;
        }
        return n;
    }
    void submit(uint8_t queue, const saturn::FWWriteDMADescriptor& d) {
        const bool full =
            unacked[queue] >= saturn::kDmaQueueDepth && (!common_enabled || spilled() >= saturn::kCommonQueueDepth);
        if (full) {
            stalls++;
        }
        unacked[queue]++;
        log.push_back({queue, d});
    }
    bool poll_completion(uint8_t queue, bool& error) {
        if (completions[queue].empty()) {
            return false;
        }
        error = completions[queue].front();
        completions[queue].pop_front();
        return true;
    }
    // Completes the oldest `n` unacked descriptors of `queue` (all of them by default).
    void complete(uint8_t queue, bool error = false, uint32_t n = UINT32_MAX) {
        n = std::min(n, unacked[queue]);
        for (uint32_t i = 0; i < n; i++) {
            completions[queue].push_back(error);
        }
        unacked[queue] -= n;
    }
    void complete_all() {
        for (uint8_t q = 0; q < saturn::kNumDmaQueues; q++) {
            complete(q);
        }
    }
    std::vector<saturn::FWWriteDMADescriptor> on_queue(uint8_t queue) const {
        std::vector<saturn::FWWriteDMADescriptor> out;
        for (const auto& s : log) {
            if (s.queue == queue) {
                out.push_back(s.desc);
            }
        }
        return out;
    }
};

// Fake inbound slots: a FIFO of headers per worker. peek() exposes the front; release() frees it.
struct FakeInbound {
    std::array<std::deque<ZeroedHeader>, 4> slots;
    std::array<uint32_t, 4> released{};
    uint32_t peeks = 0;

    SaturnPacketHeader& push(uint8_t worker) { return slots[worker].emplace_back().get(); }
    bool peek(uint8_t worker, const volatile SaturnPacketHeader*& hdr) {
        peeks++;
        if (slots[worker].empty()) {
            return false;
        }
        hdr = &slots[worker].front().get();
        return true;
    }
    void release(uint8_t worker) {
        // Scribble over the slot first: the router must not read it after release.
        std::memset(slots[worker].front().storage, 0xEE, sizeof(SaturnPacketHeader));
        slots[worker].pop_front();
        released[worker]++;
    }
};

struct FakeCredits {
    std::vector<std::pair<uint8_t, uint8_t>> decrements;  // (worker, txn)
    void decrement(uint8_t worker, uint8_t txn) {
        if (txn != saturn::kMaxTransactionIds - 1) {  // RouterFixture::kFillerTxn
            decrements.emplace_back(worker, txn);
        }
    }
};

struct FakeStatus {
    uint32_t fails = 0;
    saturn::RouterStatus status = saturn::RouterStatus::Ok;
    uint8_t queue = 0, dest = 0, worker = 0, txn = 0;
    void fail(saturn::RouterStatus s, uint8_t q, uint8_t d, uint8_t w, uint8_t t, uint32_t /*detail*/) {
        fails++;
        status = s;
        queue = q;
        dest = d;
        worker = w;
        txn = t;
    }
};

saturn::RouterConfig MakeConfig(bool common_queue = false) {
    saturn::RouterConfig c{};
    c.routes = IdentityRoutes();
    c.num_workers = 4;
    c.slots_per_worker = 4;
    c.common_queue_enabled = common_queue;
    c.max_chunk_bytes = saturn::kMaxChunkBytes;
    return c;
}

saturn::RouterConfig MakeConfig(uint8_t num_workers, uint8_t slots_per_worker) {
    saturn::RouterConfig c = MakeConfig();
    c.num_workers = num_workers;
    c.slots_per_worker = slots_per_worker;
    return c;
}

template <uint32_t MaxInboundSlots = 32>
struct RouterFixture {
    saturn::AddressTable table = MakeFullTable();
    saturn::DescriptorPoolStorage pool_storage{};
    FakeBackend backend;
    FakeInbound inbound;
    FakeCredits credits;
    FakeStatus status;
    // Source core stamped by each inbound channel (worker). Distinct by default. The router's ordering gate keys on
    // the channel (request queue), not on these, so tests vary them to show they do not matter.
    std::array<uint8_t, 4> src_x{kSrcX, kSrcX + 1, kSrcX + 2, kSrcX + 3};
    static constexpr uint8_t kFillerSrcX = kSrcX + 8;
    static constexpr uint8_t kFillerTxn = saturn::kMaxTransactionIds - 1;  // reserved for fillers in these tests
    static constexpr uint32_t kFillerTag = 0x100000;
    saturn::RouterCore<FakeBackend, FakeInbound, FakeCredits, FakeStatus, MaxInboundSlots> core;

    explicit RouterFixture(bool common_queue = false) : RouterFixture(MakeConfig(common_queue)) {}
    explicit RouterFixture(const saturn::RouterConfig& config) :
        backend(config.common_queue_enabled),
        core(config, table, TestClusterOfNoc, DecodeNoc, backend, inbound, credits, status, pool_storage) {}

    // Saturates `queue` the way real traffic does: `n` filler descriptors (one multi-chunk request on `worker`'s
    // channel, fully submitted, so it holds nothing back) that stay in flight until free_queue(). Fillers owe no credit
    // to tests (FakeCredits drops them) and are hidden from tags_on(). Call before queueing the traffic under test.
    void saturate(uint8_t queue, uint32_t n = saturn::kDmaQueueDepth, uint8_t worker = 3) {
        auto& h = inbound.push(worker);
        MakeWrite(h, static_cast<uint16_t>(n * saturn::kMaxChunkBytes), 1u << queue);
        h.src_noc_x = kFillerSrcX;
        h.command_fields.unicast_write.noc_address = EncodeNoc(kDstX, kDstY, kFillerTag);
        h.transaction_id = kFillerTxn;
        // Four steps (a multiple of every worker count used here) leave the intake round-robin where it started, so
        // arrival order of the traffic under test is unaffected by the filler step.
        EXPECT_TRUE(steps(4));
        EXPECT_GE(backend.unacked[queue], n) << "filler worker " << int(worker) << " not staged";
        fillers[queue] = n;
    }
    // Completes the fillers of `queue` (they are the oldest in flight), freeing that capacity.
    void free_queue(uint8_t queue) {
        backend.complete(queue, false, fillers[queue]);
        fillers[queue] = 0;
    }
    std::array<uint32_t, saturn::kNumDmaQueues> fillers{};

    // Each request is tagged by its destination L1 address so tests can identify its descriptors.
    void write(uint8_t worker, uint32_t mask, uint32_t tag, uint8_t txn, uint16_t size = 64) {
        auto& h = inbound.push(worker);
        MakeWrite(h, size, mask);
        h.src_noc_x = src_x[worker];
        h.command_fields.unicast_write.noc_address = EncodeNoc(kDstX, kDstY, tag);
        h.transaction_id = txn;
    }
    void atomic(uint8_t worker, uint32_t mask, uint32_t tag) {
        auto& h = inbound.push(worker);
        FillCommon(h, NOC_UNICAST_ATOMIC_INC, 0, mask);
        h.src_noc_x = src_x[worker];
        h.command_fields.unicast_seminc.noc_address = EncodeNoc(kDstX, kDstY, tag);
        h.command_fields.unicast_seminc.val = 1;
    }
    bool steps(uint32_t n) {
        bool ok = true;
        for (uint32_t i = 0; i < n; i++) {
            ok = core.step();
        }
        return ok;
    }
    // Tags (destination L1 address) of the descriptors submitted to `queue`, in submission order.
    std::vector<uint32_t> tags_on(uint8_t queue) const {
        std::vector<uint32_t> out;
        for (const auto& d : backend.on_queue(queue)) {
            const uint32_t tag = tag_of(queue, d);
            if (tag < kFillerTag) {
                out.push_back(tag);
            }
        }
        return out;
    }
    uint32_t tag_of(uint8_t queue, const saturn::FWWriteDMADescriptor& d) const {
        const uint64_t base = Xlate(table, queue, kDstX, kDstY, 0, d.end_data_in_desc == 1);
        return static_cast<uint32_t>(d.dest_addr - base);
    }
};

TEST(RouterCore, UnicastEndToEnd) {
    RouterFixture<> f;
    f.write(1, 1u << 2, 0x8000, 5);
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.backend.log.size(), 1u);
    EXPECT_EQ(f.backend.log[0].queue, 2u);
    EXPECT_EQ(f.backend.log[0].desc.dest_addr, Xlate(f.table, 2, kDstX, kDstY, 0x8000, false));
    EXPECT_TRUE(f.credits.decrements.empty());
    f.backend.complete(2);
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.credits.decrements.size(), 1u);
    EXPECT_EQ(f.credits.decrements[0], std::make_pair(uint8_t{1}, uint8_t{5}));
    EXPECT_EQ(f.status.fails, 0u);
}

// Teardown drain: the router is idle only with no published header unread, nothing staged and nothing in flight
// (header-only ops such as atomics owe no credit, so a worker cannot wait for them).
TEST(RouterCore, IdleOnlyWhenNothingPendingStagedOrInFlight) {
    RouterFixture<> f;
    EXPECT_TRUE(f.core.idle());
    f.write(1, 1u << 2, 0x8000, 5);
    f.atomic(1, 1u << 2, 0x9000);
    EXPECT_FALSE(f.core.idle()) << "published, not read";
    EXPECT_TRUE(f.core.step());
    EXPECT_FALSE(f.core.idle());
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.backend.log.size(), 2u);
    EXPECT_FALSE(f.core.idle()) << "in flight";
    f.backend.complete(2, false, 2);
    EXPECT_TRUE(f.core.step());
    EXPECT_TRUE(f.core.idle());
    EXPECT_EQ(f.status.fails, 0u);
}

TEST(RouterCore, MulticastCreditsPerDestination) {
    RouterFixture<> f;
    f.write(0, 0b1110, 0x8000, 9, 8704);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.backend.log.size(), 6u);
    for (uint8_t q = 1; q <= 3; q++) {
        EXPECT_EQ(f.backend.on_queue(q).size(), 2u);
    }
    // Completing only the first chunk of each destination owes nothing yet.
    for (uint8_t q = 1; q <= 3; q++) {
        f.backend.complete(q, false, 1);
    }
    EXPECT_TRUE(f.core.step());
    EXPECT_TRUE(f.credits.decrements.empty());
    f.backend.complete_all();
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.credits.decrements.size(), 3u);
    for (const auto& d : f.credits.decrements) {
        EXPECT_EQ(d, std::make_pair(uint8_t{0}, uint8_t{9}));
    }
}

// The Saturn a2a API (a2a/tt-2xx/quasar_saturn/api_impl.h) splits a write into requests of at most 32 KiB, all under
// one transaction id, and presets that counter to requests x remote destinations before publishing. The router must
// owe exactly that many decrements: one per request per destination, however many chunks each request takes.
TEST(RouterCore, A2aSplitWriteOwesOneCreditPerRequestPerDestination) {
    RouterFixture<> f;
    constexpr uint8_t kTxn = 0;
    constexpr uint32_t kRemote = 0b0110;
    ASSERT_EQ(saturn::remote_node_mask(kRemote | (1u << kLocal), kLocal), kRemote);
    f.write(0, kRemote, 0x8000, kTxn, 32768);  // 40 KiB a2a write: 32 KiB, then 8 KiB
    f.write(0, kRemote, 0x10000, kTxn, 8192);
    for (uint32_t i = 0; i < 64 && !f.core.idle(); i++) {
        EXPECT_TRUE(f.core.step());
        f.backend.complete_all();
    }
    EXPECT_TRUE(f.core.idle());
    EXPECT_EQ(f.credits.decrements.size(), 2u * 2u);
    for (const auto& d : f.credits.decrements) {
        EXPECT_EQ(d, std::make_pair(uint8_t{0}, kTxn));
    }
    EXPECT_EQ(f.status.fails, 0u);
}

TEST(RouterCore, FullQueueDoesNotBlockOtherDestinations) {
    RouterFixture<> f;
    f.saturate(2);
    f.write(0, 1u << 2, 0x100, 1);
    f.write(0, 1u << 3, 0x200, 2);
    f.write(0, 1u << 2, 0x300, 3);
    EXPECT_TRUE(f.steps(4));
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x200}));
    EXPECT_TRUE(f.tags_on(2).empty());
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x300}));
}

// An atomic from the same request queue stays behind that queue's parked write, whatever source core it stamps.
TEST(RouterCore, AtomicNeverOvertakesParkedWrite) {
    RouterFixture<> f;
    f.saturate(2);
    f.write(0, 1u << 2, 0x100, 1);
    f.src_x[0] = kSrcX + 5;
    f.atomic(0, 1u << 2, 0x200);
    f.write(0, 1u << 3, 0x300, 3);
    EXPECT_TRUE(f.steps(4));
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/0, /*slot=*/1), 1u << 2) << "the atomic is held on queue 2";
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x300}));
    EXPECT_TRUE(f.tags_on(2).empty());
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x200}));
    // The atomic is header-only: it consumes no transaction id and owes no decrement.
    f.backend.complete_all();
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.credits.decrements.size(), 2u);
    EXPECT_EQ(f.credits.decrements[0].second, 1u);  // poll order: queue 2 before queue 3
    EXPECT_EQ(f.credits.decrements[1].second, 3u);
}

// A multicast parked on one destination still owes it, so a later request from the same request queue to that
// destination must wait; a later same-queue request to a destination the multicast has finished proceeds, as does
// another queue's request (here from the same source core: queues, not cores, are the ordering unit).
TEST(RouterCore, ParkedMulticastHoldsLaterSameWorkerRequests) {
    RouterFixture<> f;
    f.src_x[1] = f.src_x[0];
    f.saturate(2);
    f.write(0, (1u << 2) | (1u << 3), 0x100, 1);  // queue 0: dest 3 completes, dest 2 is parked
    f.write(1, 1u << 2, 0x400, 4);                // queue 1: arrives second, ordered only by DMA queue 2's FIFO
    f.atomic(0, 1u << 3, 0x200);                  // dest 3 already finished by the multicast: proceeds
    f.atomic(0, 1u << 2, 0x300);                  // dest 2 still owed by the multicast: held
    EXPECT_TRUE(f.steps(3));
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/1, /*slot=*/0), 0u);
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/0, /*slot=*/2), 1u << 2);
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x100, 0x200}));
    EXPECT_TRUE(f.tags_on(2).empty());
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x400, 0x300}));
}

TEST(RouterCore, MulticastDoesNotBlockOnSaturatedDest) {
    RouterFixture<> f;
    f.saturate(2);
    f.write(0, (1u << 2) | (1u << 3), 0x100, 1, 8704);  // two chunks per destination
    f.write(0, 1u << 3, 0x9000, 2);
    EXPECT_TRUE(f.steps(3));
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x100, 0x100 + 4352, 0x9000}));
    EXPECT_TRUE(f.tags_on(2).empty());
    // Destination 3 finished, so its credit comes back while destination 2 is still parked.
    f.backend.complete(3);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(
        f.credits.decrements,
        (std::vector<std::pair<uint8_t, uint8_t>>{{uint8_t{0}, uint8_t{1}}, {uint8_t{0}, uint8_t{2}}}));
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x100 + 4352}));
    f.backend.complete_all();
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.credits.decrements.size(), 3u);
    EXPECT_EQ(f.status.fails, 0u);
}

// Requests A..D from one request queue, each stamped with a different source core: still ordered (same queue).
TEST(RouterCore, LaterSameQueueRequestWaitsOnlyForSharedDest) {
    RouterFixture<> f;
    f.saturate(2);
    f.write(0, (1u << 2) | (1u << 3), 0x100, 1);  // A: dest 3 goes, dest 2 parked
    f.src_x[0] = kSrcX + 5;
    f.write(0, 1u << 2, 0x200, 2);  // B: shares dest 2 with A -> held
    f.src_x[0] = kSrcX + 6;
    f.write(0, 1u << 3, 0x300, 3);  // C: dest 3 is done by A -> proceeds
    f.src_x[0] = kSrcX + 7;
    f.write(0, (1u << 2) | (1u << 4), 0x400, 4);  // D: dest 4 proceeds, dest 2 held
    EXPECT_TRUE(f.steps(5));
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/0, /*slot=*/1), 1u << 2) << "B";
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/0, /*slot=*/3), 1u << 2) << "D";
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x100, 0x300}));
    EXPECT_EQ(f.tags_on(4), std::vector<uint32_t>({0x400}));
    EXPECT_TRUE(f.tags_on(2).empty());
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x200, 0x400}));
}

// Worker A's two inbound slots both hold requests parked on a full queue; that must not stop worker B's intake.
TEST(RouterCore, StagingPerSlotNoCrossWorkerHol) {
    RouterFixture<4> f(MakeConfig(/*num_workers=*/2, /*slots_per_worker=*/2));
    f.saturate(2, saturn::kDmaQueueDepth, /*worker=*/1);
    for (uint8_t i = 0; i < 4; i++) {
        f.write(0, 1u << 2, 0x100 * (i + 1), i);
    }
    for (uint8_t i = 0; i < 6; i++) {
        f.write(1, 1u << 3, 0x1000 + 0x100 * i, 10 + i);
    }
    EXPECT_TRUE(f.steps(12));
    EXPECT_EQ(f.inbound.released[0], 2u);  // only as many as A has staging slots
    EXPECT_EQ(f.inbound.released[1], 7u);  // 6 requests plus the saturating filler
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x1000, 0x1100, 0x1200, 0x1300, 0x1400, 0x1500}));
    f.free_queue(2);
    EXPECT_TRUE(f.steps(4));
    EXPECT_EQ(f.inbound.released[0], 4u);
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x200, 0x300, 0x400}));
    EXPECT_EQ(f.status.fails, 0u);
}

// The ordering gate keys on the request queue (inbound channel = one sender DM), not on the source NoC address: a
// later request from another queue is never held behind an earlier one, even when both queues stamp the same
// src_noc; a later request from the same queue is held behind every destination an earlier one still owes, whatever
// src_noc it stamps.
TEST(RouterCore, OrderingKeyedByRequestQueue) {
    RouterFixture<> f;
    f.src_x[1] = f.src_x[0];  // queues 0 and 1 stamp the same source core
    f.saturate(2);
    f.write(0, (1u << 2) | (1u << 3), 0x100, 1);  // queue 0, slot 0: dest 3 goes, dest 2 parked (still owed)
    f.write(1, 1u << 2, 0x200, 2);                // queue 1, slot 0: same src_noc, another queue
    f.src_x[0] = kSrcX + 5;
    f.write(0, (1u << 2) | (1u << 4), 0x300, 3);  // queue 0, slot 1: another src_noc, same queue; dest 4 goes
    EXPECT_TRUE(f.steps(3));
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/1, /*slot=*/0), 0u) << "another queue is independent";
    EXPECT_EQ(f.core.held_queues_of(/*worker=*/0, /*slot=*/1), 1u << 2) << "same queue: held on what it still owes";
    EXPECT_EQ(f.tags_on(3), std::vector<uint32_t>({0x100}));
    EXPECT_EQ(f.tags_on(4), std::vector<uint32_t>({0x300}));
    EXPECT_TRUE(f.tags_on(2).empty());
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x200, 0x300}));
    EXPECT_EQ(f.status.fails, 0u);
}

TEST(RouterCore, PerWorkerOrderAcrossWorkers) {
    RouterFixture<> f;
    f.saturate(2, saturn::kDmaQueueDepth - 1);  // one free slot on queue 2
    f.write(0, 1u << 2, 0x100, 1);              // w1 (worker A)
    f.write(0, 1u << 2, 0x200, 2);              // w2 (worker A)
    f.write(1, 1u << 2, 0x300, 3);              // w3 (worker B)
    for (int i = 0; i < 10; i++) {
        EXPECT_TRUE(f.core.step());
        f.backend.complete(2);  // free queue 2 one descriptor at a time
    }
    const auto order = f.tags_on(2);
    ASSERT_EQ(order.size(), 3u);
    const auto pos = [&](uint32_t tag) { return std::find(order.begin(), order.end(), tag) - order.begin(); };
    EXPECT_LT(pos(0x100), pos(0x200));
    EXPECT_NE(pos(0x300), 3);
    EXPECT_EQ(f.credits.decrements.size(), 3u);
}

TEST(RouterCore, SlotReleasedOnRead) {
    RouterFixture<> f;
    f.saturate(2, saturn::kDmaQueueDepth, /*worker=*/2);  // queue 2 full: nothing more can be submitted
    const size_t filler_log = f.backend.log.size();
    f.write(0, 1u << 2, 0x100, 1);
    f.write(3, 1u << 2, 0x200, 2);
    EXPECT_TRUE(f.core.step());
    EXPECT_EQ(f.inbound.released[0], 1u);
    EXPECT_EQ(f.inbound.released[3], 1u);
    EXPECT_EQ(f.backend.log.size(), filler_log);
    // The released slots were scribbled over; the router works from its staged copies.
    f.free_queue(2);
    EXPECT_TRUE(f.core.step());
    std::vector<uint32_t> tags = f.tags_on(2);
    std::sort(tags.begin(), tags.end());
    EXPECT_EQ(tags, std::vector<uint32_t>({0x100, 0x200}));
}

TEST(RouterCore, SwqErrorFailStops) {
    RouterFixture<> f;
    f.write(1, 1u << 2, 0x100, 7);
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.backend.log.size(), 1u);
    f.backend.complete(2, /*error=*/true);
    f.write(1, 1u << 3, 0x200, 8);
    const uint32_t peeks = f.inbound.peeks;
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_EQ(f.status.status, saturn::RouterStatus::SwqError);
    EXPECT_EQ(f.status.queue, 2u);
    EXPECT_EQ(f.status.dest, 2u);
    EXPECT_EQ(f.status.worker, 1u);
    EXPECT_EQ(f.status.txn, 7u);
    EXPECT_FALSE(f.steps(3));
    EXPECT_EQ(f.backend.log.size(), 1u);
    EXPECT_EQ(f.inbound.peeks, peeks);
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_TRUE(f.credits.decrements.empty());
}

TEST(RouterCore, SelfOnlyRequestCompletesWithoutCredit) {
    RouterFixture<> f;
    f.write(2, 1u << kLocal, 0x100, 4);
    EXPECT_TRUE(f.steps(3));
    EXPECT_TRUE(f.backend.log.empty());
    EXPECT_TRUE(f.credits.decrements.empty());
    EXPECT_EQ(f.status.fails, 0u);
    // The staging slot was released: a following request still goes through.
    f.write(2, 1u << 3, 0x200, 5);
    EXPECT_TRUE(f.steps(2));
    EXPECT_EQ(f.backend.log.size(), 1u);
}

TEST(RouterCore, BadPeerMaskFailStops) {
    RouterFixture<> f;
    f.write(2, (1u << 8) | (1u << 2), 0x100, 4);  // node 8 is not in the route table
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_EQ(f.status.status, saturn::RouterStatus::BadPeerMask);
    EXPECT_EQ(f.status.worker, 2u);
    EXPECT_EQ(f.status.txn, 4u);
    EXPECT_TRUE(f.backend.log.empty());
    f.write(2, 1u << 2, 0x200, 5);
    EXPECT_FALSE(f.steps(2));
    EXPECT_TRUE(f.backend.log.empty());
}

TEST(RouterCore, SpuriousCompletionFailStops) {
    RouterFixture<> f;
    f.write(0, 1u << 2, 0x100, 1);
    EXPECT_TRUE(f.core.step());
    f.backend.completions[2].push_back(false);
    f.backend.completions[2].push_back(false);  // one more than was submitted
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.status, saturn::RouterStatus::SpuriousCompletion);
    EXPECT_EQ(f.status.queue, 2u);
}

// Regression (final review I-2): a completion on a queue with nothing in flight is caught on the step it appears,
// not held until the next submit and matched to that descriptor (which would return the worker's credit while the
// engine may still be reading its source).
TEST(RouterCore, SpuriousCompletionOnIdleQueueFailStops) {
    RouterFixture<> f;
    f.backend.completions[3].push_back(false);  // stray completion, queue 3 idle
    f.write(0, 1u << 3, 0x100, 6);
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_EQ(f.status.status, saturn::RouterStatus::SpuriousCompletion);
    EXPECT_EQ(f.status.queue, 3u);
    EXPECT_FALSE(f.steps(3));
    EXPECT_TRUE(f.credits.decrements.empty());
    EXPECT_TRUE(f.backend.log.empty());
}

TEST(RouterCore, BadTransactionIdFailStops) {
    RouterFixture<> f;
    f.write(1, 1u << 2, 0x100, saturn::kMaxTransactionIds);
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_EQ(f.status.status, saturn::RouterStatus::BadTxnId);
    EXPECT_EQ(f.status.worker, 1u);
    EXPECT_EQ(f.status.txn, saturn::kMaxTransactionIds);
    EXPECT_TRUE(f.backend.log.empty());
    EXPECT_TRUE(f.credits.decrements.empty());
}

// Errors on a queue report the queue's destination module (not the queue index) as dest.
TEST(RouterCore, CompletionErrorReportsDestModule) {
    saturn::RouterConfig c = MakeConfig();
    c.routes.queue_of_node[2] = 5;  // node 2 -> queue 5, module 2 ...
    c.routes.queue_of_node[5] = 2;  // ... node 5 -> queue 2, module 5 (queues stay distinct)
    RouterFixture<> f(c);
    f.write(1, 1u << 2, 0x100, 7);
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.backend.log.size(), 1u);
    EXPECT_EQ(f.backend.log[0].queue, 5u);
    f.backend.complete(5, /*error=*/true);
    EXPECT_FALSE(f.core.step());
    EXPECT_EQ(f.status.status, saturn::RouterStatus::SwqError);
    EXPECT_EQ(f.status.queue, 5u);
    EXPECT_EQ(f.status.dest, 2u);
}

// With the engine modelled as stalling when full, a router that respects its in-flight counters never stalls it,
// even driven to saturation on every queue.
TEST(RouterCore, NeverStallsWithCorrectCapacity) {
    RouterFixture<32> f;
    for (uint8_t q = 0; q < saturn::kNumDmaQueues; q++) {
        if (q == 0) {
            continue;  // queue 0 is the local node in IdentityRoutes
        }
        for (uint8_t i = 0; i < 2 * saturn::kDmaQueueDepth; i++) {
            f.write(q % 4, 1u << q, 0x100 * (i + 1), i);
        }
    }
    for (uint32_t i = 0; i < 72; i++) {
        EXPECT_TRUE(f.core.step());
        for (uint8_t q = 0; q < saturn::kNumDmaQueues; q++) {
            EXPECT_LE(f.backend.unacked[q], saturn::kDmaQueueDepth) << "queue " << int(q);
        }
        if (i % 18 == 17) {  // completions arrive rarely, so queues stay saturated
            f.backend.complete_all();
        }
    }
    uint32_t sent = 0;
    for (const auto& s : f.backend.log) {
        sent += s.queue != 0;
    }
    EXPECT_GT(sent, 7u * saturn::kDmaQueueDepth);  // every queue reached saturation at least once
    EXPECT_EQ(f.backend.stalls, 0u);
    EXPECT_EQ(f.status.fails, 0u);
}

TEST(RouterCore, SubmitsPoolSlotsWithStaticFieldsAndDynamicWrites) {
    RouterFixture<> f;
    f.write(0, 1u << 3, 0x800, 1, 100);
    EXPECT_TRUE(f.core.step());
    ASSERT_EQ(f.backend.log.size(), 1u);
    const auto& d = f.backend.log[0].desc;
    EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(3, d));
    EXPECT_EQ(d.transfer_size, 100u);
    EXPECT_EQ(d.dest_addr, Xlate(f.table, 3, kDstX, kDstY, 0x800, false));
}

// Queue 2 goes beyond kDmaQueueDepth in flight only when the common queue is enabled, and then without a stall.
TEST(RouterCore, CommonPoolUsedWhenEnabled) {
    for (const bool enabled : {false, true}) {
        RouterFixture<> f(enabled);
        f.saturate(2);
        for (uint8_t i = 0; i < 4; i++) {
            f.write(0, 1u << 2, 0x100 * (i + 1), i);
        }
        EXPECT_TRUE(f.steps(6));
        EXPECT_EQ(f.backend.unacked[2], enabled ? saturn::kDmaQueueDepth + 4 : saturn::kDmaQueueDepth);
        EXPECT_EQ(f.backend.stalls, 0u);
        f.free_queue(2);
        EXPECT_TRUE(f.steps(6));
        EXPECT_EQ(f.tags_on(2).size(), 4u);  // everything is sent once capacity frees
        EXPECT_EQ(f.backend.stalls, 0u);
    }
}

TEST(RouterCore, CommonQueueKnob) {
    for (const bool knob : {false, true}) {
        RouterFixture<> f(knob);
        for (uint8_t i = 0; i < saturn::kDmaQueueDepth + 1; i++) {
            f.write(0, 1u << 2, 0x100 * (i + 1), i);
        }
        EXPECT_TRUE(f.steps(saturn::kDmaQueueDepth + 3));
        EXPECT_EQ(f.backend.log.size(), knob ? saturn::kDmaQueueDepth + 1 : saturn::kDmaQueueDepth) << "knob " << knob;
        // Freeing one tracker slot lets the parked request go when the knob is off.
        f.backend.complete(2, false, 1);
        EXPECT_TRUE(f.core.step());
        EXPECT_EQ(f.backend.log.size(), saturn::kDmaQueueDepth + 1u);
    }
}

// A worker's next inbound slot is read only once its staging entry is free.
TEST(RouterCore, StagingFullStopsIntake) {
    RouterFixture<> f(MakeConfig(/*num_workers=*/4, /*slots_per_worker=*/2));
    f.saturate(2);
    for (uint8_t i = 0; i < 3; i++) {
        f.write(0, 1u << 2, 0x100 * (i + 1), i);
    }
    EXPECT_TRUE(f.steps(5));
    EXPECT_EQ(f.inbound.released[0], 2u);
    EXPECT_EQ(f.inbound.slots[0].size(), 1u);
    f.free_queue(2);
    EXPECT_TRUE(f.steps(3));
    EXPECT_EQ(f.inbound.released[0], 3u);
    EXPECT_EQ(f.tags_on(2), std::vector<uint32_t>({0x100, 0x200, 0x300}));
}

TEST(RouterCore, InboundSlotsBeyondCapacityFailStops) {
    RouterFixture<8> f(MakeConfig(/*num_workers=*/3, /*slots_per_worker=*/4));  // 12 slots > 8
    EXPECT_EQ(f.status.fails, 1u);
    EXPECT_EQ(f.status.status, saturn::RouterStatus::BadConfig);
    f.write(0, 1u << 2, 0x100, 1);
    EXPECT_FALSE(f.steps(2));
    EXPECT_EQ(f.inbound.peeks, 0u);
    EXPECT_TRUE(f.backend.log.empty());
    EXPECT_EQ(f.status.fails, 1u);
}

// ---- Descriptor pool ----

TEST(DescriptorPool, StaticFieldsPreprogrammed) {
    saturn::DescriptorPoolStorage storage{};
    saturn::DescriptorPool pool(storage, /*common_queue_enabled=*/false);
    for (uint8_t q = 0; q < saturn::kNumDmaQueues; q++) {
        for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
            const auto& d = storage.queue[q][i];
            EXPECT_EQ(d.cmd_idx, saturn::kCmdIdxStatic);
            EXPECT_EQ(d.dma_types, saturn::kDmaTypesValue);
            EXPECT_EQ(d.target, q);
            EXPECT_EQ(d.completion_sw, saturn::kCompletionSwRouter);
            EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(q, d));
        }
    }
    // The expander's static fields must agree with the pool's.
    saturn::FWWriteDMADescriptor e{};
    e.dma_types = saturn::kDmaTypesValue;
    e.completion_sw = saturn::kCompletionSwRouter;
    e.target = 5;
    EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(5, e));
    EXPECT_FALSE(saturn::DescriptorPool::static_fields_match(4, e));
}

TEST(DescriptorPool, DynamicWriteKeepsStaticFields) {
    saturn::DescriptorPoolStorage storage{};
    saturn::DescriptorPool pool(storage, false);
    uint16_t slot = 0;
    ASSERT_TRUE(pool.acquire(3, slot));
    pool.write_dynamic(3, slot, 0x1122334455667788ull, 0x99AABBCCDDEEFF00ull, 4352, false);
    const auto& d = pool.slot_ref(3, slot);
    EXPECT_EQ(d.src_addr, 0x1122334455667788ull);
    EXPECT_EQ(d.dest_addr, 0x99AABBCCDDEEFF00ull);
    EXPECT_EQ(d.transfer_size, 4352u);
    EXPECT_EQ(d.end_data_in_desc, 0u);
    EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(3, d));
    pool.write_dynamic(3, slot, 7, 8, 4, true);
    EXPECT_EQ(d.end_data_in_desc, 1u);
    EXPECT_EQ(d.src_addr, 7u);
    EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(3, d));
}

TEST(DescriptorPool, FifoReleaseOnCompletion) {
    saturn::DescriptorPoolStorage storage{};
    saturn::DescriptorPool pool(storage, false);
    std::array<uint16_t, saturn::kDmaQueueDepth> slots{};
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
        ASSERT_TRUE(pool.acquire(2, slots[i]));
        pool.write_dynamic(2, slots[i], i, 0, 64, false);
    }
    uint16_t extra = 0;
    EXPECT_FALSE(pool.acquire(2, extra));  // own slots exhausted, common queue off
    EXPECT_TRUE(pool.can_acquire(3));      // other queues are independent
    // Out-of-order release is refused; the oldest slot frees first.
    pool.release(2, slots[1]);
    EXPECT_EQ(pool.outstanding(2), saturn::kDmaQueueDepth);
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
        EXPECT_EQ(pool.oldest(2), slots[i]);
        pool.release(2, slots[i]);
        EXPECT_EQ(pool.outstanding(2), saturn::kDmaQueueDepth - 1 - i);
    }
    ASSERT_TRUE(pool.acquire(2, extra));
}

TEST(DescriptorPool, CommonSlotsSharedAndReturnedOnRelease) {
    saturn::DescriptorPoolStorage storage{};
    saturn::DescriptorPool pool(storage, /*common_queue_enabled=*/true);
    uint16_t slot = 0;
    std::vector<uint16_t> q1;
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth + saturn::kCommonQueueDepth; i++) {
        ASSERT_TRUE(pool.acquire(1, slot)) << i;
        q1.push_back(slot);
    }
    EXPECT_EQ(pool.common_in_use(), saturn::kCommonQueueDepth);
    EXPECT_FALSE(pool.can_acquire(1));
    ASSERT_TRUE(pool.acquire(4, slot));  // queue 4 still has its own slots...
    EXPECT_LT(slot, saturn::kDmaQueueDepth);
    // ...a common slot is lent with the borrowing queue's target.
    EXPECT_TRUE(saturn::DescriptorPool::static_fields_match(1, pool.slot_ref(1, q1.back())));
    pool.release(1, q1[0]);  // an own slot: common stays exhausted
    EXPECT_EQ(pool.common_in_use(), saturn::kCommonQueueDepth);
    ASSERT_TRUE(pool.acquire(1, slot));  // reuses the freed own slot
    EXPECT_EQ(slot, q1[0]);
    for (uint32_t i = 1; i <= saturn::kDmaQueueDepth; i++) {
        pool.release(1, q1[i]);
    }
    EXPECT_EQ(pool.common_in_use(), saturn::kCommonQueueDepth - 1u);  // q1[8] was the first common slot
}

// ---- Soft-DMA mock interface (host side: plain memory stands in for DE L1) ----

saturn::FWWriteDMADescriptor make_desc(uint8_t cmd, uint64_t src, uint64_t dst) {
    saturn::FWWriteDMADescriptor d{};
    d.cmd_idx = cmd;
    d.transfer_size = 64;
    d.src_addr = src;
    d.dest_addr = dst;
    return d;
}

uint8_t cluster_by_x(uint8_t x, uint8_t /*y*/) { return x < 8 ? 0 : (x < 16 ? 1 : 2); }

TEST(SoftDmaRing, FullAndEmpty) {
    saturn::SoftDmaShared shared{};
    saturn::SoftDmaBackend backend(&shared);
    saturn::FWWriteDMADescriptor out{};
    EXPECT_FALSE(saturn::soft_dma_pop(shared.q[3], out));
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
        EXPECT_TRUE(saturn::soft_dma_submit(shared.q[3], make_desc(i, 0x1000 + i, 0x2000 + i))) << i;
    }
    EXPECT_FALSE(saturn::soft_dma_submit(shared.q[3], make_desc(99, 0, 0)));
    // Other queues are independent.
    EXPECT_TRUE(saturn::soft_dma_submit(shared.q[4], make_desc(1, 0, 0)));
    // Descriptors come out in order and intact (including unaligned u64 fields).
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
        ASSERT_TRUE(saturn::soft_dma_pop(shared.q[3], out));
        EXPECT_EQ(out.cmd_idx, i);
        EXPECT_EQ(out.src_addr, 0x1000u + i);
        EXPECT_EQ(out.dest_addr, 0x2000u + i);
        EXPECT_EQ(out.transfer_size, 64u);
        // Slot is consumed but not reusable until the completion is read back by the router.
        EXPECT_FALSE(saturn::soft_dma_submit(shared.q[3], make_desc(0, 0, 0)));
        saturn::soft_dma_post_completion(shared.q[3], false);
    }
    EXPECT_FALSE(saturn::soft_dma_pop(shared.q[3], out));
    bool err = true;
    EXPECT_TRUE(backend.poll_completion(3, err));
    EXPECT_FALSE(err);
    EXPECT_TRUE(saturn::soft_dma_submit(shared.q[3], make_desc(5, 0, 0)));  // one slot freed
    EXPECT_FALSE(saturn::soft_dma_submit(shared.q[3], make_desc(6, 0, 0)));
}

TEST(SoftDmaRing, BackendSubmitWritesRing) {
    saturn::SoftDmaShared shared{};
    saturn::SoftDmaBackend backend(&shared);
    backend.submit(6, make_desc(9, 0x10, 0x20));  // room available: returns without spinning
    saturn::FWWriteDMADescriptor out{};
    ASSERT_TRUE(saturn::soft_dma_pop(shared.q[6], out));
    EXPECT_EQ(out.cmd_idx, 9u);
    EXPECT_EQ(out.dest_addr, 0x20u);
}

TEST(SoftDmaRing, CompletionInOrder) {
    saturn::SoftDmaShared shared{};
    saturn::SoftDmaBackend backend(&shared);
    bool err = false;
    EXPECT_FALSE(backend.poll_completion(1, err));
    for (uint32_t i = 0; i < 5; i++) {
        ASSERT_TRUE(saturn::soft_dma_submit(shared.q[1], make_desc(i, 0, 0)));
    }
    saturn::FWWriteDMADescriptor d{};
    const bool errors[5] = {false, true, false, false, true};
    for (uint32_t i = 0; i < 5; i++) {
        ASSERT_TRUE(saturn::soft_dma_pop(shared.q[1], d));
        saturn::soft_dma_post_completion(shared.q[1], errors[i]);
    }
    for (uint32_t i = 0; i < 5; i++) {
        err = !errors[i];
        ASSERT_TRUE(backend.poll_completion(1, err));
        EXPECT_EQ(err, errors[i]) << i;
    }
    EXPECT_FALSE(backend.poll_completion(1, err));
    // Wrap-around: keep cycling past the ring depth.
    for (uint32_t i = 0; i < 3 * saturn::kDmaQueueDepth; i++) {
        ASSERT_TRUE(saturn::soft_dma_submit(shared.q[1], make_desc(i, i, i)));
        ASSERT_TRUE(saturn::soft_dma_pop(shared.q[1], d));
        EXPECT_EQ(d.cmd_idx, i & 0xFF);
        saturn::soft_dma_post_completion(shared.q[1], i % 3 == 0);
        ASSERT_TRUE(backend.poll_completion(1, err));
        EXPECT_EQ(err, i % 3 == 0);
    }
}

TEST(SoftDmaRing, IdleTracksQueuesAndCommon) {
    saturn::SoftDmaShared shared{};
    EXPECT_TRUE(saturn::soft_dma_idle(shared));
    ASSERT_TRUE(saturn::soft_dma_submit(shared.q[5], make_desc(1, 0, 0)));
    EXPECT_FALSE(saturn::soft_dma_idle(shared));
    saturn::FWWriteDMADescriptor d{};
    ASSERT_TRUE(saturn::soft_dma_pop(shared.q[5], d));
    saturn::soft_dma_post_completion(shared.q[5], false);
    EXPECT_TRUE(saturn::soft_dma_idle(shared)) << "an unconsumed completion is not pending work";
    shared.common_wr = 1;
    EXPECT_FALSE(saturn::soft_dma_idle(shared));
}

TEST(SoftDmaRing, InjectError) {
    saturn::SoftDmaShared shared{};
    shared.inject_error_on_seq = 3;
    EXPECT_FALSE(saturn::soft_dma_should_inject_error(shared, 1));
    EXPECT_FALSE(saturn::soft_dma_should_inject_error(shared, 2));
    EXPECT_TRUE(saturn::soft_dma_should_inject_error(shared, 3));
    EXPECT_FALSE(saturn::soft_dma_should_inject_error(shared, 4));
    shared.inject_error_on_seq = 0;
    EXPECT_FALSE(saturn::soft_dma_should_inject_error(shared, 3));
}

// ---- Mock engine fidelity: stalls, common queue, completion on send, wrong-module fault ----

// Records NoC operations in order. write_dest snapshots the completion counter of the queue under service so tests can
// check "completion already visible while the destination write is still pending".
struct FakeNoc {
    struct Op {
        char kind;  // 'R' read src, 'W' write dest, 'S' sem inc, 'I' inline write
        uint8_t x, y;
        uint32_t l1, arg;
        uint32_t cpl_wr_seen;
    };
    std::vector<Op> ops;
    saturn::SoftDmaShared* shared = nullptr;
    uint32_t watch_queue = 0;
    void note(char k, uint8_t x, uint8_t y, uint32_t l1, uint32_t arg) {
        ops.push_back({k, x, y, l1, arg, shared ? shared->q[watch_queue].cpl_wr : 0});
    }
    void read_source(uint8_t x, uint8_t y, uint32_t l1, uint32_t size) { note('R', x, y, l1, size); }
    void write_dest(uint8_t x, uint8_t y, uint32_t l1, uint32_t size) { note('W', x, y, l1, size); }
    void semaphore_inc(uint8_t x, uint8_t y, uint32_t l1, uint32_t v) { note('S', x, y, l1, v); }
    void inline_write(uint8_t x, uint8_t y, uint32_t l1, uint32_t v) { note('I', x, y, l1, v); }
};

struct MockEnv {
    saturn::SoftDmaShared shared{};
    saturn::AddressTable table{};
    MockEnv() {
        table.valid_module_mask = 0b11;
        table.atomics_offset = 1ull << 50;
        for (uint32_t m = 0; m < saturn::kMaxModules; m++) {
            for (uint32_t c = 0; c < saturn::kMaxClustersPerModule; c++) {
                table.base[m][c] =
                    (1ull << 44) + (uint64_t(m) * saturn::kMaxClustersPerModule + c) * saturn::kMockCoreWindowSpan;
            }
        }
        shared.module_axis = saturn::MockModuleAxis::Column;
        shared.module_index[0] = 1;  // module 0 owns column x == 1
        shared.module_index[1] = 2;
    }
    uint64_t bar(uint8_t m, uint8_t x, uint8_t y, uint32_t l1, bool atomic = false) const {
        uint64_t b = 0;
        EXPECT_TRUE(saturn::translate(table, cluster_by_x, m, x, y, l1, atomic, b));
        return b;
    }
};

TEST(SoftDma, SubmitStallsWhenFull) {
    MockEnv env;
    FakeNoc noc;
    saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
    saturn::SoftDmaBackend backend(&env.shared);
    // Fill the queue and the common queue completely (nothing consumes them).
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth + saturn::kCommonQueueDepth; i++) {
        ASSERT_TRUE(backend.try_submit_for(2, make_desc(i, 0, 0), 1)) << i;
    }
    // Both full: a bounded attempt reports "would stall" (spins) instead of being refused.
    EXPECT_FALSE(backend.try_submit_for(2, make_desc(0, 0, 0), 50));
    EXPECT_EQ(backend.last_submit_spins(), 50u);
    // Blocking submit does not return until the engine drains one: the hook models the engine running between spins.
    struct Ctx {
        saturn::SoftDmaEngine<FakeNoc>* engine;
        saturn::SoftDmaBackend* backend;
        uint32_t calls = 0;
    } ctx{&engine, &backend};
    backend.set_spin_hook(
        [](void* c) {
            auto* x = static_cast<Ctx*>(c);
            x->calls++;
            ASSERT_LT(x->calls, 1000u) << "submit never unstalled";
            if (x->calls >= 3) {    // the engine only starts running on the third spin
                x->engine->step();  // retires one descriptor of queue 2 and moves the common head into the freed slot
                bool e;
                x->backend->poll_completion(2, e);  // router consumes the completion, freeing a queue slot
            }
        },
        &ctx);
    backend.submit(2, make_desc(7, 0, 0));
    EXPECT_GE(ctx.calls, 3u);
}

TEST(SoftDma, CommonQueuePreservesPerQueueOrder) {
    MockEnv env;
    FakeNoc noc;
    saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
    saturn::SoftDmaBackend backend(&env.shared);
    const uint32_t total = saturn::kDmaQueueDepth + 20;
    // Inline writes to queue 4 with an increasing value; the first 8 fit the queue, the rest spill to common.
    for (uint32_t i = 0; i < total; i++) {
        saturn::FWWriteDMADescriptor d = make_desc(i, i, env.bar(0, 1, 5, 0x100));
        d.end_data_in_desc = 1;
        ASSERT_TRUE(backend.try_submit_for(4, d, 1));
    }
    // Interleave another queue so the common queue holds mixed targets.
    for (uint32_t i = 0; i < 3; i++) {
        saturn::FWWriteDMADescriptor d = make_desc(i, 1000 + i, env.bar(0, 1, 6, 0x100));
        d.end_data_in_desc = 1;
        ASSERT_TRUE(backend.try_submit_for(5, d, 1));
    }
    std::vector<uint32_t> seen4, seen5;
    uint32_t done = 0;
    for (uint32_t iter = 0; iter < 1000 && done < total + 3; iter++) {
        engine.step();
        bool e;
        while (backend.poll_completion(4, e)) {
            done++;
        }
        while (backend.poll_completion(5, e)) {
            done++;
        }
    }
    ASSERT_EQ(done, total + 3);
    for (const auto& op : noc.ops) {
        ASSERT_EQ(op.kind, 'I');
        (op.y == 5 ? seen4 : seen5).push_back(op.arg);
    }
    ASSERT_EQ(seen4.size(), total);
    for (uint32_t i = 0; i < total; i++) {
        EXPECT_EQ(seen4[i], i);
    }
    ASSERT_EQ(seen5.size(), 3u);
    for (uint32_t i = 0; i < 3; i++) {
        EXPECT_EQ(seen5[i], 1000 + i);
    }
}

TEST(SoftDma, CompletionBeforeDestWrite) {
    MockEnv env;
    FakeNoc noc;
    noc.shared = &env.shared;
    noc.watch_queue = 3;
    saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
    saturn::SoftDmaBackend backend(&env.shared);
    saturn::FWWriteDMADescriptor d = make_desc(1, env.bar(0, 1, 2, 0x400), env.bar(1, 2, 7, 0x800));
    d.transfer_size = 128;
    backend.submit(3, d);
    engine.step();
    ASSERT_EQ(noc.ops.size(), 2u);
    EXPECT_EQ(noc.ops[0].kind, 'R');
    EXPECT_EQ(noc.ops[0].l1, 0x400u);
    EXPECT_EQ(noc.ops[0].cpl_wr_seen, 0u);  // completion not yet posted while the source is being read
    EXPECT_EQ(noc.ops[1].kind, 'W');
    EXPECT_EQ(noc.ops[1].l1, 0x800u);
    EXPECT_EQ(noc.ops[1].cpl_wr_seen, 1u);  // completion already visible when the destination write is issued
    bool e = true;
    EXPECT_TRUE(backend.poll_completion(3, e));
    EXPECT_FALSE(e);

    // Data-in-descriptor ops: completion posted before the write / semaphore inc.
    noc.ops.clear();
    saturn::FWWriteDMADescriptor inl = make_desc(2, 0xABCD, env.bar(1, 2, 7, 0x40));
    inl.end_data_in_desc = 1;
    saturn::FWWriteDMADescriptor atom = make_desc(3, 5, env.bar(1, 2, 7, 0x44, true));
    atom.end_data_in_desc = 1;
    backend.submit(3, inl);
    backend.submit(3, atom);
    engine.step();
    engine.step();
    ASSERT_EQ(noc.ops.size(), 2u);
    EXPECT_EQ(noc.ops[0].kind, 'I');
    EXPECT_EQ(noc.ops[0].arg, 0xABCDu);
    EXPECT_EQ(noc.ops[0].cpl_wr_seen, 2u);
    EXPECT_EQ(noc.ops[1].kind, 'S');
    EXPECT_EQ(noc.ops[1].arg, 5u);
    EXPECT_EQ(noc.ops[1].cpl_wr_seen, 3u);
}

TEST(SoftDma, WrongModuleFaults) {
    MockEnv env;
    FakeNoc noc;
    saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
    saturn::SoftDmaBackend backend(&env.shared);
    EXPECT_EQ(env.shared.mock_fault, 0u);
    // Module 0 owns column 1; a destination in column 2 decoded as module 0 is a wrong-module translation.
    backend.submit(0, make_desc(0x11, env.bar(0, 1, 2, 0x400), env.bar(0, 1, 3, 0x800)));  // good
    saturn::FWWriteDMADescriptor bad = make_desc(0x22, env.bar(0, 1, 2, 0x400), env.bar(0, 2, 3, 0x800));
    backend.submit(0, bad);
    engine.step();
    bool e = true;
    ASSERT_TRUE(backend.poll_completion(0, e));
    EXPECT_FALSE(e);
    EXPECT_EQ(env.shared.mock_fault, 0u);
    backend.submit(1, make_desc(0x33, env.bar(1, 2, 2, 0x400), env.bar(1, 1, 3, 0x800)));  // 2nd fault, not recorded
    engine.step();
    ASSERT_TRUE(backend.poll_completion(0, e));
    EXPECT_TRUE(e);
    EXPECT_EQ(env.shared.mock_fault, saturn::soft_dma_encode_fault(0, 0x22));
    EXPECT_NE(env.shared.mock_fault, 0u);
    EXPECT_EQ(noc.ops.size(), 2u);  // good R+W only; faulting descriptors never touch the NoC
    ASSERT_TRUE(backend.poll_completion(1, e));
    EXPECT_TRUE(e);
    EXPECT_EQ(env.shared.mock_fault, saturn::soft_dma_encode_fault(0, 0x22));  // sticky: first fault kept

    // Row axis checks y instead.
    MockEnv row;
    FakeNoc noc2;
    row.shared.module_axis = saturn::MockModuleAxis::Row;
    row.shared.module_index[0] = 5;
    saturn::SoftDmaEngine<FakeNoc> eng2(row.shared, row.table, noc2);
    saturn::SoftDmaBackend b2(&row.shared);
    b2.submit(0, make_desc(1, row.bar(0, 1, 2, 0), row.bar(0, 9, 5, 0)));
    eng2.step();
    EXPECT_EQ(row.shared.mock_fault, 0u);
    b2.submit(0, make_desc(2, row.bar(0, 1, 2, 0), row.bar(0, 9, 6, 0)));
    eng2.step();
    EXPECT_NE(row.shared.mock_fault, 0u);
}

// Module-relative cores (sim multicast): one NoC address names the same core in every module, so the decoded core's
// axis coordinate is moved into the decoded module. A coordinate that is no module's still faults.
TEST(SoftDma, ModuleRelativeCoresMapToDecodedModule) {
    MockEnv env;
    env.shared.module_relative_cores = 1;
    FakeNoc noc;
    saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
    saturn::SoftDmaBackend backend(&env.shared);
    // Column 1 is module 0's; translated with module 1's base it lands in module 1's column (2).
    backend.submit(0, make_desc(0x11, env.bar(0, 1, 3, 0x400), env.bar(1, 1, 4, 0x800)));
    saturn::FWWriteDMADescriptor inc = make_desc(0x12, 7, env.bar(1, 2, 4, 0x900, /*atomic=*/true));
    inc.end_data_in_desc = 1;
    backend.submit(1, inc);
    engine.step();
    bool e = true;
    ASSERT_TRUE(backend.poll_completion(0, e));
    EXPECT_FALSE(e);
    ASSERT_TRUE(backend.poll_completion(1, e));
    EXPECT_FALSE(e);
    ASSERT_EQ(noc.ops.size(), 3u);
    EXPECT_EQ(noc.ops[0].kind, 'R');
    EXPECT_EQ(noc.ops[0].x, 1);
    EXPECT_EQ(noc.ops[0].y, 3);
    EXPECT_EQ(noc.ops[1].kind, 'W');
    EXPECT_EQ(noc.ops[1].x, 2);
    EXPECT_EQ(noc.ops[1].y, 4);
    EXPECT_EQ(noc.ops[1].l1, 0x800u);
    EXPECT_EQ(noc.ops[2].kind, 'S');
    EXPECT_EQ(noc.ops[2].x, 2);
    EXPECT_EQ(noc.ops[2].arg, 7u);
    EXPECT_EQ(env.shared.mock_fault, 0u);

    // Column 7 belongs to no module: still a wrong-module fault, no NoC traffic.
    backend.submit(0, make_desc(0x13, env.bar(0, 1, 3, 0x400), env.bar(1, 7, 4, 0x800)));
    engine.step();
    ASSERT_TRUE(backend.poll_completion(0, e));
    EXPECT_TRUE(e);
    EXPECT_EQ(env.shared.mock_fault, saturn::soft_dma_encode_fault(0, 0x13));
    EXPECT_EQ(noc.ops.size(), 3u);

    // Row axis moves y.
    MockEnv row;
    row.shared.module_axis = saturn::MockModuleAxis::Row;
    row.shared.module_index[0] = 5;
    row.shared.module_index[1] = 6;
    row.shared.module_relative_cores = 1;
    FakeNoc noc2;
    saturn::SoftDmaEngine<FakeNoc> eng2(row.shared, row.table, noc2);
    saturn::SoftDmaBackend b2(&row.shared);
    b2.submit(0, make_desc(1, row.bar(0, 3, 5, 0), row.bar(1, 9, 5, 0x40)));
    eng2.step();
    ASSERT_EQ(noc2.ops.size(), 2u);
    EXPECT_EQ(noc2.ops[1].x, 9);
    EXPECT_EQ(noc2.ops[1].y, 6);
    EXPECT_EQ(row.shared.mock_fault, 0u);
}

// Seeded per-queue delays (sim backpressure): queues are deferred by pseudo-random step counts, deterministically per
// seed, without breaking per-queue order; delay_max_steps == 0 keeps one descriptor per queue per step.
TEST(SoftDma, SeededDelaysDeferQueuesInOrder) {
    constexpr uint32_t kPerQueue = 6;
    auto run = [](uint32_t max_steps, uint32_t seed, uint32_t& steps) {
        MockEnv env;
        env.shared.delay_max_steps = max_steps;
        env.shared.delay_seed = seed;
        FakeNoc noc;
        saturn::SoftDmaEngine<FakeNoc> engine(env.shared, env.table, noc);
        saturn::SoftDmaBackend backend(&env.shared);
        for (uint32_t i = 0; i < kPerQueue; i++) {
            backend.submit(0, make_desc(i, env.bar(0, 1, 3, 0), env.bar(0, 1, 4, 0x100 * i)));
            backend.submit(1, make_desc(i, env.bar(1, 2, 3, 0), env.bar(1, 2, 4, 0x100 * i)));
        }
        steps = 0;
        std::vector<FakeNoc::Op> writes;
        while (env.shared.q[0].rd != kPerQueue || env.shared.q[1].rd != kPerQueue) {
            EXPECT_TRUE(engine.step()) << "pending work must count as progress";
            if (++steps > 1000) {
                ADD_FAILURE() << "engine never drained";
                break;
            }
        }
        for (const auto& op : noc.ops) {
            if (op.kind == 'W') {
                writes.push_back(op);
            }
        }
        EXPECT_EQ(env.shared.mock_fault, 0u);
        return writes;
    };
    uint32_t steps = 0;
    const auto plain = run(0, 0, steps);
    EXPECT_EQ(steps, kPerQueue);
    const auto delayed = run(4, 12345, steps);
    EXPECT_GT(steps, kPerQueue);
    ASSERT_EQ(delayed.size(), 2 * kPerQueue);
    uint32_t next[2] = {0, 0};
    for (const auto& w : delayed) {
        const uint32_t q = w.x == 1 ? 0 : 1;
        EXPECT_EQ(w.l1, 0x100 * next[q]) << "per-queue order";
        next[q]++;
    }
    // The interleaving differs from the undelayed one and repeats exactly for the same seed.
    bool differs = false;
    for (uint32_t i = 0; i < delayed.size(); i++) {
        differs |= delayed[i].x != plain[i].x;
    }
    EXPECT_TRUE(differs);
    uint32_t steps2 = 0;
    const auto again = run(4, 12345, steps2);
    EXPECT_EQ(steps2, steps);
    ASSERT_EQ(again.size(), delayed.size());
    for (uint32_t i = 0; i < again.size(); i++) {
        EXPECT_EQ(again[i].x, delayed[i].x);
        EXPECT_EQ(again[i].l1, delayed[i].l1);
    }
}

TEST(SoftDmaDecode, RoundTrip) {
    saturn::AddressTable t{};
    t.valid_module_mask = 0b10110;  // modules 1, 2, 4
    t.atomics_offset = 1ull << 50;  // atomic region must not overlap any normal window
    for (uint32_t m = 0; m < saturn::kMaxModules; m++) {
        for (uint32_t c = 0; c < saturn::kMaxClustersPerModule; c++) {
            t.base[m][c] =
                (1ull << 44) + (uint64_t(m) * saturn::kMaxClustersPerModule + c) * saturn::kMockCoreWindowSpan;
        }
    }
    const uint8_t modules[] = {1, 2, 4};
    const uint8_t xs[] = {0, 1, 9, 17, 255};
    const uint8_t ys[] = {0, 3, 200, 255};
    const uint32_t l1s[] = {0, 4, 0x1000, 0x3FFFFC};
    for (uint8_t m : modules) {
        for (uint8_t x : xs) {
            for (uint8_t y : ys) {
                for (uint32_t l1 : l1s) {
                    for (bool atomic : {false, true}) {
                        uint64_t bar = 0;
                        ASSERT_TRUE(saturn::translate(t, cluster_by_x, m, x, y, l1, atomic, bar));
                        uint8_t dm = 0xEE, dx = 0xEE, dy = 0xEE;
                        uint32_t dl1 = 0xEEEEEEEE;
                        bool datomic = !atomic;
                        ASSERT_TRUE(saturn::mock_decode_bar(t, bar, dm, dx, dy, dl1, datomic));
                        EXPECT_EQ(dm, m);
                        EXPECT_EQ(dx, x);
                        EXPECT_EQ(dy, y);
                        EXPECT_EQ(dl1, l1);
                        EXPECT_EQ(datomic, atomic);
                    }
                }
            }
        }
    }
}

TEST(SoftDmaDecode, Misses) {
    saturn::AddressTable t{};
    t.valid_module_mask = 0b10;
    t.atomics_offset = 1ull << 40;
    for (auto& row : t.base) {
        for (auto& b : row) {
            b = 1ull << 44;
        }
    }
    uint8_t m, x, y;
    uint32_t l1;
    bool a;
    EXPECT_FALSE(saturn::mock_decode_bar(t, 0x1000, m, x, y, l1, a));                                      // below
    EXPECT_FALSE(saturn::mock_decode_bar(t, (1ull << 44) + saturn::kMockCoreWindowSpan, m, x, y, l1, a));  // past end
    // Window of an invalid module (all bases equal here, so use a table where only module 3 is valid).
    t.valid_module_mask = 0b1000;
    t.base[3][0] = 1ull << 45;
    t.base[3][1] = 1ull << 46;
    t.base[3][2] = 1ull << 47;
    EXPECT_FALSE(saturn::mock_decode_bar(t, 1ull << 44, m, x, y, l1, a));
    ASSERT_TRUE(saturn::mock_decode_bar(t, (1ull << 46) + 0x10, m, x, y, l1, a));
    EXPECT_EQ(m, 3);
    EXPECT_EQ(l1, 0x10u);
    EXPECT_FALSE(a);
}

// ---- Router over the real soft-DMA backend and engine ----

// Thrown by the spin hook when a submit has stalled for longer than any correct schedule needs: the host test fails
// instead of hanging.
struct SubmitStalled {};

// RouterCore driven against the real SoftDmaBackend + SoftDmaEngine (common queue on). Queue `slow_queue` can be made
// slow: while it is slow, the engine sweep skips its descriptors (they stay unexecuted in its ring), the way a
// destination that is far behind looks to the rest of the engine.
struct RealDmaRouter {
    static constexpr uint32_t kSpinBudget = 10000;
    MockEnv env;
    FakeNoc noc;
    saturn::SoftDmaEngine<FakeNoc> engine{env.shared, env.table, noc};
    saturn::SoftDmaBackend backend{&env.shared};
    saturn::DescriptorPoolStorage pool_storage{};
    FakeInbound inbound;
    FakeCredits credits;
    FakeStatus status;
    saturn::RouterConfig config;
    saturn::RouterCore<saturn::SoftDmaBackend, FakeInbound, FakeCredits, FakeStatus, 32> core;
    uint8_t slow_queue = 0xFF;
    bool slow = false;
    uint32_t spins = 0;
    uint32_t stalled_submits = 0;

    static saturn::RouterConfig Config() {
        saturn::RouterConfig c{};
        c.routes = IdentityRoutes();
        c.routes.valid_node_mask = 0b111;  // nodes 0 (local), 1, 2 -> queues/modules 0, 1, 2
        c.num_workers = 2;
        c.slots_per_worker = 4;
        c.common_queue_enabled = true;
        c.max_chunk_bytes = 16;  // many descriptors per request
        return c;
    }

    RealDmaRouter() :
        config(Config()),
        core(config, env.table, cluster_by_x, DecodeNoc, backend, inbound, credits, status, pool_storage) {
        env.table.valid_module_mask = 0b111;
        env.shared.module_index[2] = 3;
        env.shared.module_relative_cores = 1;  // every module addresses its own cores with the same coordinates
        backend.set_spin_hook(
            [](void* ctx) {
                auto* self = static_cast<RealDmaRouter*>(ctx);
                if (self->spins++ == 0) {
                    self->stalled_submits++;
                }
                if (self->spins > kSpinBudget) {
                    throw SubmitStalled{};
                }
                self->engine_step();  // the engine keeps running while the router is stuck in submit
            },
            this);
    }

    // One engine sweep; a slow queue's descriptors are hidden from it (rd parked at wr, restored after).
    // Precondition: the sweep must not move a common-queue entry into the slow queue. move_common runs before the pops
    // in the same sweep, so a moved entry would land at wr == the parked rd and be executed ahead of the hidden ones,
    // and restoring rd would then corrupt the ring. The test keeps the slow queue's ring full (wr - cpl_rd == depth)
    // with no completions while it is slow, so move_common never has room to move into it; this checks that.
    void engine_step() {
        if (!slow) {
            engine.step();
            return;
        }
        saturn::SoftDmaQueue& q = env.shared.q[slow_queue];
        const uint32_t rd = q.rd;
        const uint32_t wr = q.wr;
        q.rd = wr;
        engine.step();
        if (q.wr != wr) {
            ADD_FAILURE() << "engine moved a common-queue entry into the slow queue; the hook's precondition broke";
        }
        q.rd = rd;
    }

    // Write of `chunks` 16 B descriptors from module 0's core (x 1) to `node`'s core (x 1, module-relative).
    void write(uint8_t worker, uint8_t node, uint32_t chunks, uint8_t txn) {
        auto& h = inbound.push(worker);
        FillCommon(h, NOC_UNICAST_WRITE, static_cast<uint16_t>(chunks * 16), 1u << node);
        h.src_noc_x = 1;
        h.src_noc_y = static_cast<uint8_t>(2 + worker);
        h.command_fields.unicast_write.noc_address = EncodeNoc(1, 4, 0x4000);
        h.transaction_id = txn;
    }

    // Runs the router step; a stall past the spin budget is reported instead of hanging.
    bool router_step(bool& stalled) {
        spins = 0;
        try {
            return core.step();
        } catch (const SubmitStalled&) {
            stalled = true;
            return false;
        }
    }
};

// Regression (final review I-1): with the common queue on, the engine routes every later descriptor of a queue to the
// common queue while that queue has an entry waiting there (order preservation), even when the queue's own count is
// below its depth. The tracker must count those as common-queue entries until they complete, or it admits more spills
// than the common queue holds and the router stalls inside submit (it then never polls completions: deadlock).
TEST(RouterOverSoftDma, SlowQueueWithCommonQueueNeverStalls) {
    RealDmaRouter r;
    constexpr uint8_t kA = 2, kB = 1;  // queue A is slow; queue B shares the common queue with it
    r.slow_queue = kA;
    r.slow = true;
    bool stalled = false;

    // A and B each fill their ring and spill one entry: common = [A, B].
    r.write(0, kA, saturn::kDmaQueueDepth + 1, 1);
    r.write(1, kB, saturn::kDmaQueueDepth + 1, 2);
    ASSERT_TRUE(r.router_step(stalled));
    // B's ring drains; its spilled entry stays queued behind A's (A's ring is full and A is slow).
    for (uint32_t i = 0; i < saturn::kDmaQueueDepth; i++) {
        r.engine_step();
    }
    // The router consumes B's completions, then sends B more: those go to the common queue behind B's waiting entry.
    r.write(1, kB, saturn::kDmaQueueDepth - 1, 3);
    ASSERT_TRUE(r.router_step(stalled));
    ASSERT_TRUE(r.router_step(stalled));
    ASSERT_FALSE(stalled);
    // A burst to the slow queue: it may spill only into what the common queue really has left.
    r.write(0, kA, saturn::kCommonQueueDepth, 4);
    for (uint32_t i = 0; i < 4 && !stalled; i++) {
        EXPECT_TRUE(r.router_step(stalled));
    }
    ASSERT_FALSE(stalled) << "router stalled in submit: common queue full while the tracker reported room";
    EXPECT_EQ(r.env.shared.common_wr - r.env.shared.common_rd, saturn::kCommonQueueDepth);

    // A recovers; everything drains with no stall, no fault, and one credit per request.
    r.slow = false;
    for (uint32_t i = 0; i < 2000 && !(r.core.idle() && saturn::soft_dma_idle(r.env.shared)); i++) {
        ASSERT_TRUE(r.router_step(stalled));
        r.engine_step();
    }
    EXPECT_TRUE(r.core.idle());
    EXPECT_FALSE(stalled);
    EXPECT_EQ(r.stalled_submits, 0u);
    EXPECT_EQ(r.status.fails, 0u);
    EXPECT_EQ(r.env.shared.mock_fault, 0u);
    std::vector<std::pair<uint8_t, uint8_t>> credits = r.credits.decrements;
    std::sort(credits.begin(), credits.end());
    EXPECT_EQ(credits, (std::vector<std::pair<uint8_t, uint8_t>>{{0, 1}, {0, 4}, {1, 2}, {1, 3}}));
}

}  // namespace
}  // namespace tt::tt_fabric
