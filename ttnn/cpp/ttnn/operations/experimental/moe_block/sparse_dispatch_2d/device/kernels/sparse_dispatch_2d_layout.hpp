// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The sparse 2D dispatch's packed words and argument layouts that the host writes and the kernels read: one definition
// for the host (plan, factory, device operation), the ports and the codec workers. Plain constexpr only (no
// includes but <cstdint>): the kernels include it as is.
//
// The route word's layout (route_word) is also written by the MoE head's router (moe_head/device/kernels/
// router_common.hpp, route_words::put), and the ring tie bit (kRingTieBit) is the one its tie_break reads. That header
// is not included here (it is the head's); keep the two in step by hand.
#pragma once

#include <cstdint>

namespace sparse_dispatch_2d_layout {

// A packed word's field: `bits` wide from bit `shift` (pack: no masking - the host checks the ranges first)
struct Field {
    uint32_t shift, bits;
    constexpr uint32_t mask() const { return bits >= 32 ? ~0u : (1u << bits) - 1; }
    constexpr uint32_t limit() const { return 1u << bits; }  // (the values it holds: below this; bits < 32)
    constexpr uint32_t end() const { return shift + bits; }  // (the next field's shift)
    constexpr uint32_t pack(uint32_t value) const { return value << shift; }
    constexpr uint32_t get(uint32_t word) const { return (word >> shift) & mask(); }
};

// ---- A manifest entry: 16 bytes (the metadata page a reader hands its sender has the same shape) ----
inline constexpr uint32_t kEntryWords = 4;
inline constexpr uint32_t kEntryBytes = kEntryWords * 4;
// Word 0 identifies a row and its remaining hops and axis order. Word 1 is the destination mask.
inline constexpr Field kSlot{0, 16}, kHops{kSlot.end(), 4}, kOrder{kHops.end(), 1};
// An END entry (no row) carries a phase in word 0; a metadata page of SKIP is filler.
inline constexpr uint32_t kEndBit = 1u << 31, kSkipBit = 1u << 30;

// kStaged selects L1. Only the owner's reader sets kLocalEncoded, so only
// its sender checks the range flags. Forwarded entries retain just kStaged.
inline constexpr uint32_t kStaged = 1u << kOrder.end(), kLocalEncoded = kStaged << 1;
static_assert(kLocalEncoded < kSkipBit);

namespace relay {
// The logical 8x8 worker grid straddles a gap in the Blackhole virtual X coordinates.
// The host validates this mapping before the ports use it for remote L1 addresses.
constexpr uint32_t kOriginX = 2, kOriginY = 1;
constexpr uint32_t kWidth = 8, kHeight = 8;
constexpr uint32_t kWorkers = kWidth * kHeight;
constexpr uint32_t virtual_x_offset(uint32_t x) { return x + 2 * (x >= 5); }

// Group workers by DRAM bank. Alternate the NoC serving each group of
// eight consecutive slots, reversing the X placement on the other NoC.
constexpr uint32_t network(uint32_t slot) { return (slot >> 3) & 1; }
constexpr uint32_t x(uint32_t slot) { return ((slot ^ 4 ^ (network(slot) << 2)) & 4) | ((slot >> 3) & 3); }
constexpr uint32_t y(uint32_t slot) { return (3 - (slot & 3)) * 2 + ((slot >> 5) & 1); }

constexpr bool valid_worker_map() {
    bool seen[kWorkers]{};
    for (uint32_t i = 0; i < kWorkers; ++i) {
        if (x(i) >= kWidth || y(i) >= kHeight || seen[y(i) * kWidth + x(i)]) {
            return false;
        }
        seen[y(i) * kWidth + x(i)] = true;
    }
    return true;
}
static_assert(valid_worker_map());
}  // namespace relay

// The codec uses the same workers and page-to-core mapping. Each worker
// encodes its own rows in groups of 64 across the chip, then decodes its
// share of the arriving pages. The two port-facing regions are at the
// beginning of each worker's arena (incoming first, local encoded second).
namespace codec {
constexpr uint32_t kMaxWaves = 2 * relay::kHeight;  // Two columns of wave counters.
constexpr uint32_t kMaxPages = 160;                 // Bound the landing kernel's pending list to 640 bytes.
constexpr uint32_t kCommandBytes = 16;
constexpr uint32_t kVectorBytes = 32 * sizeof(uint16_t);
constexpr uint32_t kMinGroups = 5;
constexpr uint32_t kGroupBytes = 16 * kVectorBytes, kPackedVectors = 13;
constexpr uint32_t kTileBytes = 2048, kRawTiles = 4, kIncomingTiles = 3;
constexpr uint32_t kRawPage = kRawTiles * kTileBytes, kPage = kIncomingTiles * kTileBytes;
// Leave one vector pair free so the last packed group clears all seven raw groups.
// Incoming pages omit the first tile. Decode restores it by loading at DEST tile 1.
constexpr uint32_t kOffset = 2 * kVectorBytes;
constexpr uint32_t kPackedStart = (kTileBytes + kOffset) / kVectorBytes;
constexpr uint32_t wire_bytes(uint32_t groups) {
    // 13 vectors per 1 KiB, plus a validity vector. Round to a pair of SFPU vectors.
    return (kPackedVectors * groups / 2 + 1) * (2 * kVectorBytes);
}

static_assert(kOffset + wire_bytes(7) <= kPage);

// The SFPU processes up to seven 1 KiB groups at once. A fabric packet can
// carry both results, even though they occupy separate tiles on the receiver.
struct PacketPlan {
    uint32_t pieces, groups, packets;
};

constexpr PacketPlan packet_plan(uint32_t row_bytes, uint32_t payload) {
    const uint32_t pieces = row_bytes <= 7 * kGroupBytes ? 1 : 2;
    const uint32_t groups = row_bytes / (pieces * kGroupBytes);
    if (groups < kMinGroups || groups > 7 || groups * pieces * kGroupBytes != row_bytes ||
        wire_bytes(groups) > payload) {
        return {};
    }
    return {pieces, groups, pieces * wire_bytes(groups) <= payload ? 1u : pieces};
}
static_assert(packet_plan(12288, 10240).packets == 1 && packet_plan(12288, 10239).packets == 2);
static_assert(packet_plan(12288, 4096).packets == 0);

struct Plan {
    uint32_t chips, pieces, waves;
    bool compact = false;
    // The encoder consumes one piece at a time. The decoder drains whole rows.
    // Only those two FIFOs wrap. All encoded and incoming pages remain live.
    constexpr uint32_t input_depth() const { return compact ? 2 : waves * pieces; }
    constexpr uint32_t output_depth() const { return compact ? 3 * pieces : 16; }
    constexpr uint32_t pages() const { return chips * waves; }
    constexpr uint32_t queue_bytes() const { return ((pages() + 4) / 4) * 4 * kCommandBytes; }
    constexpr uint32_t scratch_bytes() const {
        return pages() * pieces * kPage + (waves * pieces + input_depth() + output_depth()) * kRawPage + queue_bytes();
    }
};

// Each worker owns one row of each wave. Only reserve pages for the encoded suffix.
// Keep at least one direct row for overlap, and bound the worker stack and counter array.
constexpr Plan plan(uint32_t chips, uint32_t rows, uint32_t pieces, uint32_t space) {
    Plan p{chips, pieces, 0};
    while (p.waves < kMaxWaves && (p.waves + 1) * relay::kWorkers < rows && (p.waves + 1) * chips <= kMaxPages) {
        Plan next{chips, pieces, p.waves + 1};
        // With 32 chips and two pieces, the third wave needs 96 landing
        // pages. Trade FIFO depth for coverage only when the arena is tight.
        next.compact = chips == 32 && pieces == 2 && next.waves == 3 && next.scratch_bytes() > space;
        if (next.scratch_bytes() > space) {
            break;
        }
        p = next;
    }
    return p;
}
static_assert(plan(32, 320, 2, 1280 * 1024 - 256).waves == 3);
}  // namespace codec

constexpr uint32_t entry_word0(uint32_t slot, uint32_t hops, uint32_t order) {
    return kSlot.pack(slot) | kHops.pack(hops) | kOrder.pack(order);
}
// END has no slot or order. Two legs of up to 15 hops need five bits for the phase.
inline constexpr Field kPhase{0, 5};
constexpr uint32_t end_word0(uint32_t phase) { return kEndBit | kPhase.pack(phase); }
constexpr uint32_t turn_phase(uint32_t hops) { return hops - 1; }
constexpr uint32_t final_phase(uint32_t hops) { return 2 * hops - 1; }

// What the entry fields can hold: the host checks a mesh against these.
inline constexpr uint32_t kMaxSlots = kSlot.limit();    // N * S slots
inline constexpr uint32_t kMaxAxisHops = kHops.mask();  // hops along one line (an axis of at most 16 chips)

static_assert(final_phase(kMaxAxisHops) <= kPhase.mask());

// ---- ring_offs: ring 1's first entry in a port core's manifest | ring 2's << 16 (ring 0 starts at 0) ----
inline constexpr uint32_t kRingOffsetBits = 16;
constexpr uint32_t pack_ring_offsets(uint32_t ring1, uint32_t ring2) {
    return Field{0, kRingOffsetBits}.pack(ring1) | Field{kRingOffsetBits, kRingOffsetBits}.pack(ring2);
}
constexpr uint32_t ring_offset(uint32_t ring_offs, uint32_t ring) {
    return ring == 0 ? 0 : Field{kRingOffsetBits * (ring - 1), kRingOffsetBits}.get(ring_offs);
}

// ---- A span byte: the hops forward and backward on an axis from a position (mesh_routing.hpp span_entry) ----
inline constexpr Field kSpanForward{0, 4}, kSpanBackward{kSpanForward.end(), 4};
constexpr uint32_t span_byte(uint32_t forward, uint32_t backward) {
    return kSpanForward.pack(forward) | kSpanBackward.pack(backward);
}

// ---- A row's route word(s) ----
// The flags (its dimension order, and which of the fabric links it takes) and the destination mask. With one
// word per row (up to 16 chips): mask | flags << 16. With two: word 0 the mask, word 1 the flags.
inline constexpr Field kFlagOrder{0, 1}, kFlagLink{kFlagOrder.end(), 1};
inline constexpr Field kMaskInWord{0, 16}, kFlagsInWord{kMaskInWord.end(), 16};

// ---- The tie-break hash ----
// A row's free choices (which way round a ring, X or Y first at equal links, which link) are made per row from row
// index x Knuth's multiplicative constant (2^32 / golden ratio): a fixed choice that spreads the rows evenly over both
// options. A product's bit b depends on the row's bits 0 .. b, so the high bits mix all of them, and one bit a choice
// keeps the choices independent. The ring tie is bit 30 here; the head takes bit 31 for the order and bit 29 for the
// link.
inline constexpr uint32_t kHashMultiplier = 2654435761u;
inline constexpr uint32_t kRingTieBit = 30;

// ---- Runtime args in each core's args block ----
namespace land_arg {
inline constexpr uint32_t kOut = 0, kWorker = 1, kHome = 2, kPorts = 3;
}  // namespace land_arg

// A port core of another chip only: the reader's kDir or the sender's kReadyX is this, and the kernel returns.
inline constexpr uint32_t kIdlePort = 0xFFFFFFFFu;

namespace reader_arg {
// out, plan, words (the port's semaphore words: addresses), then the values the factory appends in this order
inline constexpr uint32_t kOut = 0, kPlan = 1, kWords = 2, kRingOffsets = 3, kRingMask = 4, kMyRow = 5, kMyCol = 6,
                          kDir = 7, kLink = 8, kCount = 9;
}  // namespace reader_arg

namespace sender_arg {
// out, words (addresses), then the tail the factory builds in this order, then the fabric connection's values
inline constexpr uint32_t kOut = 0, kWords = 1, kReadyX = 2, kReadyY = 3, kDstMeshId = 4, kDstChipId = 5,
                          kRingOffsets = 6;
// per output stream (0: continue, 1 / 2: turn + / -): on, x, y, ring
inline constexpr uint32_t kStreams = 7, kStreamCount = 3, kStreamWords = 4;
inline constexpr uint32_t kStreamOn = 0, kStreamX = 1, kStreamY = 2, kStreamRing = 3;
inline constexpr uint32_t kNeighbourRow = kStreams + kStreamCount * kStreamWords, kNeighbourCol = kNeighbourRow + 1,
                          kDir = kNeighbourCol + 1;
inline constexpr uint32_t kFabric = kDir + 1;  // the fabric connection's args start here (the same on every port core)
}  // namespace sender_arg
// the fabric connection's args (TENSIX VC0: eth channel, teardown and buffer-index semaphores); the factory keeps them
// as the sender's runtime args from index 0 as well (args_table.hpp, kept args), where build_from_args reads them
inline constexpr uint32_t kFabricArgs = 3;

}  // namespace sparse_dispatch_2d_layout
