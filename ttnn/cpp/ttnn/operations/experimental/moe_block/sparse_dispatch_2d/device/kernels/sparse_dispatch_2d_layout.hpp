// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The sparse 2D dispatch's packed words and argument layouts that the host writes and the kernels read: one definition
// for the host (plan, factory, device operation), the ports and the codec workers. Plain constexpr only (no
// host dependencies): the kernels include it as is.
//
// The route word's layout (route_word) is also written by the MoE head's router (moe_head/device/kernels/
// router_common.hpp, route_words::put), and the ring tie bit (kRingTieBit) is the one its tie_break reads. That header
// is not included here (it is the head's); keep the two in step by hand.
#pragma once

#include <cstdint>
#include "../../../common/kernels/packed_expert_rows.hpp"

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
inline constexpr uint32_t kEntryBytes = kEntryWords * sizeof(uint32_t);

// Each port continues straight or turns in either direction on the other axis.
inline constexpr uint32_t kStraight = 0, kTurnPlus = 1, kTurnMinus = 2, kStreamCount = 3;
inline constexpr uint32_t kTurnMask = (1u << kTurnPlus) | (1u << kTurnMinus);
inline constexpr uint32_t kSemaphoreStride = 16;  // Bytes between independent NoC atomic targets.
// Word 0 identifies a row and its remaining hops and axis order. Word 1 is the destination mask.
inline constexpr Field kSlot{0, 16}, kHops{kSlot.end(), 4}, kOrder{kHops.end(), 1};
// An END entry (no row) carries a phase in word 0; a metadata page of SKIP is filler.
inline constexpr uint32_t kEndBit = 1u << 31, kSkipBit = 1u << 30;

namespace relay {
// The logical 8x8 worker grid straddles a gap in the Blackhole virtual X coordinates.
// The host validates this mapping before the ports use it for remote L1 addresses.
constexpr uint32_t kOriginX = 2, kOriginY = 1;
constexpr uint32_t kWidth = 8, kHeight = 8;
constexpr uint32_t kWorkers = kWidth * kHeight;
constexpr uint32_t virtual_x_offset(uint32_t x) {
    constexpr uint32_t gap_start = 5, gap_width = 2;  // Logical columns relative to kOriginX.
    return x + gap_width * (x >= gap_start);
}

// Group workers by DRAM bank. Alternate the NoC serving each group of
// eight consecutive slots, reversing the X placement on the other NoC.
// Slot bits select row pair, X half, column pair and row within a pair.
// The low bit of the column pair picks the NoC. NoC 0 flips the X half.
constexpr Field kRowPair{0, 2}, kSide{kRowPair.end(), 1}, kColumnPair{kSide.end(), 2}, kRow{kColumnPair.end(), 1};
constexpr uint32_t network(uint32_t slot) { return (slot >> kColumnPair.shift) & 1; }
constexpr uint32_t x(uint32_t slot) {
    constexpr auto half = kWidth / 2;
    return ((slot ^ half ^ kSide.pack(network(slot))) & half) | kColumnPair.get(slot);
}
constexpr uint32_t y(uint32_t slot) { return (kRowPair.mask() - kRowPair.get(slot)) * 2 + kRow.get(slot); }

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

// Workers pack local rows and land incoming packets directly in packed DRAM pages.
// Ports address the incoming and encoded regions at the start of each worker's arena.
namespace codec {
constexpr uint32_t kMaxWaves = 2 * relay::kHeight;  // Two columns of wave counters.
constexpr uint32_t kPendingBytes = 640;             // Local memory budget for the landing kernel's pending list.
constexpr uint32_t kMaxPages = kPendingBytes / sizeof(uint32_t);
// A piece contains whole or half tiles. Each BFP8_b tile starts with
// 64 shared exponents, even when only the first two faces are sent.
constexpr uint32_t kTileBytes = packed_expert_rows::kMantissas * sizeof(uint16_t);
constexpr uint32_t kHalfTileBytes = kTileBytes / 2;
// Supported routed widths span 5 to 7 half tiles, or 5 to 7 whole tiles.
constexpr uint32_t kMinHalfTiles = 5, kMaxHalfTiles = 7;
using packed_expert_rows::kBfpTile;
constexpr uint32_t tiles(uint32_t half_tiles) { return (half_tiles + 1) / 2; }
constexpr uint32_t wire_bytes(uint32_t half_tiles) {
    return packed_expert_rows::row_bytes(half_tiles * (kHalfTileBytes / sizeof(uint16_t)));
}

// Keep complete BFP8 tiles contiguous across the row. Only split on a
// whole-tile boundary, so the expert can address any tile directly.
struct PacketPlan {
    uint32_t pieces, half_tiles;  // One fabric packet per piece, half_tiles per piece.
};

// Raw BF16 has no reserved bit pattern. Append one full NoC beat so each
// of the four independently ordered streams has a distinct completion word.
inline constexpr uint32_t kCompletionBytes = 64;
constexpr PacketPlan packet_plan(uint32_t row_bytes, uint32_t payload, bool bf16 = false) {
    if (row_bytes % kHalfTileBytes != 0) {
        return {};
    }
    const uint32_t halves = row_bytes / kHalfTileBytes;
    const auto supported = [](uint32_t n) { return n >= kMinHalfTiles && n <= kMaxHalfTiles; };
    if (!supported(halves) && !(halves % 2 == 0 && supported(halves / 2))) {
        return {};
    }
    if (bf16) {
        // The largest supported row plus its trailer fits one Blackhole NoC burst.
        const auto fits = [&](uint32_t n) { return n + kCompletionBytes <= payload; };
        if (fits(row_bytes)) {
            return {1, halves};
        }
        return halves % 2 == 0 && fits(row_bytes / 2) ? PacketPlan{2, halves / 2} : PacketPlan{};
    }
    if (wire_bytes(halves) <= payload) {
        return {1, halves};
    }
    if (row_bytes % (2 * kTileBytes) == 0 && wire_bytes(halves / 2) <= payload) {
        return {2, halves / 2};
    }
    return {};
}
// A wide row that just misses one packet can only split if both halves contain whole tiles.
constexpr bool valid_packet_boundaries() {
    for (uint32_t n = kMinHalfTiles; n <= kMaxHalfTiles; ++n) {
        const auto row = n * kTileBytes;
        const auto payload = n * kBfpTile;
        if (packet_plan(row, payload).half_tiles != 2 * n ||
            packet_plan(row, payload - 1).pieces != (n % 2 == 0 ? 2u : 0u) ||
            packet_plan(row, payload / 2 - 1).pieces != 0) {
            return false;
        }
    }
    return true;
}
static_assert(valid_packet_boundaries());
// Flash transports 6144 BF16 values over two packets at the smaller fabric payload.
static_assert(packet_plan(12288, 12352, true).pieces == 1);
static_assert(packet_plan(12288, 6208, true).pieces == 2 && packet_plan(12288, 6207, true).pieces == 0);

// Each wave needs one landing page per source chip on every worker.
// Reuse the arena across passes without changing global slot numbers.
constexpr uint32_t rows_per_pass(uint32_t chips, uint32_t remaining) {
    const uint32_t waves = kMaxPages / chips;
    const uint32_t capacity = (waves < kMaxWaves ? waves : kMaxWaves) * relay::kWorkers;
    return remaining < capacity ? remaining : capacity;
}

struct Plan {
    uint32_t chips, waves, pieces, piece_tiles, page_bytes;
    bool bf16;
    // For BF16 one page is a raw piece plus its completion trailer. For BFP8 one page is a tile.
    constexpr uint32_t piece_pages() const { return bf16 ? 1 : piece_tiles; }
    constexpr uint32_t piece_stride() const { return piece_pages() * page_bytes; }
    constexpr uint32_t pages() const { return chips * waves; }
    constexpr uint32_t incoming_bytes() const { return pages() * pieces * piece_stride(); }
    constexpr uint32_t encoded_bytes() const { return waves * pieces * piece_stride(); }
    // Only the packed pages must survive for forwarding. Double-buffer the input
    // so the next DRAM read can overlap conversion of the current piece.
    constexpr uint32_t input_bytes() const { return (waves * pieces == 1 ? 1 : 2) * piece_tiles * kTileBytes; }
};

// Every worker participates in every wave, including a partially filled last wave.
constexpr Plan plan(uint32_t chips, uint32_t rows, PacketPlan packet, bool bf16 = false) {
    return {
        chips,
        (rows + relay::kWorkers - 1) / relay::kWorkers,
        packet.pieces,
        tiles(packet.half_tiles),
        bf16 ? packet.half_tiles * kHalfTileBytes + kCompletionBytes : kBfpTile,
        bf16};
}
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
inline constexpr uint32_t kInput = 0, kOut = 1, kWorker = 2, kHome = 3, kPorts = 4;
}  // namespace land_arg

// A port core of another chip only: the reader's kDir or the sender's kReadyX is this, and the kernel returns.
inline constexpr uint32_t kIdlePort = 0xFFFFFFFFu;

namespace reader_arg {
// Route plan and port semaphore addresses followed by the routing parameters.
inline constexpr uint32_t kPlan = 0, kWords = 1, kRingOffsets = 2, kRingMask = 3, kMyRow = 4, kMyCol = 5, kDir = 6,
                          kLink = 7;
}  // namespace reader_arg

namespace sender_arg {
// Port semaphore address, routing parameters and fabric connection.
inline constexpr uint32_t kWords = 0, kReadyX = 1, kReadyY = 2, kDstMeshId = 3, kDstChipId = 4, kRingOffsets = 5;
// per output stream (0: continue, 1 / 2: turn + / -): on, x, y, ring
inline constexpr uint32_t kStreams = kRingOffsets + 1, kStreamWords = 4;
inline constexpr uint32_t kStreamOn = 0, kStreamX = 1, kStreamY = 2, kStreamRing = 3;
inline constexpr uint32_t kNeighbourRow = kStreams + kStreamCount * kStreamWords, kNeighbourCol = kNeighbourRow + 1,
                          kDir = kNeighbourCol + 1;
inline constexpr uint32_t kFabric = kDir + 1;  // the fabric connection's args start here (the same on every port core)
}  // namespace sender_arg
// the fabric connection's args (TENSIX VC0: eth channel, teardown and buffer-index semaphores); the factory keeps them
// as the sender's runtime args from index 0 as well (args_table.hpp, kept args), where build_from_args reads them
inline constexpr uint32_t kFabricArgs = 3;

}  // namespace sparse_dispatch_2d_layout
