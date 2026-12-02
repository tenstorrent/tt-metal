// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch: full L1 packets relayed through worker cores, one fabric (TX) core per (direction, link), no
// DRAM queues, no mux. Plain constexpr / inline only: the host includes it too.
//
// Roles: TX(d, l) owns the fabric connection to the neighbour in direction d on link l (BRISC writer, NCRISC reader,
// a TRISC choosing what the reader reads); W(f, l, k) is worker k of the packets that arrive from the neighbour in
// direction f on link l (they move in f ^ 1). Worker core i is also planner i of this chip's own rows (class 0): its
// TRISCs route them and decode the landed packets, its BRISC and NCRISC move rows (worker_origin.hpp).
// Classes: a packet's class is its rows' hop generation c (0 at the owner). Every class has its own landing pool and
// credits end to end, staging is bounded per (out port, class), and a worker serves its classes independently (deepest
// first, a blocked class is skipped): the dependency graph is then acyclic (a class-c resource waits only on class c +
// 1).
#pragma once

#include <cstdint>

// ---- Directions: 0 X+ (column + 1), 1 X- , 2 Y+ (row + 1), 3 Y-. A packet sent by port d moves in d and lands on the
// neighbour's workers facing back (d ^ 1). A row's link: lane_of(row, links).
enum MeshDirection : uint32_t { kPositiveX, kNegativeX, kPositiveY, kNegativeY };
constexpr uint32_t opposite_direction(uint32_t direction) { return direction ^ 1u; }
constexpr bool is_x_direction(uint32_t direction) { return direction == kPositiveX || direction == kNegativeX; }
constexpr uint32_t kMaxLinks = 2;
// Rows a worker's local copy (own rows this chip needs, DRAM -> L1 -> DRAM) moves at once; each RISC's rank region
// holds max(rows a packet, this) rank pages.
constexpr uint32_t kCopyBatchRows = 8;

struct DispatchRuntimeArgs {
    enum : uint32_t {
        input,
        output,
        inbox,
        batch_index_tensor,
        layers_per_slot,
        layer_index,
        batch_index,
        fence_semaphore,
        arrived_semaphore,
        barrier_semaphore,
        inbox_semaphore,
        plan_table,
        rank_table,
        replay_buffer,
        replay_generation
    };
};

// ---- Entries (wire and staging): two words.
// word 0: row (22 bits) | hops left << 22 (3 bits) | generation << 25 (4 bits) | order << 29
// word 1: destination mask (bit i: chip i, row-major)
constexpr uint32_t kRowBits = 22;
constexpr uint32_t kHopsShift = kRowBits;
constexpr uint32_t kHopsBits = 3;
constexpr uint32_t kGenShift = kHopsShift + kHopsBits;
constexpr uint32_t kGenBits = 4;
constexpr uint32_t kOrderShift = kGenShift + kGenBits;
constexpr uint32_t kMaxRows = 1u << kRowBits;
constexpr uint32_t kEntryBytes = 2 * sizeof(uint32_t);
constexpr uint32_t entry_word0(uint32_t row, uint32_t hops, uint32_t gen, uint32_t order) {
    return row | (hops << kHopsShift) | (gen << kGenShift) | (order << kOrderShift);
}
constexpr uint32_t entry_row(uint32_t w0) { return w0 & ((1u << kRowBits) - 1); }
constexpr uint32_t entry_hops(uint32_t w0) { return (w0 >> kHopsShift) & ((1u << kHopsBits) - 1); }
constexpr uint32_t entry_gen(uint32_t w0) { return (w0 >> kGenShift) & ((1u << kGenBits) - 1); }
constexpr uint32_t entry_order(uint32_t w0) { return (w0 >> kOrderShift) & 1; }

// ---- A landing slot = one packet: header, then up to B entries, then the rows in entry order (END has no row).
constexpr uint32_t kSlotHeaderBytes = 16;  // Entry count, hop class, END flag, sequence stamp.
// DRAM <-> L1 transfers need 64 B alignment on Blackhole: rows start 64 B aligned in a slot, slots are 64 B multiples,
// and every L1 buffer a kernel moves rows or entries through starts at align64(its CB's base) (CBs get 64 B of slack).
constexpr uint32_t align64(uint32_t x) { return (x + 63) & ~63u; }
constexpr uint32_t slot_rows_offset(uint32_t rows_per_packet) {
    return align64(kSlotHeaderBytes + rows_per_packet * kEntryBytes);
}
constexpr uint32_t slot_bytes(uint32_t rows_per_packet, uint32_t row_bytes) {
    return align64(slot_rows_offset(rows_per_packet) + rows_per_packet * row_bytes);
}

// ---- Row hash (Knuth): bit 30 every ring tie, bit 31 the order tie.
constexpr uint32_t kHash = 2654435761u;
constexpr uint32_t hbit(uint32_t row, uint32_t bit) { return ((row * kHash) >> bit) & 1; }
constexpr uint32_t kTieBit = 30;
constexpr uint32_t kOrderBit = 31;
// A row's link: hash bits 21..28 modulo the link count (bits 29..31 pick the tree, so links stay independent of it).
constexpr uint32_t lane_of(uint32_t row, uint32_t lanes) { return (((row * kHash) >> 21) & 0xFF) % lanes; }

// ---- Spans. A span byte: hops forward | hops backward << 4.
constexpr uint32_t span_fwd(uint32_t s) { return s & 0xF; }
constexpr uint32_t span_bwd(uint32_t s) { return (s >> 4) & 0xF; }

// The span from pos covering the set positions of line_mask on an axis of n chips. A ring uses `table` (2^n x 2 bytes,
// indexed by the mask rotated to pos, then the tie bit; built on the host by the same rule as sparse_dispatch_2d's
// span_entry); a line's span is forced.
template <uint32_t n, bool wrap>
inline uint32_t span_of(const uint8_t* table, uint32_t pos, uint32_t line_mask, uint32_t tie) {
    uint32_t m = line_mask & ~(1u << pos) & ((1u << n) - 1);
    if (m == 0) {
        return 0;
    }
    if constexpr (wrap) {
        const uint32_t rot = ((m >> pos) | (m << (n - pos))) & ((1u << n) - 1);
        return table[rot * 2 + tie];
    } else {
        const uint32_t hi = 31 - __builtin_clz(m);
        const uint32_t lo = __builtin_ctz(m);
        return (hi > pos ? hi - pos : 0) | ((lo < pos ? pos - lo : 0) << 4);
    }
}

// The mesh's routing: R rows x C columns, row-major chips, each axis a ring or a line.
template <uint32_t R, uint32_t C, bool WX, bool WY>
struct Routing {
    const uint8_t* xring;
    const uint8_t* yring;

    static constexpr uint32_t rows_in_col(uint32_t m, uint32_t c) {
        uint32_t rm = 0;
        for (uint32_t r = 0; r < R; ++r) {
            rm |= ((m >> (r * C + c)) & 1) << r;
        }
        return rm;
    }
    static constexpr uint32_t cols_in_row(uint32_t m, uint32_t r) { return (m >> (r * C)) & ((1u << C) - 1); }

    uint32_t xspan(uint32_t c, uint32_t cm, uint32_t tie) const { return span_of<C, WX>(xring, c, cm, tie); }
    uint32_t yspan(uint32_t r, uint32_t rm, uint32_t tie) const { return span_of<R, WY>(yring, r, rm, tie); }

    // turn at (r, c) into_x (else Y): over the destinations in this chip's row (column)
    uint32_t turn(bool into_x, uint32_t r, uint32_t c, uint32_t m, uint32_t tie) const {
        return into_x ? xspan(c, cols_in_row(m, r), tie) : yspan(r, rows_in_col(m, c), tie);
    }
};

// A row's destination mask split by line, computed once per row: everything the order choice and the owner's first
// hops need, as table lookups (the planner's hot path).
template <uint32_t R, uint32_t C, bool WX, bool WY>
struct RowTree {
    uint32_t row_bits[R];    // destinations in mesh row r, as a column mask
    uint32_t col_bits[C]{};  // destinations in mesh column c, as a row mask
    uint32_t rows_mask = 0;
    uint32_t cols_mask = 0;

    // Each group of C bits describes one mesh row. Transpose those groups to get the rows in each column.
    RowTree(uint32_t destinations) {
        for (uint32_t row = 0; row < R; ++row) {
            const uint32_t columns = Routing<R, C, WX, WY>::cols_in_row(destinations, row);
            row_bits[row] = columns;
            cols_mask |= columns;
            rows_mask |= static_cast<uint32_t>(columns != 0) << row;
            for (uint32_t column = 0; column < C; ++column) {
                col_bits[column] |= ((columns >> column) & 1u) << row;
            }
        }
    }
    // Count first-leg edges and each visited chip's perpendicular branch. The first axis is fixed at compile time.
    template <bool HorizontalFirst>
    uint32_t edges(const Routing<R, C, WX, WY>& routing, uint32_t row, uint32_t column, uint32_t tie) const {
        constexpr uint32_t axis_length = HorizontalFirst ? C : R;
        const uint32_t origin = HorizontalFirst ? column : row;
        const uint32_t first_leg =
            HorizontalFirst ? routing.xspan(column, cols_mask, tie) : routing.yspan(row, rows_mask, tie);
        const uint32_t backward = span_bwd(first_leg);
        const uint32_t forward = span_fwd(first_leg);
        uint32_t edge_count = backward + forward;
        for (uint32_t step = 0; step <= backward + forward; ++step) {
            const uint32_t position = (origin + axis_length - backward + step) % axis_length;
            const uint32_t branch = HorizontalFirst ? routing.yspan(row, col_bits[position], tie)
                                                    : routing.xspan(column, row_bits[position], tie);
            edge_count += span_bwd(branch) + span_fwd(branch);
        }
        return edge_count;
    }

    // Prefer the shorter tree. The row hash breaks ties consistently across the mesh.
    uint32_t order(const Routing<R, C, WX, WY>& routing, uint32_t mesh_row, uint32_t mesh_column, uint32_t row) const {
        const uint32_t tie = hbit(row, kTieBit);
        const uint32_t horizontal_edges = edges<true>(routing, mesh_row, mesh_column, tie);
        const uint32_t vertical_edges = edges<false>(routing, mesh_row, mesh_column, tie);
        if (horizontal_edges == vertical_edges) {
            return hbit(row, kOrderBit);
        }
        return vertical_edges < horizontal_edges;
    }
    // the owner's hops in direction d (0 X+, 1 X-, 2 Y+, 3 Y-): its first leg, or its own turn
    uint32_t own_hops(
        const Routing<R, C, WX, WY>& rt, uint32_t r0, uint32_t c0, uint32_t order, uint32_t d, uint32_t tie) const {
        const bool axis_x = is_x_direction(d);
        uint32_t sp;
        if (axis_x) {
            sp = order == 0 ? rt.xspan(c0, cols_mask, tie) : rt.xspan(c0, row_bits[r0], tie);
        } else {
            sp = order == 1 ? rt.yspan(r0, rows_mask, tie) : rt.yspan(r0, col_bits[c0], tie);
        }
        return (d & 1) == 0 ? span_fwd(sp) : span_bwd(sp);
    }
};

// ---- A packet slot (landing pools, staging, send buffers): header, B entries (routing entry words), rows at align64.
// header word 0: entries, word 1: class, word 2: END flag (an END(class) packet has no entries).
constexpr uint32_t kHeaderEntryCount = 0;
constexpr uint32_t kHeaderHopClass = 1;
constexpr uint32_t kHeaderEndFlag = 2;
// With sequence stamps, data lands without the router's per-packet write flush. The TX reader stamps the packet's
// sequence number (per landing worker and class) in header word 3 and in the packet's last 16 B: the padding of its
// last row (rows are aligned pages), or bytes 48-63 of a header-only END. The worker trusts the header once its stamp
// is there, then reads the slot once the trailer stamp is there too (the write landed: a packet's bytes land in address
// order). Before the credit goes back (and at start) it zeroes the header stamp, END's trailer word and every row's
// stamp word, so a trailer not yet written reads 0. Stamps also reach the output's row padding (never its logical
// bytes).
constexpr uint32_t kEndPacketBytes = 64;
constexpr uint32_t kStampTrailerBytes = 16;
constexpr uint32_t kHeaderSequenceStamp = 3;
constexpr uint32_t seq_trailer(uint32_t B, uint32_t row_bytes, uint32_t n, bool end) {
    return (end ? kEndPacketBytes : slot_rows_offset(B) + n * row_bytes) - kStampTrailerBytes;
}
constexpr uint32_t kSeqMagic = 0x5E000000;

// ---- Control block: one CB (index 0, on every core of the program: the same L1 address everywhere), zeroed by its
// core at the start of a call before the chip barrier; nothing writes it before that barrier.
constexpr uint32_t kMaxClasses = 16;
constexpr uint32_t kMaxWorkersPerLink = 8;
constexpr uint32_t kMaxProducers = 112;
constexpr uint32_t kMeshDirections = 4;
constexpr uint32_t kMaxRequesterMaskWords = 512;

// Every role uses the same control-buffer base, so a core can form a remote counter address using its local layout.
struct SenderControl {
    uint32_t returned_credits[kMaxWorkersPerLink][kMaxClasses];
    uint32_t owed_credits[kMaxWorkersPerLink][kMaxClasses];
    uint32_t finished_workers;
    uint32_t total_owed_credits;
    uint32_t published_by_producer[kMaxProducers][kMaxClasses];
    uint32_t published_by_class[kMaxClasses];
    uint32_t finished_producers[kMaxClasses];
    uint32_t total_published;
};

struct WorkerControl {
    uint32_t arrived_packets[kMaxClasses];
    uint32_t freed_forward_slots[kMeshDirections][kMaxClasses];
    uint32_t freed_origin_slots[kMeshDirections * kMaxLinks];
};

// The worker stages aligned plan summaries and requester masks immediately after its counters.
constexpr uint32_t kControlBufferBytes = 9 * 1024;
static_assert(sizeof(SenderControl) <= kControlBufferBytes);

// TX send CB: kRing packet buffers (the reader fills, the writer sends), the credit snapshot, then kRing descriptors
// (worker, class, landing slot address, payload bytes).
struct SendDescriptor {
    uint32_t destination_worker;
    uint32_t hop_class;
    uint32_t landing_address;
    uint32_t payload_bytes;
};
static_assert(sizeof(SendDescriptor) == 4 * sizeof(uint32_t));
constexpr uint32_t kRing = 8;
constexpr uint32_t kCreditBytes = kMaxWorkersPerLink * kMaxClasses * sizeof(uint32_t);
constexpr uint32_t cred_l1(uint32_t send_l1, uint32_t sbytes) { return send_l1 + kRing * sbytes; }
constexpr uint32_t desc_l1(uint32_t send_l1, uint32_t sbytes) { return cred_l1(send_l1, sbytes) + kCreditBytes; }
constexpr uint32_t send_cb_bytes(uint32_t sbytes) {
    return kRing * sbytes + kCreditBytes + kRing * sizeof(SendDescriptor) + 64;  // (+64: the kernels align the base up)
}

// Each outgoing direction has a staging ring for every forwarded class. Class 1 absorbs locally originated traffic.
constexpr uint32_t kFirstForwardClassDepth = 4;
constexpr uint32_t stage_depth(uint32_t hop_class, uint32_t depth) {
    return hop_class == 1 ? kFirstForwardClassDepth : depth;
}
// Number of slots before this class in one direction. Origin slots are stored separately.
constexpr uint32_t stage_prefix(uint32_t hop_class, uint32_t depth) {
    return hop_class <= 1 ? 0 : kFirstForwardClassDepth + (hop_class - 2) * depth;
}
// A worker's rows move on (straight) or turn, never back toward the direction they came from: its staging holds the
// other three directions only.
constexpr uint32_t kStageDirections = kMeshDirections - 1;
constexpr uint32_t stage_direction_index(uint32_t direction, uint32_t incoming_direction) {
    return direction < incoming_direction ? direction : direction - 1;
}
constexpr uint32_t worker_stage_slots(uint32_t classes, uint32_t depth) {
    return kStageDirections * stage_prefix(classes, depth);
}
// Slot `slot` of (outgoing direction, class) in the staging of a worker whose packets arrive from incoming_direction.
constexpr uint32_t stage_offset(
    uint32_t direction,
    uint32_t incoming_direction,
    uint32_t hop_class,
    uint32_t slot,
    uint32_t classes,
    uint32_t depth,
    uint32_t slot_bytes) {
    return (stage_direction_index(direction, incoming_direction) * stage_prefix(classes, depth) +
            stage_prefix(hop_class, depth) + slot) *
           slot_bytes;
}
// Origin slots follow all the forwarding rings, with one ring per port.
constexpr uint32_t origin_slot_off(
    uint32_t port, uint32_t slot, uint32_t classes, uint32_t depth, uint32_t origin_depth, uint32_t slot_bytes) {
    return (worker_stage_slots(classes, depth) + port * origin_depth + slot) * slot_bytes;
}
constexpr uint32_t pool_offset(uint32_t hop_class, uint32_t slot, uint32_t slots_per_class, uint32_t slot_bytes) {
    return (hop_class * slots_per_class + slot) * slot_bytes;
}

// The worker's CPU work on a landed slot (entry decode, turn / span routing, onward entry words) runs on the core's
// TRISCs (worker_routing_trisc.cpp; class c on TRISC c % 3), which write a plan a landing slot (index
// pool_offset(c, s, pool, 1)) in the plan CB; the worker (BRISC / NCRISC) only moves rows over the NoC.
// A TRISC publishes packet_sequence after writing the per-direction counts and all row routes.
struct alignas(16) PacketPlanHeader {
    uint32_t packet_sequence;
    uint32_t rows_per_direction[kMeshDirections];
};

struct RowRoute {
    // Low two bits count onward copies; each subsequent two-bit field selects one copy's direction.
    uint32_t directions;
    uint32_t routing_entries[kMeshDirections - 1];
};
constexpr uint32_t kDirectionBits = 2;
constexpr uint32_t kDirectionMask = (1u << kDirectionBits) - 1;
constexpr uint32_t direction_shift(uint32_t copy_index) { return (copy_index + 1) * kDirectionBits; }

constexpr uint32_t plan_slot_bytes(uint32_t rows_per_packet) {
    return sizeof(PacketPlanHeader) + rows_per_packet * sizeof(RowRoute);
}

// The TX reader's command queue (port_slot_chooser_trisc.cpp) in L1
enum class ReaderCommandKind : uint32_t { ReadPacket, EndClass, Finish };
struct ReaderCommand {
    ReaderCommandKind kind;
    uint32_t producer;
    uint32_t hop_class;
    uint32_t destination_worker;
    uint32_t staging_offset;
    uint32_t landing_address;
    uint32_t sequence_stamp;
    uint32_t reserved;
};
static_assert(sizeof(ReaderCommand) == 8 * sizeof(uint32_t));
constexpr uint32_t kReaderQueueCapacity = 16;
constexpr uint32_t kReaderQueueHeaderWords = 32;
constexpr uint32_t kReaderCommandsProduced = 0;
constexpr uint32_t kReaderCommandsConsumed = 16;
constexpr uint32_t reader_queue_bytes() {
    return kReaderQueueHeaderWords * sizeof(uint32_t) + kReaderQueueCapacity * sizeof(ReaderCommand);
}
// The slot chooser's (port_slot_chooser_trisc.cpp) counters, in L1: sent[K][G], pulled[P + 4 K][G],
// packets_pulled_by_class, next_worker, cursor (G each). Not in the TRISC's 4 KB local memory: they grow with the mesh
// and the links, and the stack shares that memory.
constexpr uint32_t slot_chooser_scratch_words(uint32_t K, uint32_t P, uint32_t G) { return (K + P + 4 * K + 3) * G; }

struct CoreCoordinateArgs {
    enum : uint32_t { x, y, words };
};

struct WorkerRuntimeArgs {
    enum : uint32_t {
        barrier_x,
        barrier_y,
        incoming_direction,
        worker_index,
        chip_index,
        producer_index,
        active_directions,
        sender_coordinates,
        planner_index = sender_coordinates + kMeshDirections * CoreCoordinateArgs::words,
        active_ports,
        port_coordinates
    };
};

struct PortReaderRuntimeArgs {
    enum : uint32_t { direction, link_index, worker_coordinates };
    static constexpr uint32_t worker_count(uint32_t workers_per_link) {
        return worker_coordinates + kMeshDirections * workers_per_link * CoreCoordinateArgs::words;
    }
};

// Producers of TX(d, l): planners 0..P-1, then W(f, l, k) at P + f * K + k.
constexpr uint32_t worker_producer(uint32_t P, uint32_t K, uint32_t f, uint32_t k) { return P + f * K + k; }
