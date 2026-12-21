// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES (the host's conv2d_codegen_lanes.cpp): what its kernels share.
//
// THE BANKS AND THE GROUPS. The prepared weight is a tensor of one-tile pages interleaved over the DRAM's two banks,
// so bank b holds the tiles W[k, n] of the channel tiles n of parity b, in K order and within a K tile in channel
// order. A PART is the weight tiles of one K tile, or the bias tiles, that a pass or two of every NEO of a cluster
// take: part_tiles tiles.
//   - Where a bank has part_tiles channel tiles or more, its channel tiles are cut into GROUPS of part_tiles (the
//     bank's tiles part_tiles * q and up: two passes' channel tiles), and a part is a group's tiles of one K tile:
//     one run of its bank.
//   - A call of fewer channel tiles has one group of all of them, and a part is both banks' tiles of a K tile: a run
//     of each bank (part_banks 2), bank 0's first.
//
// THE STREAMS. The parts reach every core as STREAMS, each sent by one hart on one multicast channel, in an order of
// its own. With two streams (a LANE each) stream t is bank t: its groups in the bank's order. With one stream the
// two banks' groups take turns: the stream's group u is group u / 2 of bank u % 2. A stream's group goes as its bias
// part and then its part of each K tile, which is the order a NEO needs them: it sums a group in one sweep along K
// that starts from the group's bias.
//
// THE STORE. Every core of the program has the same region of L1 (the host's scratch tensor: one address on every
// core), which holds the streams as slots at fixed places:
//
//   store + 0                     the signal page: words only this core's harts store, or one hart of another core
//                                 writes (lanes::Signal)
//   store + stream_at(t)          stream t: slots s = 0 .. slots - 1, slot_bytes apart, group after group
//       slot bias_slot(u)         the bias tiles of the stream's group u (with LANES_BIAS_ROWS of its first group
//                                 alone: a later group's bias rides as rows in the slot ahead of it, THE BIAS ROWS)
//       slot part_slot(u, k)      its weight tiles of K tile k
//       slot end_slot             nothing but its mark (the end mark)
//   tile in_tile(f, k)            the spread: K tile k of the input of the core's foreign tile-row f
//   tile out_tile(f, n)           and channel tile n of its output
//
// A slot is one tile of room, whose last mark_bytes hold the slot's MARK, and behind it the part's tiles, so a slot's
// mark and tiles are one run of packet_bytes: one NoC packet, and the tiles sit at whole tile indices from the store's
// start (tile_at), where an unpacker's buffer descriptor reaches them.
//
// THE MARK. Slot s carries mark_word(nonce, s) in its mark. A stream's injector reads slot after slot from the banks
// (conv2d_lanes_read.cpp: its reader hart stores a slot's mark when the slot's read is acknowledged) and sends each as
// one packet, mark and tiles, on one multicast channel (conv2d_lanes_send.cpp). One sender's packets on one channel
// arrive in the order they were sent, so the mark of slot s + 1 in a core's store says that the whole of slot s has
// landed there: nothing tests the data of a packet that may still be on its way (usable_mark). The nonce is the
// call's own (a runtime argument that every call changes; a mark keeps its low 16 bits), so that what an earlier
// call left in the store is not taken for this call's.
//
// ONE SENDER (the host's LanesMode::OneSender; two streams). Every core gets both lanes from one core, a multicast
// channel a lane. That core reads one bank itself; the other bank is read by the feeder, a core beside it, whose
// sender hart sends its lane to the one sender alone. A second sender hart of the one sender forwards that lane: it
// sends a slot once the mark that proves it whole in its own store has landed there.
//
// A COLUMN (the host's column streams, conv2d_codegen_stream.hpp: built with LANES_BANK_ROW_TILES). The program's
// channel tiles are then a slice of the call's: a bank's tiles of a K tile are LANES_BANK_ROW_TILES tiles, of which
// the program's are those from tile `bank_tile` on, a runtime argument of its reader. A column's parts are both
// banks' tiles, and it may have several GROUPS of them: group u is tiles u * run_tiles and up of the column's tiles
// of each bank, and the stream sends group after group, so that an engine sums a column's channel tiles in as many
// sweeps along K, each following its own group. Everything else is as it is for a program that takes the call's every
// channel tile: the slots, the marks, what a mark proves. With LANES_SEND_UNICAST a sender hart sends a slot's packet
// to each core of its rectangle as a unicast write instead of one multicast (conv2d_lanes_send.cpp): a core's packets
// still follow one another on one channel, so its marks arrive in the slots' order.
//
// THE SPREAD (the host's Plan::lanes_spread; two lanes that both reach every core by multicast). For every group of
// its lanes (spread_groups: all of a lane's) a core then also computes FOREIGN tile-rows, rows of other cores' shards:
// up to foreign_rows whole ones, or the half of one row that its home leaves it: of the pair of channel tiles that each
// NEO takes of a part, the NEOs of the row's home compute the first on that row and this core's NEOs the second. The
// core's mover hart (conv2d_lanes_move.cpp) reads a foreign row's input tiles from its home into the store's foreign
// input, once for the call, turn_tiles K tiles of every row at a time (a TURN), and counts the turns whose reads are
// acknowledged (Signal::foreign_in); the NEOs unpack a turn's tiles once that count has it, pack the row's output
// tiles of a group into the store's foreign output and count the rows that are packed, group after group
// (Signal::packed); the mover then writes a row's tiles of the group to their place in its home's output shard.
// Both counts carry the call's nonce (count_word, packed_field), as the marks do.

#pragma once

#include <cstdint>

#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_l1.hpp"

namespace lanes {

constexpr uint32_t k_tiles = get_arg(args::k_tiles);
constexpr uint32_t bank_groups = get_arg(args::groups);     // a bank's groups
constexpr uint32_t streams = get_arg(args::streams);        // 2: a stream a bank (the lanes); 1: one for both banks
constexpr uint32_t part_tiles = get_arg(args::part_tiles);  // a part's tiles
constexpr uint32_t part_banks = get_arg(args::part_banks);  // the banks a part's tiles come from
constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
constexpr uint32_t num_banks = 2;
#ifdef LANES_BANK_ROW_TILES
constexpr bool column = true;
#else
constexpr bool column = false;
#endif
static_assert(streams == 1 || streams == num_banks, "a stream a bank, or one stream");
static_assert(
    part_banks == 1 || (part_banks == num_banks && streams == 1 && (bank_groups == 1 || column)),
    "a part of both banks' tiles is a part of one stream: of its one group, or of a column's groups");

constexpr uint32_t mark_bytes = 64;
constexpr uint32_t slot_tiles = part_tiles + 1;
constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;
constexpr uint32_t packet_bytes = mark_bytes + part_tiles * tile_bytes;  // a slot's mark and tiles: one packet
constexpr uint32_t data_bytes = part_tiles * tile_bytes;                 // a slot's tiles
constexpr uint32_t run_tiles = part_tiles / part_banks;                  // a part's tiles of one bank: one run of it
constexpr uint32_t run_bytes = run_tiles * tile_bytes;
static_assert(run_tiles * part_banks == part_tiles, "a part's banks have as many of its tiles each");
// a stream's groups
constexpr uint32_t stream_groups = part_banks == num_banks ? bank_groups : bank_groups * num_banks / streams;
// LANES_BIAS_ROWS (the host's Plan::lanes_bias_rows; two lanes): only a lane's FIRST group has a bias slot. A later
// group's bias travels as its ROWS (see "THE BIAS ROWS" below): its slots are its K tiles'.
#ifdef LANES_BIAS_ROWS
constexpr bool bias_rows = true;
#else
constexpr bool bias_rows = false;
#endif
static_assert(!bias_rows || (streams == num_banks && !column), "the bias rows are a lane's: one bank's tiles");
constexpr uint32_t group_slots = bias_rows ? k_tiles : k_tiles + 1;  // the slots a group adds to its stream
constexpr uint32_t slots = (bias_rows ? 1 : 0) + stream_groups * group_slots + 1;
constexpr uint32_t signal_tiles = 1;
constexpr uint32_t streams_tiles = streams * slots * slot_tiles;
// The spread: the foreign tile-rows a core's store has room for (none without the spread), the groups of a lane for
// which the cores compute them (every group of it), the tiles of a tile-row of the input and of the output, the K
// tiles of a turn, and a cluster's NEOs.
constexpr uint32_t foreign_rows = get_arg(args::foreign_rows);
constexpr uint32_t spread_groups = get_arg(args::spread_groups);
constexpr uint32_t in_row_tiles = get_arg(args::in_row_tiles);
constexpr uint32_t out_row_tiles = get_arg(args::out_row_tiles);
constexpr uint32_t turn_tiles = get_arg(args::turn_tiles);
constexpr uint32_t neos = get_arg(args::neos);
constexpr bool spread = foreign_rows != 0;
static_assert(
    !spread || (streams == num_banks && part_banks == 1),
    "the spread is for two lanes: a NEO has one pass a group of its lane");
static_assert(
    spread ? spread_groups == stream_groups : spread_groups == 0, "the spread groups are a lane's groups, all of them");
static_assert(!spread || in_row_tiles % turn_tiles == 0, "a foreign row's K tiles are whole turns");
constexpr uint32_t store_tiles = signal_tiles + streams_tiles + foreign_rows * (in_row_tiles + out_row_tiles);
static_assert(get_arg(args::store_tiles) == store_tiles, "the host sized the store for another layout");
static_assert(mark_bytes <= tile_bytes && mark_bytes % 16 == 0, "the mark lies in the slot's first tile of room");

// Offsets from the store's start.
constexpr uint32_t stream_at(uint32_t stream) { return (signal_tiles + stream * slots * slot_tiles) * tile_bytes; }
constexpr uint32_t slot_at(uint32_t stream, uint32_t slot) { return stream_at(stream) + slot * slot_bytes; }
constexpr uint32_t mark_at(uint32_t stream, uint32_t slot) { return slot_at(stream, slot) + tile_bytes - mark_bytes; }
constexpr uint32_t data_at(uint32_t stream, uint32_t slot) { return slot_at(stream, slot) + tile_bytes; }
// The index of tile j of a slot, in tiles from the store's start.
constexpr uint32_t tile_at(uint32_t stream, uint32_t slot, uint32_t j = 0) {
    return signal_tiles + (stream * slots + slot) * slot_tiles + 1 + j;
}
// The slots of a stream's group u (with the bias rows only group 0 has a bias slot).
constexpr uint32_t bias_slot(uint32_t u) { return bias_rows ? 0 : u * group_slots; }
constexpr uint32_t part_slot(uint32_t u, uint32_t k) {
    return bias_rows ? 1 + u * k_tiles + k : u * group_slots + 1 + k;
}
constexpr uint32_t end_slot = slots - 1;
// THE BIAS ROWS. A bias tile's values are the first row of its two top faces. The rows of a group's part_tiles bias
// tiles, tile after tile and of a tile its top-left face's first, lie in the room tile of the slot BEFORE the group's
// first K tile (the last K tile's slot of the group before), right ahead of that slot's mark: that slot's packet is
// one run of the rows, the mark and the tiles. So a group's bias costs its stream the rows' bytes, not a slot, and
// is proven whole a slot ahead of the group's first K tile, as a bias slot is.
constexpr uint32_t face_bytes = tile_bytes / 4;
constexpr uint32_t face_row_bytes = face_bytes / 16;
constexpr uint32_t bias_tile_rows = 2;  // a bias tile's values: the first row of its two top faces
constexpr uint32_t rows_bytes = part_tiles * bias_tile_rows * face_row_bytes;
static_assert(
    !bias_rows || (mark_bytes % face_row_bytes == 0 && rows_bytes + mark_bytes <= face_bytes),
    "a group's bias rows and the mark are rows of the room tile's last face");
// The slot that carries the rows of group u (u >= 1), and whether a slot carries a group's rows.
constexpr uint32_t rows_slot(uint32_t u) { return part_slot(u - 1, k_tiles - 1); }
constexpr bool carries_rows(uint32_t slot) {
    return bias_rows && slot != 0 && slot % k_tiles == 0 && slot / k_tiles < stream_groups;
}
static_assert(!bias_rows || stream_groups < 2 || carries_rows(rows_slot(1)), "the second group's rows ride");
static_assert(!bias_rows || !carries_rows(part_slot(stream_groups - 1, k_tiles - 1)), "no group behind the last");
// The rows' place in the store (an offset from its start), the index of the room tile that holds them (in tiles from
// the store's start), and the face and the row of that tile where the rows of the part's tile j begin.
constexpr uint32_t rows_at(uint32_t stream, uint32_t slot) { return mark_at(stream, slot) - rows_bytes; }
constexpr uint32_t room_tile(uint32_t stream, uint32_t slot) { return tile_at(stream, slot) - 1; }
constexpr uint32_t rows_face = 3;
constexpr uint32_t rows_row(uint32_t j) {
    return (face_bytes - mark_bytes - rows_bytes) / face_row_bytes + j * bias_tile_rows;
}
// A stream's group u where a part is one bank's tiles: its bank and its place q among the bank's groups.
constexpr uint32_t bank_of(uint32_t stream, uint32_t u) { return streams == num_banks ? stream : u % num_banks; }
constexpr uint32_t bank_group_of(uint32_t u) { return streams == num_banks ? u : u / num_banks; }
// The output channel tile of tile j of a part of the stream's group u.
constexpr uint32_t channel_tile(uint32_t stream, uint32_t u, uint32_t j) {
    return part_banks == num_banks ? j / run_tiles + num_banks * (u * run_tiles + j % run_tiles)
                                   : bank_of(stream, u) + num_banks * (bank_group_of(u) * part_tiles + j);
}
// Run r of a part of the stream's group u (the part's tiles r * run_tiles and up): its bank, and where it lies in
// the bank, in tiles from the bank's first page of the bias tensor (the bias part) or of the weight tensor (the part
// of K tile k).
constexpr uint32_t run_bank(uint32_t stream, uint32_t u, uint32_t r) {
    return part_banks == num_banks ? r : bank_of(stream, u);
}
// (A bank's tiles of a K tile: the program's own, or with a column the call's, bank_row_tiles.)
#ifdef LANES_BANK_ROW_TILES
constexpr uint32_t bank_row_tiles = LANES_BANK_ROW_TILES;
#else
constexpr uint32_t bank_row_tiles = part_banks == num_banks ? run_tiles : bank_groups * part_tiles;
#endif
static_assert(
    bank_row_tiles >= bank_groups * (part_banks == num_banks ? run_tiles : part_tiles),
    "a bank's tiles of a K tile hold the program's");
// (a group's tiles of a bank: where a part is both banks' tiles, run_tiles of each)
constexpr uint32_t bias_bank_tile(uint32_t u) {
    return part_banks == num_banks ? u * run_tiles : bank_group_of(u) * part_tiles;
}
// THE TAPS BY BAND (LANES_TAP_TILES: a column of a 3x3 window at stride 2, conv2d_columns.hpp; the K tiles of a
// tap). The engines of such a column read one of four bands of the input for a tap, and the bands come in one after
// the other. So the stream brings a group's K tiles tap by tap in the order of the taps' bands, not in the
// weight's: the taps of the first band, (0, 0), (0, 2), (2, 0), (2, 2), then those of the second, (0, 1), (2, 1),
// of the third, (1, 0), (1, 2), and the one tap of the last, (1, 1), whose band is then needed last. Slot
// part_slot(u, p) holds the weight tiles of K tile stream_k(p); without the define (tap_tiles 0) a slot's K tile is
// its place.
#ifdef LANES_TAP_TILES
constexpr uint32_t tap_tiles = LANES_TAP_TILES;
constexpr uint32_t tap_at(uint32_t turn) {
    return turn == 0   ? 0
           : turn == 1 ? 2
           : turn == 2 ? 6
           : turn == 3 ? 8
           : turn == 4 ? 1
           : turn == 5 ? 7
           : turn == 6 ? 3
           : turn == 7 ? 5
                       : 4;
}
static_assert(k_tiles == 9 * tap_tiles, "nine taps of tap_tiles K tiles each");
constexpr uint32_t stream_k(uint32_t place) { return tap_at(place / tap_tiles) * tap_tiles + place % tap_tiles; }
#else
constexpr uint32_t tap_tiles = 0;
constexpr uint32_t tap_at(uint32_t turn) { return turn; }
constexpr uint32_t stream_k(uint32_t place) { return place; }
#endif
// (the weight tiles of a group's K tile at place k of the stream)
constexpr uint32_t part_bank_tile(uint32_t u, uint32_t k) { return stream_k(k) * bank_row_tiles + bias_bank_tile(u); }
// The spread: the index of K tile k of the input of the core's foreign row f, and of channel tile n of its output,
// in tiles from the store's start.
constexpr uint32_t in_tile(uint32_t f, uint32_t k = 0) { return signal_tiles + streams_tiles + f * in_row_tiles + k; }
constexpr uint32_t out_tile(uint32_t f, uint32_t n = 0) {
    return signal_tiles + streams_tiles + foreign_rows * in_row_tiles + f * out_row_tiles + n;
}
// A NEO's channel tiles of a part: a pair (tiles j0 and j0 + 1 of the part). Of a half row every NEO of the row's
// home computes tile home_half_tile of its pair, every NEO of the core it is a foreign row for the other one.
constexpr uint32_t pair_tiles = 2;
constexpr uint32_t home_half_tile = 0;
constexpr uint32_t foreign_half_tile = 1 - home_half_tile;

// A slot's mark of the call `nonce`.
constexpr uint32_t kMagic = 0x4C000000u;
static_assert(slots < 0xFF, "a slot's index in the mark's low byte");
constexpr uint32_t mark_word(uint32_t nonce, uint32_t slot) { return kMagic | ((nonce & 0xFFFFu) << 8) | (slot + 1); }
// The slot whose mark says that slot `slot` is whole in a store: the next one's.
constexpr uint32_t usable_mark(uint32_t slot) { return slot + 1; }

// The slots a mark proves whole (slots 0 .. count - 1), if `word` is a mark of this call; else none.
constexpr uint32_t proven_by(uint32_t nonce, uint32_t word) {
    return (word & 0xFFFFFF00u) == (kMagic | ((nonce & 0xFFFFu) << 8)) ? (word & 0xFFu) - usable_mark(0) : 0;
}

// The spread: a count of the call `nonce` as a word of the signal page, and the count such a word holds: none for a
// word of any other origin (what an earlier call left there).
constexpr uint32_t kCountMagic = 0x43000000u;
static_assert(!spread || in_row_tiles / turn_tiles <= 0xFF, "a count of turns in a word's low byte");
constexpr uint32_t count_word(uint32_t nonce, uint32_t count) { return kCountMagic | ((nonce & 0xFFFFu) << 8) | count; }
constexpr uint32_t count_of(uint32_t nonce, uint32_t word) {
    return (word & 0xFFFFFF00u) == (kCountMagic | ((nonce & 0xFFFFu) << 8)) ? word & 0xFFu : 0;
}

// The signal page's words (offsets from the store's start), each on a line of its own.
struct Signal {
    static constexpr uint32_t line = 64;
    // The spread, a core with foreign rows: the turns of every foreign row's input that are whole in this store, a
    // count_word that the core's mover hart stores once the turns' reads are acknowledged.
    static constexpr uint32_t foreign_in = 5 * line;
    // And the foreign rows whose output tiles each NEO has packed into this store, over the spread groups so far:
    // a doubleword of one field a NEO (packed_at, packed_field), which the NEO's pack thread stores, a row at a
    // time, once the packer is idle.
    static constexpr uint32_t packed = 6 * line;
    // The tile chain (conv2d_lanes_compute.cpp): a row that a NEO's packer writes between the packs of two passes,
    // only to learn that the pack before it has ended. Nothing reads it.
    static constexpr uint32_t pack_end = 7 * line;
};

// The spread: a NEO's count of the foreign rows it has packed, of the call `nonce`, as its field of the doubleword at
// Signal::packed: the count under the nonce's low bits, so that a field an earlier call left there counts none. The
// fields are one doubleword so that one load gives the mover every NEO's count. The count goes on from one spread
// group to the next: a row of group u counts on top of u times the core's foreign rows, and a core has foreign_rows
// of them at most (whole rows, or one half row: the host's deal, which its program factory checks core by core).
constexpr uint32_t packed_field_bytes = 2;
constexpr uint32_t packed_count_bits = 4;
constexpr uint32_t packed_count_mask = (1u << packed_count_bits) - 1;
constexpr uint32_t packed_field_mask = (1u << (8 * packed_field_bytes)) - 1;
static_assert(
    !spread || (neos * packed_field_bytes <= sizeof(uint64_t) && spread_groups * foreign_rows <= packed_count_mask),
    "a doubleword of the NEOs' fields, a field's low bits its count of every spread group's rows");
constexpr uint32_t packed_field(uint32_t nonce, uint32_t count) {
    return ((nonce << packed_count_bits) | count) & packed_field_mask;
}
constexpr uint32_t packed_at(uint32_t neo) { return Signal::packed + neo * packed_field_bytes; }
// The doubleword with `field` in every NEO's field.
constexpr uint64_t packed_fields(uint32_t field) {
    uint64_t fields = 0;
    for (uint32_t neo = 0; neo < neos; ++neo) {
        fields |= static_cast<uint64_t>(field) << (8 * packed_field_bytes * neo);
    }
    return fields;
}
// Whether every NEO has packed `rows` (1 .. packed_count_mask) foreign rows of the call `nonce` or more, by the
// doubleword of their fields. With the call's nonce taken off, a field of this call is its count alone; a count of
// `rows` or more then carries into the bit above the count when what `rows` lacks of that bit is added to it.
constexpr bool all_packed(uint32_t nonce, uint64_t fields, uint32_t rows) {
    const uint64_t counts = fields ^ packed_fields(packed_field(nonce, 0));
    const uint64_t carry = packed_fields(packed_count_mask + 1);
    return (counts & ~packed_fields(packed_count_mask)) == 0 &&
           ((counts + packed_fields(packed_count_mask + 1 - rows)) & carry) == carry;
}
static_assert(
    all_packed(5, packed_fields(packed_field(5, 2)), 2) && !all_packed(5, packed_fields(packed_field(5, 2)), 3) &&
        !all_packed(5, packed_fields(packed_field(5, 2)) ^ packed_field(0, 3), 2) &&
        !all_packed(5, packed_fields(packed_field(4, 2)), 1),
    "every NEO's count of this call counts, and no field of another call");

// The address in this core's L1 of the shard that a LocalTensorAccessor names.
using conv2d_l1::l1_address;

}  // namespace lanes

#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "risc_common.h"

namespace lanes {

// A NEO thread's load of a word that another writer stores, and the wait for a value of it.
using conv2d_l1::fresh_word;
using conv2d_l1::wait_word;

// Holds the thread until the count of the call `nonce` at `addr` is `need` at least, and gives that count.
ALWI uint32_t wait_count(uint32_t addr, uint32_t nonce, uint32_t need) {
    for (;;) {
        const uint32_t count = count_of(nonce, fresh_word(addr));
        if (count >= need) {
            return count;
        }
    }
}

}  // namespace lanes
#endif

#ifndef COMPILE_FOR_TRISC
#include "api/dataflow/dataflow_api.h"

namespace lanes {

// A data-movement hart's view of a word of L1 that another hart or the NoC writes: through the uncached alias.
inline volatile uint32_t* shared_word(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(MEM_L1_UNCACHED_BASE + l1_addr));
}
// ... and of a doubleword of fields that other harts store.
inline volatile uint64_t* shared_doubleword(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint64_t*>(static_cast<uintptr_t>(MEM_L1_UNCACHED_BASE + l1_addr));
}

// Stores `value` in the word of L1 at `l1_addr` for a NoC write of this hart to send: the write takes the line out of
// L1, and nothing orders a hart's store before its own NoC command but the fence that noc_semaphore_set puts behind
// the store. A word that only the core's other harts and threads read needs none (shared_word).
inline void store_to_send(uint32_t l1_addr, uint32_t value) { noc_semaphore_set(shared_word(l1_addr), value); }

// The requests of transaction id `trid` that this core's NIU has not seen acknowledged yet.
// Runtime direct: no kernel API returns the count (Noc::is_read_trid_flushed only says whether it is zero).
inline uint32_t outstanding(uint32_t trid) {
    return static_cast<uint32_t>(__builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(trid));
}

// Gives this hart's reads the transaction id `trid` (kept by the command buffer until the kernel ends).
inline void read_trid(uint32_t trid) { ncrisc_noc_set_transaction_id(noc_index, read_cmd_buf, trid); }

// THE TRANSACTION IDS. An id's count of unacknowledged requests is a core's, so the harts of a core carry different
// ids, and the runtime leaves a kernel the ids 1 to USER_TXN_ID_MAX. A stream's reader carries kReadTrid0 and
// kReadTrid1, a bank each. Its senders carry kSendTrid0 and the ids behind it, kSendTrids of them at most (the host
// numbers a core's senders, `send_trid`: its one sender, or the one sender and its forwarder; the sender of a core
// that passes a column's stream on carries kSendTrid0 too). A hart that may run beside a stream's harts takes
// none of these.
constexpr uint32_t kReadTrid0 = 1, kReadTrid1 = 4;
constexpr uint32_t kSendTrid0 = 2, kSendTrids = 2;
constexpr bool is_send_trid(uint32_t trid) { return trid >= kSendTrid0 && trid < kSendTrid0 + kSendTrids; }
constexpr bool is_stream_trid(uint32_t trid) { return trid == kReadTrid0 || trid == kReadTrid1 || is_send_trid(trid); }
// Whether the `count` ids from `first` on are a kernel's to take on a core that may also inject a stream.
constexpr bool free_trids(uint32_t first, uint32_t count) {
    for (uint32_t trid = first; trid < first + count; ++trid) {
        if (trid == 0 || trid > USER_TXN_ID_MAX || is_stream_trid(trid)) {
            return false;
        }
    }
    return true;
}
static_assert(
    kReadTrid0 != 0 && kReadTrid1 != 0 && kReadTrid0 != kReadTrid1 && !is_send_trid(kReadTrid0) &&
        !is_send_trid(kReadTrid1) && kSendTrid0 != 0 && kReadTrid0 <= USER_TXN_ID_MAX &&
        kReadTrid1 <= USER_TXN_ID_MAX && kSendTrid0 + kSendTrids - 1 <= USER_TXN_ID_MAX,
    "a stream's transaction ids are a kernel's own, each another");

// One read of `bytes` from the NoC address `src` into this core's L1 at `dst`.
// Runtime direct: Noc::async_read with a transaction id sets the id and polls its count at every read.
inline void read(uint64_t src, uint32_t dst, uint32_t bytes) {
    ncrisc_noc_fast_read<noc_mode>(noc_index, read_cmd_buf, src, dst, bytes);
}

// `more` more reads like the hart's last one, of as many bytes from the same NoC endpoint: read i (1 .. more) from
// `src_of(i)` there into `dst_of(i)` here. Only the two places are written for each; the read buffer keeps the rest
// of the last read.
// Runtime direct: no kernel API issues a read that keeps the command buffer's endpoint, length and channels.
template <typename SrcOf, typename DstOf>
inline void read_more(uint32_t more, [[maybe_unused]] uint32_t bytes, SrcOf&& src_of, DstOf&& dst_of) {
#if defined(NOC_API_V1) || defined(NOC_API_V3)
    for (uint32_t i = 1; i <= more; ++i) {
        read(src_of(i), dst_of(i), bytes);
    }
#else
    for (uint32_t i = 1; i <= more; ++i) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf,
            TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8,
            static_cast<uint32_t>(src_of(i)));
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, dst_of(i));
        __builtin_riscv_ttrocc_cmdbuf_issue_trans(read_cmd_buf);
    }
    noc_reads_num_issued[noc_index] += more;  // (a read of at most a packet each, as the full call counts it)
#endif
}

// The NoC coordinates a kernel gets as one argument: x << 16 | y.
inline uint64_t noc_address(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 16, xy & 0xffff, l1_addr, noc_index);
}

}  // namespace lanes
#endif
