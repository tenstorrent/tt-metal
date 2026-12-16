// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The reduce-scatter (down + reduce-scatter) on a fabric port core: its args (ReduceScatterArgs), the stager's half
// (reduce_scatter_gather: the matmul cores' sub-blocks into the staging buffer) and the sender's half
// (reduce_scatter_send: the staging buffer into the downstream chip's zones over the fabric).
#pragma once

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
// (no public device-side fabric API: the packet header's command types)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/x_gather.hpp"
// (the unit / core / router-done words' fields and kMaxPortCores, shared with the host - head_gather_program.cpp)
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"

// A unit sends one block from the producers selected by the host.
struct ReduceScatterUnit {
    uint32_t word;
    uint32_t range;
    uint32_t entry() const { return moe_head_reduce_scatter_words::kUnitEntry.get(word); }
    uint32_t block() const { return moe_head_reduce_scatter_words::kUnitBlock.get(word); }
    bool sends_half(uint32_t half) const { return moe_head_reduce_scatter_words::kUnitMask.get(word) & (1u << half); }
    // the cores hand the unit over pass by pass (reduce_scatter_passes pieces a core), else each core whole
    bool in_pieces() const { return moe_head_reduce_scatter_words::kUnitPieces.get(word); }
    // The final chunk streams each pass as soon as it is ready. Earlier chunks go out after the
    // next X gather. Wait for all their handoffs and send each core's contiguous tiles together.
    uint32_t send_passes(uint32_t chunk) const {
        return in_pieces() && chunk + 1 == x_gather_num_live_chunks ? reduce_scatter_passes : 1;
    }
};

// A matmul core that sends at least one block on this port
struct ReduceScatterCore {
    uint32_t word;    // NoC coordinates, half, matmul core index and pass width
    uint32_t counts;  // its tiles of each block (tiles_of_block)
    uint32_t noc_x() const { return moe_head_reduce_scatter_words::kCoreNocX.get(word); }
    uint32_t noc_y() const { return moe_head_reduce_scatter_words::kCoreNocY.get(word); }
    uint32_t half() const { return moe_head_reduce_scatter_words::kCoreHalf.get(word); }
    uint32_t index() const { return moe_head_reduce_scatter_words::kCoreIndex.get(word); }
    // Zero keeps the whole producer together on the final pass.
    uint32_t pass_columns() const { return moe_head_reduce_scatter_words::kCorePassColumns.get(word); }
    bool sends_on_pass(uint32_t pass, uint32_t passes) const { return pass + 1 == passes || pass_columns() != 0; }
};

// A fabric port's reduce-scatter block, the same in the stager's and the sender's args (head_gather_program.cpp
// ChipProgram::reduce_scatter_block): num_units, num_units x (unit word, producer range), num_cores, num_cores x (core
// word, counts word), the chip's entry order [tp_size], then the 11 words from final_block_address on. Read once in
// kernel_main (read_reduce_scatter_args).
struct ReduceScatterArgs {
    uint32_t num_units;
    volatile tt_l1_ptr uint32_t* units;  // in place: num_units x (word, producer range)
    uint32_t num_cores;
    volatile tt_l1_ptr uint32_t* cores;        // in place: num_cores x (word, counts)
    volatile tt_l1_ptr uint32_t* entry_order;  // in place: the chip's entries [tp_size]
    uint32_t final_block_address;              // "finb": a matmul core's final sub-blocks (compact, in entry order)
    uint32_t mailbox_address;                  // my hand-off words: x_gather_handoff_bytes apart, by matmul core index
    uint32_t zone_address;                     // the downstream chip's zones of this direction ("arrf" / "arrb")
    uint32_t arrival_counter_address;          // a downstream core's arrival counter of this direction
    uint32_t final_free_address;               // a matmul core's FINB-free word
    uint32_t zone_credit_address;              // my zone-credit word (the peer port's credits: chunk m may go)
    uint32_t zone_free_address;                // my zone-free word (my chip's cores read a chunk's zones)
    uint32_t zone_free_signals_per_chunk;      // its signals a chunk
    uint32_t zone_credits_expected;            // the credits a call expects (every chunk live; 0: none)
    uint32_t router_done_address;              // my "router done" word (0: no router buffers over the zones)
    // the matmul cores counting on it | it gates chunk 0's zone credit << 16 | it gates the latent's "started" << 17
    uint32_t router_done_word;

    ReduceScatterUnit unit(uint32_t i) const { return {units[2 * i], units[2 * i + 1]}; }
    ReduceScatterCore core(uint32_t i) const { return {cores[2 * i], cores[2 * i + 1]}; }
    uint32_t router_done_count() const { return moe_head_reduce_scatter_words::kRouterDoneCount.get(router_done_word); }
    bool router_done_gates_zone() const {
        return moe_head_reduce_scatter_words::kRouterDoneGatesZone.get(router_done_word);
    }
    bool router_done_gates_latent() const {
        return moe_head_reduce_scatter_words::kRouterDoneGatesLatent.get(router_done_word);
    }
};
// (kernel_main) the block at arg `arg_index`, which it leaves past the block
FORCE_INLINE ReduceScatterArgs read_reduce_scatter_args(uint32_t& arg_index) {
    ReduceScatterArgs args;
    args.num_units = moe_block_args::arg(arg_index);
    args.units = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + 2 * args.num_units;
    args.num_cores = moe_block_args::arg(arg_index);
    args.cores = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + 2 * args.num_cores;
    args.entry_order = moe_block_args::arg_pointer(arg_index);
    arg_index += tp_size;
    args.final_block_address = moe_block_args::arg(arg_index++);
    args.mailbox_address = moe_block_args::arg(arg_index++);
    args.zone_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_address = moe_block_args::arg(arg_index++);
    args.final_free_address = moe_block_args::arg(arg_index++);
    args.zone_credit_address = moe_block_args::arg(arg_index++);
    args.zone_free_address = moe_block_args::arg(arg_index++);
    args.zone_free_signals_per_chunk = moe_block_args::arg(arg_index++);
    args.zone_credits_expected = moe_block_args::arg(arg_index++);
    args.router_done_address = moe_block_args::arg(arg_index++);
    args.router_done_word = moe_block_args::arg(arg_index++);
    return args;
}

// (pieces) pass `pass`'s piece of a core's sub-block of `tiles` tiles: the column's widths are
// split_even(pass_columns, reduce_scatter_passes); the piece's rows x its width, at rows x (the earlier passes' widths)
// in its pass-major sub-block
struct ReduceScatterPiece {
    uint32_t offset, tiles;
};
FORCE_INLINE ReduceScatterPiece reduce_scatter_piece(uint32_t pass, uint32_t pass_columns, uint32_t tiles) {
    const uint32_t rows = tiles / pass_columns, base_width = pass_columns / reduce_scatter_passes,
                   remainder = pass_columns % reduce_scatter_passes;
    return {
        rows * (pass * base_width + (pass < remainder ? pass : remainder)),
        rows * (base_width + (pass < remainder ? 1 : 0))};
}

// Both RISCs must visit exactly the same pieces in the same order. A
// row-scattered block can have empty producers inside its range.
template <typename Visit>
FORCE_INLINE void for_each_reduce_scatter_piece(
    const ReduceScatterArgs& args, ReduceScatterUnit unit, uint32_t passes, Visit&& visit) {
    namespace words = moe_head_reduce_scatter_words;
    const uint32_t begin = words::kRangeBegin.get(unit.range);
    const uint32_t end = words::kRangeEnd.get(unit.range);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        for (uint32_t i = begin; i < end; ++i) {
            const ReduceScatterCore core = args.core(i);
            const uint32_t tiles = tiles_of_block(core.counts, unit.block());
            if (!tiles || !core.sends_on_pass(pass, passes)) {
                continue;
            }
            const ReduceScatterPiece piece = passes > 1 && core.pass_columns()
                                                 ? reduce_scatter_piece(pass, core.pass_columns(), tiles)
                                                 : ReduceScatterPiece{0, tiles};
            visit(i, core, piece, pass + 1 == passes);
        }
    }
}

// (the stager) gather my units of chunk `chunk`: per unit, per core of my link in the unit's halves holding tiles of
// its block: wait its hand-off on my mailbox word of it, NoC-read its bf16 sub-block from its FINB (compact in the
// chip's entry order) in packets of tiles_per_packet tiles into the staging buffer. Flush each unit before
// moving to the next destination. The mailbox targets count up over the chunks
// (handoffs_seen, a word a core: the caller's). After chunk m (not the last live one) +1 on the FINB-free word of every
// core read - its FINB is free for chunk m + 1; after the last the mailbox words re-armed.
FORCE_INLINE void reduce_scatter_gather(
    const ReduceScatterArgs& args, uint32_t& packets_pushed, uint32_t chunk, uint32_t* handoffs_seen) {
    // A link can have a route but no producers. Its peer never returns a zone credit.
    if (args.num_cores == 0) {
        return;
    }
    if (chunk == 0) {
        for (uint32_t i = 0; i < args.num_cores; ++i) {
            handoffs_seen[i] = 0;
        }
    }
    PacketStager stager{packets_pushed};
    for (uint32_t unit_index = 0; unit_index < args.num_units; ++unit_index) {
        const ReduceScatterUnit unit = args.unit(unit_index);
        const uint32_t block = unit.block();
        const uint32_t passes = unit.send_passes(chunk);
        const uint32_t signals = unit.in_pieces() && passes == 1 ? reduce_scatter_passes : 1;
        for_each_reduce_scatter_piece(
            args, unit, passes, [&](uint32_t core_index, ReduceScatterCore core, ReduceScatterPiece piece, bool) {
                uint32_t final_block_offset = piece.offset;
                for (uint32_t entry = 0; entry < unit.entry(); ++entry) {
                    final_block_offset += tiles_of_block(core.counts, args.entry_order[entry]);
                }
                volatile tt_l1_ptr uint32_t* mailbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    args.mailbox_address + x_gather_handoff_bytes * core.index());
                // A whole-block producer posts once even when its peers stream.
                handoffs_seen[core_index] += core.pass_columns() ? signals : 1;
                const uint32_t target = handoffs_seen[core_index];
                stager.wait_for_handoff(mailbox, target);
                const uint64_t source_noc_address = get_noc_addr(
                    core.noc_x(),
                    core.noc_y(),
                    args.final_block_address + final_block_offset * moe_block_tiles::kBf16TileBytes);
                const bool live = x_gather_block_real(chunk, core.index(), block);  // (padding rows only: not read)
                stager.stage(source_noc_address, piece.tiles, live);
            });
        stager.flush();
    }
    if (chunk + 1 < x_gather_num_live_chunks) {  // (every read of the chunk landed - each unit ends in a flush)
        for (uint32_t i = 0; i < args.num_cores; ++i) {
            const ReduceScatterCore core = args.core(i);
            noc_semaphore_inc(get_noc_addr(core.noc_x(), core.noc_y(), args.final_free_address), 1);
        }
        noc_async_atomic_barrier();
        return;
    }
    for (uint32_t i = 0; i < args.num_cores; ++i) {  // (re-arm: every hand-off of the call was waited for)
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            args.mailbox_address + x_gather_handoff_bytes * args.core(i).index()) = 0;
    }
}

// Each destination core receives one ordered stream per direction. Pack its blocks in send order,
// skipping blocks that belong to the other half. Each fused increment adds ready tiles to the arrival
// counter. Pops the staging buffer at the stager's batch boundaries (packets_popped). Chunk m goes into the zones once
// the downstream's cores read chunk m - 1's (the peer port's credits on my zone-credit word); with the router's buffers
// over the zones chunk 0 too, once its router phase is over: credits m + 1. poll_interleaved_sends: the logits /
// routing sends that go between my packets.
template <typename Connection, typename Header, typename Poll>
FORCE_INLINE void reduce_scatter_send(
    const ReduceScatterArgs& args,
    Connection& connection,
    Header* packet_headers,
    Poll&& poll_interleaved_sends,
    uint32_t& packets_popped,
    uint32_t chunk) {
    using PacketHeader = std::remove_cv_t<std::remove_pointer_t<Header>>;
    // A link can have a route but no producers. Its peer never returns a zone credit.
    if (args.num_cores == 0) {
        return;
    }
    const uint32_t credits_before_chunk_0 = args.router_done_gates_zone() ? 1 : 0;
    if (chunk + credits_before_chunk_0 > 0) {
        volatile tt_l1_ptr uint32_t* zone_credits =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.zone_credit_address);
        while (*zone_credits < chunk + credits_before_chunk_0) {
            invalidate_l1_cache();
            poll_interleaved_sends();
        }
    }
    uint32_t batch_packets = 0, batch_capacity = packets_per_group - packets_popped % packets_per_group,
             next_header = 0;
    auto pop_batch = [&]() {
        noc_async_writes_flushed();
        cb_pop_front(staging_cb, batch_packets * tiles_per_packet);
        packets_popped += batch_packets;
        batch_packets = 0;
        batch_capacity = packets_per_group - packets_popped % packets_per_group;
    };
    for (uint32_t unit_index = 0; unit_index < args.num_units; ++unit_index) {
        const ReduceScatterUnit unit = args.unit(unit_index);
        const uint32_t block = unit.block();
        const uint32_t passes = unit.send_passes(chunk);
        for_each_reduce_scatter_piece(
            args,
            unit,
            passes,
            [&](uint32_t producer, ReduceScatterCore core, ReduceScatterPiece piece, bool last_piece) {
                const uint32_t half = core.half(), tiles = piece.tiles;
                const uint32_t noc_x = core.noc_x(), noc_y = core.noc_y();
                uint32_t zone_offset = 0;
                for (uint32_t previous = 0; previous < unit_index; ++previous) {
                    const auto earlier = args.unit(previous);
                    if (earlier.sends_half(half)) {
                        zone_offset += tiles_of_block(core.counts, earlier.block());
                    }
                }
                const uint32_t destination_address =
                    args.zone_address + (zone_offset + piece.offset) * moe_block_tiles::kBf16TileBytes;
                const uint64_t arrival_counter_noc_address = get_noc_addr(noc_x, noc_y, args.arrival_counter_address);
                const bool live = x_gather_block_real(chunk, core.index(), block);  // (padding rows only: no payload)
                // Overlap the last reduction with the remaining packets on this port. Signal once
                // the first DEST window is ready. Signalling every packet stalls the fabric.
                const bool tail = chunk + 1 == x_gather_num_live_chunks && unit_index + 1 == args.num_units &&
                                  producer + 1 == moe_head_reduce_scatter_words::kRangeEnd.get(unit.range);
                constexpr uint32_t window = get_named_compile_time_arg_val(moe_head_named_args::kSharedExpertDestTiles);
                constexpr uint32_t prefix = (window + tiles_per_packet - 1) / tiles_per_packet * tiles_per_packet;
                const uint32_t early_tiles = live && tail && passes == 1 && tiles > prefix ? prefix : 0;
                for (uint32_t first_tile = 0; first_tile < tiles; first_tile += tiles_per_packet) {
                    const uint32_t source_address = wait_for_staged_packet(batch_packets, poll_interleaved_sends);
                    const uint32_t packet_tiles =
                        tiles - first_tile < tiles_per_packet ? tiles - first_tile : tiles_per_packet;
                    const bool last_packet = last_piece && first_tile + packet_tiles == tiles;
                    const uint32_t ready = last_packet ? piece.offset + tiles - early_tiles
                                                       : (first_tile + packet_tiles == early_tiles ? early_tiles : 0);
                    if (live) {
                        const uint64_t destination_noc_address = get_noc_addr(
                            noc_x, noc_y, destination_address + first_tile * moe_block_tiles::kBf16TileBytes);
                        Header header = packet_headers[next_header];
                        next_header = next_header + 1 == packets_per_group ? 0 : next_header + 1;
                        if (ready) {
                            header->to_noc_fused_unicast_write_atomic_inc(
                                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                    destination_noc_address, arrival_counter_noc_address, ready, true},
                                packet_tiles * moe_block_tiles::kBf16TileBytes);
                        } else {
                            header->to_noc_unicast_write(
                                tt::tt_fabric::NocUnicastCommandHeader{destination_noc_address},
                                packet_tiles * moe_block_tiles::kBf16TileBytes);
                        }
                        connection.wait_for_empty_write_slot();
                        connection.send_current_slot_non_blocking(
                            source_address,
                            packet_tiles * moe_block_tiles::kBf16TileBytes,
                            reinterpret_cast<uint32_t>(header));
                    } else if (ready) {  // (only the arrival count)
                        packet_headers[packets_per_group]->to_noc_unicast_atomic_inc(
                            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{arrival_counter_noc_address, ready, true});
                        connection.wait_for_empty_write_slot();
                        connection.send_payload_flush_blocking_from_address(
                            reinterpret_cast<uint32_t>(packet_headers[packets_per_group]), sizeof(PacketHeader));
                    }
                    if (++batch_packets == batch_capacity) {
                        pop_batch();
                    }
                }
            });
        if (batch_packets > 0) {
            pop_batch();
        }
    }
}
