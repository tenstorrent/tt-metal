// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Per-core runtime arguments of one operand strip.
struct R16StripArgs {
    uint32_t tensor_addr;
    uint32_t first_tile;  // first row tile (A) or column tile (B) of this core's region
    uint32_t is_sender;
    uint32_t source_is_local;  // sender only: tensor_addr is this core's L1 copy of the strip, in strip order
    uint32_t num_dests;        // other cores of the multicast rectangle
    uint32_t x_start, y_start, x_end, y_end;

    static constexpr uint32_t COUNT = 9;

    explicit R16StripArgs(uint32_t first_arg) :
        tensor_addr(get_arg_val<uint32_t>(first_arg)),
        first_tile(get_arg_val<uint32_t>(first_arg + 1)),
        is_sender(get_arg_val<uint32_t>(first_arg + 2)),
        source_is_local(get_arg_val<uint32_t>(first_arg + 3)),
        num_dests(get_arg_val<uint32_t>(first_arg + 4)),
        x_start(get_arg_val<uint32_t>(first_arg + 5)),
        y_start(get_arg_val<uint32_t>(first_arg + 6)),
        x_end(get_arg_val<uint32_t>(first_arg + 7)),
        y_end(get_arg_val<uint32_t>(first_arg + 8)) {}
};

// A strip is delivered as chunks; a chunk is `pieces` runs of `tiles_per_piece` contiguous tiles.
struct R16StripShape {
    uint32_t cb;
    uint32_t num_chunks;
    uint32_t pieces;
    uint32_t tiles_per_piece;
    uint32_t semaphore_id;
};

// Delivers this core's strip, in the order the compute kernel consumes it.
//
// A receiving core's CB holds the whole strip in tensor order, so chunks land at fixed addresses
// and no receiver ever back-pressures. CB pages are pushed per chunk only to tell compute how
// much has arrived.
//
// Cores that share a strip form a rectangle with one sender. The sender multicasts each chunk
// into the same CB address on the other cores, then multicasts the chunk count to their
// semaphore. The count is an ordinary write issued through the same command buffer as the data:
// one command buffer sends its packets strictly in order, so a core sees the count only after
// the data has landed. A count sent with noc_semaphore_set_multicast uses another command
// buffer and can land while the chunk's last packet is still arriving.
//
// A sender that owns the strip (source_is_local) sends straight from the tensor and computes
// from it in place: all its pages count as arrived from the start. Otherwise it first reads each
// chunk from the tensor into its own CB.
//
// A multicast reserves its whole route before any data leaves, which costs about as long as
// sending one full packet. Packets and counts are therefore linked into one transaction, so the
// route is reserved once: per strip when the sender owns the data, per chunk when it has to read
// each chunk first (an open transaction blocks the reads, which use another virtual channel).
//
// piece_offset(chunk, piece) -> tile offset of the piece within the strip
// page_of(chunk, piece, tile) -> tensor page of that tile
template <typename AccessorArgs, typename PieceOffset, typename PageOf>
inline void r16_move_strip(
    const AccessorArgs& accessor_args,
    const R16StripArgs& args,
    const R16StripShape& shape,
    PieceOffset piece_offset,
    PageOf page_of) {
    const uint32_t tile_bytes = get_tile_size(shape.cb);
    const uint32_t piece_bytes = shape.tiles_per_piece * tile_bytes;
    const uint32_t tiles_per_chunk = shape.pieces * shape.tiles_per_piece;
    // Nothing has been pushed yet, so the write pointer is the strip origin.
    const uint32_t strip_addr = get_write_ptr(shape.cb);
    volatile tt_l1_ptr uint32_t* sem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(shape.semaphore_id));

    if (!args.is_sender) {
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            noc_semaphore_wait_min(sem, chunk + 1);
            cb_push_back(shape.cb, tiles_per_chunk);
        }
        return;
    }

    auto mcast_addr = [&](uint32_t l1_addr) {
        return get_noc_multicast_addr(args.x_start, args.y_start, args.x_end, args.y_end, l1_addr);
    };
    const uint32_t sem_addr = reinterpret_cast<uint32_t>(sem);
    // The count is sent from this core's own semaphore word: a NoC source has to be in L1, and
    // a sender never waits on its own semaphore. The NoC reads the word when the packet leaves,
    // after the call returns. The word is next rewritten only after a later data packet has been
    // issued, and issuing waits for the command buffer, so for the count packet to leave.
    auto send_count = [&](uint32_t chunk, bool linked) {
        noc_semaphore_set(sem, chunk + 1);
        noc_async_write_multicast(sem_addr, mcast_addr(sem_addr), sizeof(uint32_t), args.num_dests, linked);
    };

    if (args.source_is_local) {
        auto send_piece = [&](uint32_t chunk, uint32_t p) {
            const uint32_t offset = piece_offset(chunk, p) * tile_bytes;
            noc_async_write_multicast(
                args.tensor_addr + offset, mcast_addr(strip_addr + offset), piece_bytes, args.num_dests, true);
        };
        // The first packet leaves before anything else is done: every other core of the rectangle
        // waits for the first chunk, and their wait is what the whole operation starts with.
        if (args.num_dests) {
            send_piece(0, 0);
        }
        cb_push_back(shape.cb, shape.num_chunks * tiles_per_chunk);
        if (args.num_dests) {
            for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
                for (uint32_t p = chunk == 0 ? 1 : 0; p < shape.pieces; ++p) {
                    send_piece(chunk, p);
                }
                send_count(chunk, chunk + 1 < shape.num_chunks);
            }
        }
    } else {
        const auto tensor = TensorAccessor(accessor_args, args.tensor_addr);
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            for (uint32_t p = 0; p < shape.pieces; ++p) {
                const uint32_t l1_addr = strip_addr + piece_offset(chunk, p) * tile_bytes;
                for (uint32_t t = 0; t < shape.tiles_per_piece; ++t) {
                    noc_async_read(tensor.get_noc_addr(page_of(chunk, p, t)), l1_addr + t * tile_bytes, tile_bytes);
                }
            }
            noc_async_read_barrier();
            if (args.num_dests) {
                for (uint32_t p = 0; p < shape.pieces; ++p) {
                    const uint32_t l1_addr = strip_addr + piece_offset(chunk, p) * tile_bytes;
                    noc_async_write_multicast(l1_addr, mcast_addr(l1_addr), piece_bytes, args.num_dests, true);
                }
                send_count(chunk, false);
            }
            cb_push_back(shape.cb, tiles_per_chunk);
        }
    }
    noc_async_write_barrier();
}

// Relay mode, for regions much wider than tall: the B strip is several times the A strip and one
// multicast stream per NoC is all a core can take in (a second one on the same NoC would meet
// the first at every core, on the only multicast virtual channel kernels have).
//   - B travels as two halves, each multicast down the column by its own sender on its own NoC.
//   - A, the small strip, is passed core to core along the row by unicast writes, which use
//     another virtual channel class and interleave with the multicast at each core.

// One half of a strip that is multicast in two halves. The sender is part of its own rectangle
// (loopback), so every core ends up with the whole strip in its CB, in strip order.
// A chunk counts as arrived when both halves have delivered it.
//
// dest_offset(chunk, piece)   -> tile offset of the piece within the strip
// source_offset(chunk, piece) -> tile offset of the piece within the sender's shard
template <typename DestOffset, typename SourceOffset>
inline void r16_move_split_strip(
    const R16StripArgs& args,
    const R16StripShape& shape,
    uint32_t half,
    uint32_t other_semaphore_id,
    uint32_t staging_semaphore_id,
    DestOffset dest_offset,
    SourceOffset source_offset) {
    const uint32_t tile_bytes = get_tile_size(shape.cb);
    const uint32_t piece_bytes = shape.tiles_per_piece * tile_bytes;
    const uint32_t tiles_per_chunk = 2 * shape.pieces * shape.tiles_per_piece;
    const uint32_t strip_addr = get_write_ptr(shape.cb);
    volatile tt_l1_ptr uint32_t* counts[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(shape.semaphore_id)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(other_semaphore_id)),
    };

    uint32_t pushed = 0;
    auto push_arrived = [&](bool wait) {
        while (pushed < shape.num_chunks) {
            if (wait) {
                noc_semaphore_wait_min(counts[0], pushed + 1);
                noc_semaphore_wait_min(counts[1], pushed + 1);
            } else if (*counts[0] <= pushed || *counts[1] <= pushed) {
                return;
            }
            cb_push_back(shape.cb, tiles_per_chunk);
            ++pushed;
        }
    };

    if (args.is_sender) {
        auto mcast_addr = [&](uint32_t l1_addr) {
            return get_noc_multicast_addr(args.x_start, args.y_start, args.x_end, args.y_end, l1_addr);
        };
        // The count's source must be in L1 and must not be the word it lands in on this core.
        volatile tt_l1_ptr uint32_t* staging =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(staging_semaphore_id));
        const uint32_t count_addr = reinterpret_cast<uint32_t>(counts[half]);
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            for (uint32_t p = 0; p < shape.pieces; ++p) {
                noc_async_write_multicast_loopback_src(
                    args.tensor_addr + source_offset(chunk, p) * tile_bytes,
                    mcast_addr(strip_addr + dest_offset(chunk, p) * tile_bytes),
                    piece_bytes,
                    args.num_dests,
                    true);
            }
            // Bookkeeping goes here, while the data is on its way: the count has to wait for it anyway.
            push_arrived(false);
            noc_semaphore_set(staging, chunk + 1);
            noc_async_write_multicast_loopback_src(
                reinterpret_cast<uint32_t>(staging),
                mcast_addr(count_addr),
                sizeof(uint32_t),
                args.num_dests,
                chunk + 1 < shape.num_chunks);
        }
    }
    push_arrived(true);
    noc_async_write_barrier();
}

// A strip passed along a chain of cores. The first core owns the strip and computes from it in
// place; every other core receives a chunk, passes it on, then hands it to compute.
// In args, is_sender says there is a next core and x_start, y_start are its NoC coordinates.
//
// A hop costs the time to resend a chunk, so the calls are kept short: one destination and one
// packet size are set up once, and the count goes out as an inline write, which carries its
// value in the command and needs no source word. Requests of one NIU on one virtual channel
// leave in the order they were issued, so the count still follows its data.
template <typename PieceOffset>
inline void r16_chain_strip(const R16StripArgs& args, const R16StripShape& shape, PieceOffset piece_offset) {
    const uint32_t tile_bytes = get_tile_size(shape.cb);
    const uint32_t piece_bytes = shape.tiles_per_piece * tile_bytes;
    const uint32_t tiles_per_chunk = shape.pieces * shape.tiles_per_piece;
    const uint32_t strip_addr = get_write_ptr(shape.cb);
    volatile tt_l1_ptr uint32_t* count =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(shape.semaphore_id));

    if (args.is_sender) {
        const uint64_t next_core = get_noc_addr(args.x_start, args.y_start, 0);
        noc_async_write_one_packet_set_state(next_core, piece_bytes);
        noc_inline_dw_write_set_state(next_core | reinterpret_cast<uint32_t>(count));
    }
    auto pass_on_data = [&](uint32_t chunk, uint32_t source_addr) {
        for (uint32_t p = 0; p < shape.pieces; ++p) {
            const uint32_t offset = piece_offset(chunk, p) * tile_bytes;
            noc_async_write_one_packet_with_state(source_addr + offset, strip_addr + offset);
        }
    };
    auto pass_on_count = [&](uint32_t chunk) {
        // Template arguments: keep the address, count the request, not posted, new value.
        noc_inline_dw_write_with_state<false, true, false, false, true>(chunk + 1);
    };

    if (args.source_is_local) {
        cb_push_back(shape.cb, shape.num_chunks * tiles_per_chunk);
        for (uint32_t chunk = 0; args.is_sender && chunk < shape.num_chunks; ++chunk) {
            pass_on_data(chunk, args.tensor_addr);
            pass_on_count(chunk);
        }
    } else {
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            noc_semaphore_wait_min(count, chunk + 1);
            // Pass on first: the cores further along the chain are the last to start. This core's
            // own bookkeeping fits in while the data is on its way.
            if (args.is_sender) {
                pass_on_data(chunk, strip_addr);
            }
            cb_push_back(shape.cb, tiles_per_chunk);
            if (args.is_sender) {
                pass_on_count(chunk);
            }
        }
    }
    noc_async_write_barrier();
}
