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

// The A strip, [row tile 0..2R-1][k tile], and its chunks: chunk_kt k tiles of one row block
// (2 * g_dim row tiles), one piece per row tile.
struct R16AStrip {
    uint32_t kt_dim;
    uint32_t row_blocks;
    uint32_t g_dim;
    uint32_t chunk_kt;

    constexpr uint32_t rows_per_block() const { return 2 * g_dim; }
    constexpr uint32_t chunks_per_block() const { return kt_dim / chunk_kt; }
    constexpr R16StripShape shape(uint32_t cb, uint32_t semaphore_id) const {
        return {cb, row_blocks * chunks_per_block(), rows_per_block(), chunk_kt, semaphore_id};
    }
    // The chunk that is delivered as number `chunk`: A strips go out in layout order.
    constexpr uint32_t chunk_at(uint32_t chunk, uint32_t /*first_col_block*/) const { return chunk; }
    constexpr uint32_t piece_offset(uint32_t chunk, uint32_t piece) const {
        const uint32_t row = rows_per_block() * (chunk / chunks_per_block()) + piece;
        return row * kt_dim + (chunk % chunks_per_block()) * chunk_kt;
    }
    // A is M x K, so its tile rows are kt_dim pages long, like the strip's.
    // first_tile: first row tile of the region.
    constexpr uint32_t page_of(uint32_t first_tile, uint32_t chunk, uint32_t piece, uint32_t t) const {
        return first_tile * kt_dim + piece_offset(chunk, piece) + t;
    }
};

// The B strip, [k tile][column tile 0..2C-1], and its chunks: chunk_kt k tiles of one column
// block, one piece per k tile. The strip goes out column block by column block, the order compute
// consumes it in: the first Dst blocks then wait only for the columns they use. It starts with
// the column block the region starts with (R16BlockGrid::block) and wraps round.
struct R16BStrip {
    uint32_t kt_dim;
    uint32_t col_blocks;
    uint32_t c_dim;
    uint32_t chunk_kt;
    uint32_t n_cols;  // column tiles of the whole B tensor

    constexpr uint32_t strip_cols() const { return 2 * col_blocks * c_dim; }
    constexpr uint32_t block_cols() const { return 2 * c_dim; }
    constexpr uint32_t chunks_per_block() const { return kt_dim / chunk_kt; }
    constexpr R16StripShape shape(uint32_t cb, uint32_t semaphore_id) const {
        return {cb, col_blocks * chunks_per_block(), chunk_kt, block_cols(), semaphore_id};
    }
    // The chunk that is delivered as number `chunk` when the strip starts with first_col_block.
    constexpr uint32_t chunk_at(uint32_t chunk, uint32_t first_col_block) const {
        if (first_col_block == 0) {
            return chunk;
        }
        const uint32_t at = chunk + first_col_block * chunks_per_block();
        return at < col_blocks * chunks_per_block() ? at : at - col_blocks * chunks_per_block();
    }
    constexpr uint32_t k_tile(uint32_t chunk, uint32_t piece) const {
        return (chunk % chunks_per_block()) * chunk_kt + piece;
    }
    constexpr uint32_t first_col(uint32_t chunk) const { return (chunk / chunks_per_block()) * block_cols(); }
    constexpr uint32_t piece_offset(uint32_t chunk, uint32_t piece) const {
        return k_tile(chunk, piece) * strip_cols() + first_col(chunk);
    }
    // first_tile: first column tile of the region.
    constexpr uint32_t page_of(uint32_t first_tile, uint32_t chunk, uint32_t piece, uint32_t t) const {
        return k_tile(chunk, piece) * n_cols + first_tile + first_col(chunk) + t;
    }
};

// The column block the regions start with in a program where none starts elsewhere. A type and
// not a value: the code that takes it then compiles to what it would be without the choice,
// which a constant passed down through the movers' lambdas does not.
struct R16FirstColBlockZero {
    constexpr operator uint32_t() const { return 0; }
};

// Runtime arguments of a mover kernel after R16StripArgs: who reads a strip that its sender does
// not own. Both mover kernels of the sender's core can read it, each on its own NoC.
//
// From DRAM, neither NoC alone carries what the two carry together. On NoC 0 a reply leaves the
// DRAM tile along its row, where the A multicast runs too. On NoC 1 it first runs up the DRAM
// tile's column, and all readers share the two DRAM columns. The host sets the split.
struct R16ReadArgs {
    // Of every 8 tiles of the kernel's own strip, the number read on NoC 0; the rest on NoC 1.
    uint32_t noc0_eighths;
    // The core's other strip, which this kernel reads its share of when reads_other is set.
    uint32_t other_tensor_addr;
    uint32_t other_first_tile;
    uint32_t reads_other;
    uint32_t other_noc0_eighths;

    static constexpr uint32_t COUNT = 5;

    explicit R16ReadArgs(uint32_t first_arg) :
        noc0_eighths(get_arg_val<uint32_t>(first_arg)),
        other_tensor_addr(get_arg_val<uint32_t>(first_arg + 1)),
        other_first_tile(get_arg_val<uint32_t>(first_arg + 2)),
        reads_other(get_arg_val<uint32_t>(first_arg + 3)),
        other_noc0_eighths(get_arg_val<uint32_t>(first_arg + 4)) {}
};

// Starts this kernel's reads of one chunk of a strip from its tensor into this core's CB.
//
// Two chunks of a strip are kept on their way. A chunk's requests are then out before the chunk
// ahead of it is multicast, whose open transaction would hold them back. Their reads carry
// transaction ids first_trid and first_trid + 1 by chunk parity: each chunk can be waited for
// alone, and so can each strip of a kernel that reads two.
//
// Not inlined: the NCRISC kernel is copied to its instruction memory at every launch, which
// delays the start of all kernels of the core by about a cycle per 7 bytes.
//
// strip: R16AStrip or R16BStrip, a compile-time value so that its layout arithmetic folds.
// chunk: in delivery order; first_col_block says which chunk of the layout that is.
template <auto strip, typename Tensor>
__attribute__((noinline)) void r16_read_chunk(
    const Tensor& tensor,
    const R16StripShape& shape,
    uint32_t strip_addr,
    uint32_t first_tile,
    uint32_t noc0_eighths,
    uint32_t first_trid,
    uint32_t chunk,
    uint32_t first_col_block) {
    if (chunk >= shape.num_chunks) {
        return;
    }
    const uint32_t tile_bytes = get_tile_size(shape.cb);
    noc_async_read_set_trid(first_trid + (chunk & 1));
    const uint32_t at = strip.chunk_at(chunk, first_col_block);
    uint32_t index = chunk * shape.pieces * shape.tiles_per_piece;
    for (uint32_t p = 0; p < shape.pieces; ++p) {
        const uint32_t l1_addr = strip_addr + strip.piece_offset(at, p) * tile_bytes;
        for (uint32_t t = 0; t < shape.tiles_per_piece; ++t, ++index) {
            if (((index & 7) < noc0_eighths) == (noc_index == 0)) {
                noc_async_read(
                    tensor.get_noc_addr(strip.page_of(first_tile, at, p, t)), l1_addr + t * tile_bytes, tile_bytes);
            }
        }
    }
}

// This kernel's reads of a chunk have all arrived. A request still in the command buffer is not
// counted as outstanding yet, hence the first check.
inline bool r16_chunk_landed(uint32_t first_trid, uint32_t chunk) {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
           ncrisc_noc_read_with_transaction_id_flushed(noc_index, first_trid + (chunk & 1));
}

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
// from it in place: all its pages count as arrived from the start. Otherwise each chunk is first
// read from the tensor into the sender's CB, see r16_move_and_read.
//
// A multicast reserves its whole route before any data leaves, which costs about as long as
// sending one full packet. Packets and counts are therefore linked into one transaction, so the
// route is reserved once: per strip when the sender issues no reads on this NoC, per chunk when
// it does (an open transaction blocks the reads, which use another virtual channel).
//
// piece_offset(chunk, piece) -> tile offset of the piece within the strip
// chunk_ready(chunk)         -> sender that does not own the strip: returns once the chunk is in
//                               this core's CB
// idle()                     -> receiver: called while it waits for a chunk
// one_transaction            -> sender that does not own the strip: it issues no reads on this NoC
template <typename PieceOffset, typename ChunkReady, typename Idle>
inline void r16_move_strip(
    const R16StripArgs& args,
    const R16StripShape& shape,
    PieceOffset piece_offset,
    ChunkReady chunk_ready,
    Idle idle,
    bool one_transaction = false) {
    const uint32_t tile_bytes = get_tile_size(shape.cb);
    const uint32_t piece_bytes = shape.tiles_per_piece * tile_bytes;
    const uint32_t tiles_per_chunk = shape.pieces * shape.tiles_per_piece;
    // Nothing has been pushed yet, so the write pointer is the strip origin.
    const uint32_t strip_addr = get_write_ptr(shape.cb);
    volatile tt_l1_ptr uint32_t* sem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(shape.semaphore_id));

    if (!args.is_sender) {
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            while (*sem < chunk + 1) {
                idle();
            }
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
        for (uint32_t chunk = 0; chunk < shape.num_chunks; ++chunk) {
            chunk_ready(chunk);
            if (args.num_dests) {
                for (uint32_t p = 0; p < shape.pieces; ++p) {
                    const uint32_t l1_addr = strip_addr + piece_offset(chunk, p) * tile_bytes;
                    noc_async_write_multicast(l1_addr, mcast_addr(l1_addr), piece_bytes, args.num_dests, true);
                }
                send_count(chunk, one_transaction && chunk + 1 < shape.num_chunks);
            }
            cb_push_back(shape.cb, tiles_per_chunk);
        }
    }
    noc_async_write_barrier();
}

// The own strip of a mover kernel in normal mode. idle() runs while the kernel waits for a chunk.
// read_semaphore_id: on a sender, the chunks of the strip that the core's other kernel has read.
// idle_reads: idle() issues reads. They would never leave while a transaction of this kernel is
// open, so a sender then closes its transaction after every chunk.
// first_col_block: the column block a B strip starts with, a uint32_t or R16FirstColBlockZero;
// an A strip ignores it.
template <bool from_tensor, auto strip, typename TensorArgs, typename Idle, typename FirstColBlock>
inline void r16_move_own_strip(
    const R16StripArgs& args,
    uint32_t noc0_eighths,
    const TensorArgs& tensor_args,
    const R16StripShape& shape,
    uint32_t read_semaphore_id,
    uint32_t trid,
    Idle idle,
    bool idle_reads,
    FirstColBlock first_col_block) {
    auto piece_offset = [first_col_block](uint32_t chunk, uint32_t piece) {
        return strip.piece_offset(strip.chunk_at(chunk, first_col_block), piece);
    };
    if constexpr (from_tensor) {
        if (args.is_sender && !args.source_is_local) {
            const auto tensor = TensorAccessor(tensor_args, args.tensor_addr);
            const uint32_t strip_addr = get_write_ptr(shape.cb);
            const bool reads_here = noc_index == 0 ? noc0_eighths > 0 : noc0_eighths < 8;
            const bool other_kernel_reads = noc_index == 0 ? noc0_eighths < 8 : noc0_eighths > 0;
            volatile tt_l1_ptr uint32_t* other_kernel_chunks =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(read_semaphore_id));
            auto read = [&](uint32_t chunk) {
                r16_read_chunk<strip>(
                    tensor, shape, strip_addr, args.first_tile, noc0_eighths, trid, chunk, first_col_block);
            };
            read(0);
            read(1);
            r16_move_strip(
                args,
                shape,
                piece_offset,
                [&](uint32_t chunk) {
                    // Chunk - 1 has just been multicast and its transaction is closed.
                    if (chunk > 0) {
                        read(chunk + 1);
                    }
                    while (!r16_chunk_landed(trid, chunk) || (other_kernel_reads && *other_kernel_chunks <= chunk)) {
                        idle();
                    }
                },
                idle,
                !reads_here && !idle_reads);
            return;
        }
    }
    r16_move_strip(args, shape, piece_offset, [](uint32_t) {}, idle);
}

// A mover kernel in normal mode: moves its own strip and, when the core's other mover kernel
// sends a strip it does not own, reads this kernel's share of that one (see R16ReadArgs).
//
// own, other: R16AStrip and R16BStrip, or the reverse.
// own_from_tensor, other_from_tensor: some sender of that strip in the program does not own it.
// Nothing is compiled for a strip that all its senders own.
//
// own_shape.semaphore_id: where chunk counts of the own strip arrive.
// other_shape.semaphore_id: the chunks of the other strip that this kernel has read.
// reads_arg: index of the first R16ReadArgs runtime argument.
// first_col_block: the column block the core's B strip starts with.
template <
    bool own_from_tensor,
    bool other_from_tensor,
    auto own,
    auto other,
    typename OwnTensorArgs,
    typename OtherTensorArgs,
    typename FirstColBlock>
inline void r16_move_and_read(
    const R16StripArgs& args,
    uint32_t reads_arg,
    const OwnTensorArgs& own_tensor_args,
    const R16StripShape& own_shape,
    uint32_t own_read_semaphore_id,
    const OtherTensorArgs& other_tensor_args,
    const R16StripShape& other_shape,
    FirstColBlock first_col_block) {
    constexpr uint32_t own_trid = 1;
    constexpr uint32_t other_trid = 3;
    if constexpr (!own_from_tensor && !other_from_tensor) {
        r16_move_own_strip<false, own>(
            args, 0, own_tensor_args, own_shape, own_read_semaphore_id, own_trid, [] {}, false, first_col_block);
        return;
    }
    const R16ReadArgs reads(reads_arg);
    if constexpr (other_from_tensor) {
        const auto tensor = TensorAccessor(other_tensor_args, reads.other_tensor_addr);
        // This kernel never pushes to the other strip's CB: its write pointer is the strip origin.
        const uint32_t strip_addr = get_write_ptr(other_shape.cb);
        volatile tt_l1_ptr uint32_t* chunks_read =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(other_shape.semaphore_id));
        const uint32_t num_chunks = reads.reads_other ? other_shape.num_chunks : 0;
        auto read = [&](uint32_t chunk) {
            if (chunk < num_chunks) {
                r16_read_chunk<other>(
                    tensor,
                    other_shape,
                    strip_addr,
                    reads.other_first_tile,
                    reads.other_noc0_eighths,
                    other_trid,
                    chunk,
                    first_col_block);
            }
        };
        uint32_t chunk = 0;
        read(0);
        read(1);
        auto read_other = [&] {
            if (chunk < num_chunks && r16_chunk_landed(other_trid, chunk)) {
                read(chunk + 2);
                noc_semaphore_set(chunks_read, ++chunk);
            }
        };
        r16_move_own_strip<own_from_tensor, own>(
            args,
            reads.noc0_eighths,
            own_tensor_args,
            own_shape,
            own_read_semaphore_id,
            own_trid,
            read_other,
            num_chunks != 0,
            first_col_block);
        while (chunk < num_chunks) {
            read_other();
        }
    } else {
        r16_move_own_strip<own_from_tensor, own>(
            args,
            reads.noc0_eighths,
            own_tensor_args,
            own_shape,
            own_read_semaphore_id,
            own_trid,
            [] {},
            false,
            first_col_block);
    }
    // The transaction id stays in the command buffer; later programs expect none.
    noc_async_read_set_trid(0);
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
