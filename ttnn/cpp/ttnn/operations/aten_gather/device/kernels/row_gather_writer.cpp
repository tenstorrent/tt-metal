// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / row_gather — WRITER (BRISC; NoC1, or NoC0 on the east half of the rectangle when the descriptor splits
// the reads over both NoCs: READ_NOC_SPLIT — every NoC call below uses this kernel's NoC).
//
// Per segment (block, see row_gather_common.hpp), streamed one output tile at a time, staging_rows rows per
// cb_staging page:
//   place_rows_block   zero the slot's padding rows (rows block_rows..31, <= 3 contiguous ranges, only when the tile
//                      row is partial) BEFORE waiting for the tile's first staging page (the zeros do not depend on
//                      the ids); then per page move the two face rows of each of the page's last
//                      rows - rows * reader_move_rows / staging_rows rows t (the reader moves the first ones on
//                      NoC0 in parallel: split moves) from its landing slot (offset from the page header) to output
//                      row t with self-aimed L1->L1 NoC reads; a read barrier covers the moves (and the zeros: a NoC
//                      loopback read on this arch); pop the page.
//   store_tiles_block  wait for the reader's rows of the tile (cb_output_tiles front), one whole-tile write of the
//                      assembled slot to output page u, tagged with the slot's own write transaction id (1..out_depth
//                      on this kernel's NoC). The slot is popped (handed back to the reader) out_depth - 1 tiles later,
//                      once ITS write has left L1 (per-trid flush, long since done: no stall), so one earlier tile
//                      keeps draining while the next ones are assembled; one write barrier ends the kernel.
//
// R4: a partial last tile column (last_cols < 32) zeroes faces 1 / 3 of the valid rows here when they are all padding
// (never moved; NoC zeros next to the padding rows'), moves only the valid columns' bytes and zeroes its rows' tails
// after its moves landed. direct: the reader reads every row straight into the slot — the writer only zeroes the
// padding, waits for the reader's push and writes.
//
// R7 sparse_write (decode_sparse_write; the host admits it for one-tile-row outputs of <= SPARSE_WRITE_MAX_ROWS rows,
// aligned width, staged spans): the valid rows never pass through this kernel — the reader writes each row's two face
// rows straight from its landed span to the output page (no handshake, no move). This kernel only writes every output
// tile's padding rows to DRAM (padding_row_ranges: 2 writes per tile) from one zeroed cb_output_tiles slot, from kernel
// start on: they do not depend on the ids, so they drain while the ids and spans are in flight. cb_staging and
// cb_output_tiles are then private (reader / writer): no CB handshake between the two kernels at all.
//
// Bits never pass the unpacker / packer: every byte moves over the NoC (bit-exact in every dtype).
//
// Helpers: dataflow_kernel_lib::local_addr builds the self-aimed source on THIS kernel's NoC (NoC1 coordinates, never
// my_x[0]). The moves use the Noc stateful one-packet read (state = this core's coordinates + face_row_bytes; each
// read rewrites only the source/destination L1 addresses) — the kernel_lib set_read_state/read_with_state pair
// programs a fixed source, while every face row here has its own. Measured ~29 cycles per move; a RISC word copy of
// the same face rows measured slower (Qwen3 prefill 19.4 us vs 15.2 us), so the moves stay on the NoC. The zeros use
// Noc::async_write_zeros (ranged: dataflow_kernel_lib::zero_tile would also wipe the valid rows).
//
// cb_output_tiles (reader -> writer) holds the out_depth assembly slots: both RISCs move rows into slot k % out_depth
// of output tile k (the reader after its cb_reserve_back, the writer after its own pop of that slot's previous tile:
// disjoint rows, and the padding rows the writer zeroes are never moved); the reader pushes a tile once its rows have
// landed, the writer pops it once its write has left L1.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "row_gather_common.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::row_gather::writer_ct;
    namespace common = ::aten_gather::row_gather::writer_common;
    namespace rt = ::aten_gather::row_gather::writer_rt;
    // ---- compile-time args ----
    constexpr uint32_t cb_staging = get_compile_time_arg_val(ct::CB_STAGING);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(ct::CB_OUTPUT_TILES);
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);        // cb_output_tiles slots (knob)
    constexpr uint32_t staging_rows = get_compile_time_arg_val(ct::STAGING_ROWS);  // rows per cb_staging page (knob)
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t header_bytes = get_compile_time_arg_val(ct::HEADER_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    // reader's rows of a full page (knob; 0: the writer moves every row and cb_output_tiles stays writer-private)
    constexpr uint32_t reader_move_rows = get_compile_time_arg_val(ct::READER_MOVE_ROWS);
    // valid columns of the last tile column (TILE_WIDTH: aligned; see row_gather_common.hpp, non-aligned widths)
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    // direct: the reader reads every row straight into the slot (no staging pages, no moves here)
    constexpr bool direct = get_compile_time_arg_val(ct::DIRECT) != 0;
    // sparse_write (R7): this kernel writes only the padding rows; the reader writes the valid rows (see above)
    constexpr bool sparse_write = get_compile_time_arg_val(ct::SPARSE_WRITE) != 0;
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr bool split_moves = reader_move_rows > 0;
    constexpr bool handshake = split_moves || direct;  // cb_output_tiles is a reader -> writer CB

    static_assert(out_depth >= 2 && out_depth <= NOC_MAX_TRANSACTION_ID, "one write trid per cb_output_tiles slot");
    static_assert(reader_move_rows <= staging_rows, "the reader moves at most a page's rows");
    // a tile is popped this many tiles after its write was issued (its slot then goes back to the reader)
    constexpr uint32_t pop_lag = out_pop_lag(out_depth);
    static_assert(staging_rows >= 1 && staging_rows <= TILE_HEIGHT);
    static_assert(face_row_bytes % NOC_L1_READ_ALIGNMENT_BYTES == 0, "face-row moves must honor the 16-B L1 rule");
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "one packet per output tile");
    static_assert(last_cols >= 1 && last_cols <= TILE_WIDTH && face_row_bytes == FACE_WIDTH * elem_bytes);
    static_assert(!sparse_write || (!handshake && last_cols == TILE_WIDTH), "sparse_write: staged, aligned, no moves");

    // ---- runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t tensor_rows = get_common_arg_val<uint32_t>(common::TENSOR_ROWS);
    const uint32_t tensor_row_tiles = get_common_arg_val<uint32_t>(common::TENSOR_ROW_TILES);
    const uint32_t tensor_col_tiles = get_common_arg_val<uint32_t>(common::TENSOR_COL_TILES);
    const uint32_t core_first_tile = get_arg_val<uint32_t>(rt::FIRST_TILE);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);

    if (core_num_tiles == 0) {
        return;
    }

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const Noc noc;  // NoC1: the writer's default NoC
    const uint8_t noc_id = noc.get_noc_id();

    const uint32_t end = core_first_tile + core_num_tiles;

    if constexpr (sparse_write) {
        MaybeDeviceZoneScope("rg_w_padding");  // every tile's padding rows from MEM_ZEROS + the write barrier
        // The padding rows of every tile of this core, issued at once (nothing here waits on the reader), sourced from
        // this core's firmware zero scratch (MEM_ZEROS_BASE, MEM_ZEROS_SIZE bytes, 16-B aligned: congruent with every
        // face-row-aligned destination) in chunks of at most MEM_ZEROS_SIZE — no L1 zeroing step before the first
        // write, so the padding reaches the DRAM banks before the late-starting cores' ids and spans are read there.
        for (uint32_t u = core_first_tile; u < end;) {
            const Segment seg = segment_at(u, end, tensor_rows, tensor_row_tiles, tensor_col_tiles);
            const TileRanges pad = padding_row_ranges<face_row_bytes, face_bytes>(seg.block_rows);
            for (uint32_t j = 0; j < seg.num_cols; ++j) {
                const uint64_t dst = out_acc.get_noc_addr(u + j);  // the output's page order is the unit order
                for (uint32_t i = 0; i < 2; ++i) {
                    const uint32_t range_end = pad.off[i] + pad.len[i];
                    for (uint32_t off = pad.off[i]; off < range_end; off += MEM_ZEROS_SIZE) {
                        const uint32_t bytes = range_end - off < MEM_ZEROS_SIZE ? range_end - off : MEM_ZEROS_SIZE;
                        noc_async_write<MEM_ZEROS_SIZE>(MEM_ZEROS_BASE, dst + off, bytes, noc_id);
                    }
                }
            }
            u += seg.num_cols;
        }
        noc_async_write_barrier(noc_id);
        return;  // (cb_output_tiles is not allocated for this variant)
    }

    // before any pop the read pointer is the CB's first page; tile k's slot is page k % out_depth on both RISCs
    const uint32_t out_base = get_read_ptr(cb_output_tiles);
    uint32_t k = 0;  // output tiles assembled by this core

    // Move the writer's rows of one staging page (rows [t0, t0 + rows) of the tile, `cols` valid columns) into a slot.
    auto place_rows = [&](uint32_t slot, uint32_t t0, uint32_t rows, uint32_t cols) {
        cb_wait_front(cb_staging, 1);
        invalidate_l1_cache();  // the header (NCRISC stores) and the spans (NoC) were written by another agent
        const uint32_t page = get_read_ptr(cb_staging);
        const uint32_t i0 = rows * reader_move_rows / staging_rows;  // the reader moves rows [0, i0)
        issue_row_moves<elem_bytes, face_row_bytes, face_bytes, slot_bytes, header_bytes>(
            noc, page, slot, t0, i0, rows, cols);
        noc_async_read_barrier(noc_id);  // the moves (and any padding zeros) have landed in the slot
        noc.write_zeros_l1_barrier();    // same wait on this arch; kept for the zero API's contract
        cb_pop_front(cb_staging, 1);
        if constexpr (last_cols < TILE_WIDTH) {
            zero_row_tails<elem_bytes, face_row_bytes, face_bytes>(
                slot, t0 + i0, t0 + rows, cols);  // after they landed
        }
    };

    // ---- place_rows_block + store_tiles_block, one output tile at a time (staging_rows rows per staging page) ----
    auto place_and_store_block = [&](uint32_t u0, const Segment& seg) {
        for (uint32_t j = 0; j < seg.num_cols; ++j, ++k) {
            const uint32_t slot_idx = k % out_depth;
            const uint32_t slot = out_base + slot_idx * tile_bytes;
            const uint32_t slot_trid = slot_idx + 1;  // write trid of this slot (0 stays untagged)
            const uint32_t cols = tile_cols<last_cols>(seg.first_col + j, tensor_col_tiles);
            {
                MaybeDeviceZoneScope("rg_w_slot");  // the slot's previous write leaves L1, then its zeroing issue
                if (k >= pop_lag) {
                    // tile k - pop_lag has left L1 (only ITS write is waited for): its slot goes back to the reader.
                    // This is also the pop of slot k's previous tile (k - out_depth) one tile earlier, so slot k is
                    // free here.
                    noc_async_write_flushed_with_trid((k - pop_lag) % out_depth + 1, noc_id);
                    if constexpr (handshake) {
                        cb_pop_front(cb_output_tiles, 1);
                    }
                }
                // independent of the ids: issued before the staging wait
                zero_padding_rows<face_row_bytes, face_bytes>(noc, slot, seg.block_rows);
                if constexpr (last_cols <= FACE_WIDTH) {
                    if (cols <= FACE_WIDTH) {  // faces 1 / 3 are all padding: never moved, zeroed here
                        zero_padding_face_column<face_row_bytes, face_bytes>(noc, slot, seg.block_rows);
                    }
                }
            }
            if constexpr (direct) {
                MaybeDeviceZoneScope("rg_w_place");  // direct: only the zeros' barrier (the reader fills the rows)
                noc.write_zeros_l1_barrier();        // the padding zeros (the reader's reads fill the other bytes)
            } else {
                MaybeDeviceZoneScope("rg_w_place");  // per staging page: wait for its spans, this RISC's moves
                for (uint32_t t0 = 0; t0 < seg.block_rows; t0 += staging_rows) {
                    place_rows(slot, t0, seg.block_rows - t0 < staging_rows ? seg.block_rows - t0 : staging_rows, cols);
                }
            }
            // the reader's rows of tile k have landed (tiles k - pop_lag + 1 .. k are pushed and not yet popped)
            MaybeDeviceZoneScope("rg_w_store");  // wait for the reader's rows of the tile, then its write issue
            if constexpr (handshake) {
                cb_wait_front(cb_output_tiles, k < pop_lag ? k + 1 : pop_lag);
            }
            const uint32_t out_page = u0 + j;  // the output's page order is the unit order
            noc_async_write_one_packet_with_trid(
                slot, out_acc.get_noc_addr(out_page), tile_bytes, slot_trid, write_cmd_buf, noc_id);
        }
    };

    for (uint32_t u = core_first_tile; u < end;) {
        const Segment seg = segment_at(u, end, tensor_rows, tensor_row_tiles, tensor_col_tiles);
        place_and_store_block(u, seg);
        u += seg.num_cols;
    }
    MaybeDeviceZoneScope("rg_w_drain");  // the last writes' acks
    noc_async_write_barrier(noc_id);
    if constexpr (handshake) {
        for (uint32_t left = k < pop_lag ? k : pop_lag; left > 0; --left) {
            cb_pop_front(cb_output_tiles, 1);  // the tiles not yet handed back (one at a time: a pop cannot wrap)
        }
    }
    noc_async_write_set_trid(0, noc_id);  // restore untagged writes (the packet tag is sticky)
}
