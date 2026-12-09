// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / row_gather — READER (NCRISC; NoC0, or NoC1 on the east half of the rectangle when the descriptor
// splits the reads over both NoCs: READ_NOC_SPLIT — every NoC call below uses this kernel's NoC).
//
// Per segment (block, see row_gather_common.hpp) = this core's tiles of one output tile row R of output matrix m:
//   fetch_ids_block    one DRAM read of the segment's ids: ids row r = m % ids_rows (embedding: output matrix m is
//                      ids row m of the index viewed as (L, ids_b, T); index_select: every matrix shares the 1-D
//                      index, ids_rows = 1), i.e. face row (b % 32) of the face 0 / 2 half of ids tile
//                      (l, b // 32, R) — 64 B when block_rows <= 16, else also the face 1 / 3 row (ids 16..31):
//                      ids_split_read = 1 a second 64-B read landed right after the first (the ids pages share DRAM
//                      banks with the x spans; measured cheaper than one 1088-B span), 0 the 1088-B span — into a
//                      reader-private cb_ids slot, tagged with that slot's transaction id. Issued
//                      ids_depth segments ahead (the prologue fetches the first ids_depth), so after the first
//                      segment the ids round trip is already in flight.
//                      Broadcast realization (R6, ids_broadcast: the host attaches the `ids_mcast` channel): the
//                      ids of every core's FIRST segment are reuse-shared along the tile columns (every core of a
//                      tile row needs the same <= 32 ids), so one root core reads the first-segment ids of each of
//                      the ids_keys leading output tile rows (key k = row tile k = m * tensor_row_tiles + R: its face
//                      row(s) at k * ids_key_bytes of cb_ids slot 0) and multicasts them once into slot 0 of every
//                      core; each core resolves its first segment from its key (core_first_tile / tensor_col_tiles).
//                      Later segments are prefetched from DRAM as before (off the critical path).
//   resolve_rows_block block_rows signed clamps to [0, V-1] + address math, once per block (reader-private arrays).
//   gather_rows_block  per output tile (tile column c), staging_rows rows per cb_staging page: HEADER (one uint32
//                      landing offset per row) + staging_rows slots; per valid row t one read of span_bytes (both face
//                      rows of row v_t of x tile (v_t >> 5, c) of x matrix m · x_matrix_pages / tiles — embedding:
//                      the one table, x_matrix_pages = 0) landing at slot + (off & (landing_align - 1)),
//                      congruent to its DRAM address (Blackhole's 64-B DRAM read rule). Each page carries its own
//                      transaction id; a page is pushed as soon as ITS reads land (every landed page is pushed before
//                      the reader starts its own moves: a non-blocking trid poll), while the later pages' reads stay on
//                      the wire (sliding window of staging_depth pages), so the writer moves a tile's first rows while
//                      its last rows are still in flight.
//   place_rows_block   (the reader's share, split_moves = reader_move_rows > 0) once a page's reads have landed and it
//                      is pushed to the writer: move the face rows of the page's first rows * reader_move_rows /
//                      staging_rows rows into the
//                      output slot of its tile with self-aimed NoC0 reads (tagged move_trid, waited on that trid only),
//                      while the writer moves the page's other rows on NoC1. The output slots are cb_output_tiles
//                      (reader -> writer): reserved at the tile's first page, pushed once the reader's moves of the
//                      tile's last page have landed. A move costs ~34 cycles of issue on one RISC (command-buffer
//                      bound), so two RISCs halve the moves that trail the last read (Qwen3 prefill: changelog R3).
//
// R4 variants (compile time, chosen on the host from shapes):
//   non-aligned width   (last_cols < 32) the last tile column's moves / reads carry only the valid columns' bytes;
//                       the mover zeroes the partial face-row tails after its moves landed (row_gather_common.hpp)
//   direct              no staging, no moves: each row's face-row parts are read straight into its output slot
//                       (cb_output_tiles, a window of out_reader_window tiles) — 4-byte dtypes from DRAM (a 64-B face
//                       row is always 64-B congruent)
// (A table whose tile columns fit L1 and are re-used by enough rows takes the column-resident realization instead,
// row_gather_column.cpp — it replaced R4's resident_table here in Perf 1.)
//   sparse_write        (R7, decode_sparse_write: one-tile-row outputs of <= SPARSE_WRITE_MAX_ROWS rows, aligned
//                       width, staged spans) place_rows_block + store_tiles_block become one step on this RISC: once
//                       a page's spans land, each row's face 0 / 2 row and face 1 / 3 row are written from the span
//                       straight to the output page in DRAM (2 writes of face_row_bytes per row; the span's face rows
//                       sit at slot + landing offset, 0 mod 16, congruent with their destination rows) — no CB
//                       handshake, no L1 move round trip, no whole-tile write on the dependent chain. The writer writes
//                       the tiles' padding rows meanwhile (from kernel start: they do not depend on the ids).
//                       cb_staging is then this kernel's private ring (no pushes); a page's slot is re-issued only
//                       after its writes have left L1.
//
// Helpers: dataflow_kernel_lib::set_read_trid / async_read_barrier_with_trid (local_copy_helpers_dataflow.hpp) tag
// and retire the reads. The reads themselves are raw noc_async_read through the TensorAccessors: no kernel_lib helper
// expresses a data-addressed span read (op_design.md, "Helpers considered and rejected").
//
// cb_ids is reader-private (this kernel produces and consumes it): it is used as an L1 ring of ids_depth pages
// addressed by slot index, with no CB handshake.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "row_gather_common.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

// fetch_ids_block's broadcast realization, the wait half (the root issued its key reads, tagged key_trid, in the
// prologue): the root waits for its reads and multicasts the keys' ids (slot0, `bytes`) to the same bytes of every
// core of the rectangle (the fixed sender of the ids_mcast channel; no handshake: slot 0 is untouched on every core
// until its broadcast landed, and written once per call); every other core waits for the broadcast to land. A template
// so the inactive channel (per-core DRAM reads) is never instantiated.
template <typename IdsMcast>
FORCE_INLINE void broadcast_ids(
    const IdsMcast& mcast, const Noc& noc, uint32_t slot0, uint32_t bytes, uint32_t key_trid) {
    if constexpr (IdsMcast::active) {
        // each face only where this kernel's core range has it (the NoC split's east range holds no sender)
        if constexpr (IdsMcast::sender_available) {
            if (mcast.can_send()) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, key_trid);
                auto sender = mcast.sender(noc);
                sender.send(slot0, slot0, bytes);
                return;
            }
        }
        if constexpr (IdsMcast::receiver_available) {
            auto receiver = mcast.receiver(noc);
            receiver.receive();
            invalidate_l1_cache();  // the ids were written by the NoC
        }
    }
}

void kernel_main() {
    namespace ct = ::aten_gather::row_gather::reader_ct;
    namespace common = ::aten_gather::row_gather::reader_common;
    namespace rt = ::aten_gather::row_gather::reader_rt;
    // ---- compile-time args ----
    constexpr uint32_t cb_ids = get_compile_time_arg_val(ct::CB_IDS);
    constexpr uint32_t cb_staging = get_compile_time_arg_val(ct::CB_STAGING);
    constexpr uint32_t ids_depth = get_compile_time_arg_val(ct::IDS_DEPTH);          // cb_ids pages (knob)
    constexpr uint32_t staging_depth = get_compile_time_arg_val(ct::STAGING_DEPTH);  // cb_staging pages (knob)
    constexpr uint32_t staging_rows = get_compile_time_arg_val(ct::STAGING_ROWS);    // rows per cb_staging page
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t span_bytes = get_compile_time_arg_val(ct::SPAN_BYTES);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t header_bytes = get_compile_time_arg_val(ct::HEADER_BYTES);
    constexpr uint32_t landing_align = get_compile_time_arg_val(ct::LANDING_ALIGN);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t ids_span_bytes = get_compile_time_arg_val(ct::IDS_SPAN_BYTES);  // also the cb_ids page size
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(ct::CB_OUTPUT_TILES);
    // reader's rows of a full page (knob; the host passes 0 when no page of the shape splits: no handshake at all)
    constexpr uint32_t reader_move_rows = get_compile_time_arg_val(ct::READER_MOVE_ROWS);
    constexpr uint32_t ids_split_read = get_compile_time_arg_val(ct::IDS_SPLIT_READ);  // ids of > 16 rows: 2 reads
    // valid columns of the last tile column (TILE_WIDTH: x's width is tile-aligned; else only those columns' bytes move
    // and the padding columns are zeroed, see row_gather_common.hpp)
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    // direct: no staging — each row's face-row parts are read straight into the output slot (cb_output_tiles, a ring
    // of out_depth slots of tile_bytes): legal when the source is congruent with the slot row — 4-byte dtypes from
    // DRAM (a 64-B face row is always 64-B congruent)
    constexpr bool direct = get_compile_time_arg_val(ct::DIRECT) != 0;
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    // ids_broadcast: bytes per key in the broadcast slot (one ids face row of a tile row's face 0 / 2 half + its
    // face 1 / 3 row: the split-read layout)
    constexpr uint32_t ids_key_bytes = get_compile_time_arg_val(ct::IDS_KEY_BYTES);
    // sparse_write (R7): this kernel writes the valid rows to the output itself (see above)
    constexpr bool sparse_write = get_compile_time_arg_val(ct::SPARSE_WRITE) != 0;
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr bool split_moves = reader_move_rows > 0;
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();  // sparse_write only
    // fetch_ids_block's broadcast realization (R6): the channel is attached per rectangle (so every shape on one
    // rectangle shares one program); a call uses it when its RT arg ids_keys > 0 (the host's exact predicate)
    constexpr auto ids_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("ids_mcast_ct_offset"),
        get_named_compile_time_arg_val("ids_mcast_rt_offset")>();

    constexpr uint32_t staging_page_bytes = header_bytes + staging_rows * slot_bytes;
    constexpr uint32_t ids_per_face_row = ids_face_row_bytes / sizeof(int32_t);
    constexpr uint32_t ids_face_elems = ids_face_bytes / sizeof(int32_t);

    // One trid per cb_ids page (1..ids_depth) and per cb_staging page (ids_depth+1 .. ids_depth+staging_depth).
    static_assert(ids_depth >= 1 && staging_depth >= 1);
    static_assert(ids_depth + staging_depth <= NOC_MAX_TRANSACTION_ID, "trid ring exceeds the NoC id range");
    static_assert(staging_rows >= 1 && staging_rows <= TILE_HEIGHT);
    static_assert(staging_rows <= NOC_MAX_TRANSACTION_ID_COUNT, "one staging page's reads exceed the per-id counter");
    static_assert(landing_align % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "landing must honor the DRAM read rule");
    static_assert(header_bytes >= staging_rows * sizeof(uint32_t), "header holds one landing offset per row");
    static_assert(header_bytes % landing_align == 0 && slot_bytes % landing_align == 0, "slots must stay aligned");
    static_assert(ids_span_bytes % landing_align == 0, "ids slots must stay aligned");
    static_assert(span_bytes <= NOC_MAX_BURST_SIZE && ids_span_bytes <= NOC_MAX_BURST_SIZE, "one packet per read");
    static_assert(ids_per_face_row == FACE_WIDTH, "ids: one face row holds FACE_WIDTH entries");
    static_assert(reader_move_rows <= staging_rows, "the reader moves at most a page's rows");
    static_assert(face_row_bytes % NOC_L1_READ_ALIGNMENT_BYTES == 0, "face-row moves must honor the 16-B L1 rule");
    static_assert(last_cols >= 1 && last_cols <= TILE_WIDTH && face_row_bytes == FACE_WIDTH * elem_bytes);
    // the trid of the reader's face-row moves: past every cb_ids and cb_staging page's trid
    constexpr uint32_t move_trid = ids_depth + staging_depth + 1;
    static_assert(move_trid <= NOC_MAX_TRANSACTION_ID, "trid ring exceeds the NoC id range");
    // direct: tile i's reads carry trid ids_depth + 1 + i % out_depth (the staging trids are unused)
    static_assert(!direct || (out_depth >= 2 && ids_depth + out_depth <= move_trid), "direct: one trid per slot");
    static_assert(!direct || face_row_bytes % landing_align == 0, "direct DRAM reads: 4-byte rows");
    static_assert(!direct || 2 * TILE_HEIGHT <= NOC_MAX_TRANSACTION_ID_COUNT, "one tile's reads per trid");
    static_assert(ids_key_bytes == 2 * ids_face_row_bytes && ids_key_bytes <= ids_span_bytes, "a key: two face rows");
    static_assert(
        !sparse_write || (!direct && !split_moves && last_cols == TILE_WIDTH),
        "sparse_write: staged, aligned, no moves");
    static_assert(face_row_bytes % NOC_DRAM_WRITE_ALIGNMENT_BYTES == 0, "sparse face-row writes keep 16-B congruence");

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const uint32_t table_rows = get_common_arg_val<uint32_t>(common::TABLE_ROWS);  // V: clamp bound
    const uint32_t tensor_rows = get_common_arg_val<uint32_t>(common::TENSOR_ROWS);
    const uint32_t tensor_row_tiles = get_common_arg_val<uint32_t>(common::TENSOR_ROW_TILES);
    const uint32_t tensor_col_tiles = get_common_arg_val<uint32_t>(common::TENSOR_COL_TILES);
    const uint32_t core_first_tile = get_arg_val<uint32_t>(rt::FIRST_TILE);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);
    // x pages per output matrix's source (0: one table)
    const uint32_t x_matrix_pages = get_common_arg_val<uint32_t>(common::X_MATRIX_PAGES);
    // distinct ids rows (output matrix m uses m % ids_rows)
    const uint32_t ids_rows = get_common_arg_val<uint32_t>(common::IDS_ROWS);
    const uint32_t ids_b = get_common_arg_val<uint32_t>(common::IDS_B);                  // ids rows per ids matrix
    const uint32_t ids_row_tiles = get_common_arg_val<uint32_t>(common::IDS_ROW_TILES);  // ceil(ids_b / 32)
    const uint32_t ids_col_tiles = get_common_arg_val<uint32_t>(common::IDS_COL_TILES);  // ceil(T / 32)
    const uint32_t ids_keys = get_common_arg_val<uint32_t>(common::IDS_KEYS);  // ids_broadcast: leading row tiles
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);  // sparse_write: the output
    const bool ids_bcast = decltype(ids_mcast)::active && ids_keys > 0;        // once per call, never per tile

    if (core_num_tiles == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    [[maybe_unused]] const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const Noc noc;  // NoC0: the reader's default NoC (plain noc_async_read issues on it)

    const uint32_t end = core_first_tile + core_num_tiles;
    auto segment = [&](uint32_t u) { return segment_at(u, end, tensor_rows, tensor_row_tiles, tensor_col_tiles); };

    // ---- fetch_ids_block ----
    const uint32_t ids_base = get_write_ptr(cb_ids);  // reader-private ring of ids_depth pages
    auto ids_slot_addr = [=](uint32_t slot) { return ids_base + slot * ids_span_bytes; };
    // The block_rows ids of output tile row R whose ids row is (l, b) of the index viewed as (L, ids_b, T) into L1 at
    // dst (the caller tags the reads): split = the face 0 / 2 row and (> 16 rows) the face 1 / 3 row landed right after
    // it, else the 1088-B span.
    auto issue_ids_read =
        [&](uint32_t l, uint32_t b, uint32_t tile_row, uint32_t block_rows, uint32_t dst, bool split) {
            // Only the segment's block_rows ids are ever read as indices (the ids' tile padding holds a valid entry).
            const bool one_face_row = block_rows <= ids_per_face_row;
            const uint32_t ids_page = (l * ids_row_tiles + b / TILE_HEIGHT) * ids_col_tiles + tile_row;
            // face row (b % 32) of the face 0 / 2 half: 64-B aligned, so the read lands congruent in its 64-B slot
            const uint32_t ids_off = ids_entry_offset<ids_face_row_bytes, ids_face_bytes>(b & (TILE_HEIGHT - 1), 0);
            const uint64_t src = index_acc.get_noc_addr(ids_page, ids_off);
            if (one_face_row || split) {
                // ids 0..15 (the face 0 / 2 row); with > 16 rows also ids 16..31 (the face 1 / 3 row, ids_face_bytes
                // further), landed right after it: two 64-B requests instead of one 1088-B span (the ids pages share
                // DRAM banks with the x spans, which bound the read phase)
                noc_async_read<ids_face_row_bytes>(src, dst, ids_face_row_bytes);
                if (!one_face_row) {
                    noc_async_read<ids_face_row_bytes>(
                        index_acc.get_noc_addr(ids_page, ids_off + ids_face_bytes),
                        dst + ids_face_row_bytes,
                        ids_face_row_bytes);
                }
            } else {
                noc_async_read<ids_span_bytes>(src, dst, ids_span_bytes);
            }
        };
    auto fetch_ids_block = [&](uint32_t slot, const Segment& seg) {
        // the segment's ids row r = m % ids_rows = (l, b) (embedding: m-th row of the index; index_select: one row)
        const uint32_t r = ids_rows == 1 ? 0 : seg.matrix % ids_rows;
        const uint32_t l = ids_b == 1 ? r : r / ids_b;
        dataflow_kernel_lib::set_read_trid(noc, slot + 1);
        issue_ids_read(l, r - l * ids_b, seg.tile_row, seg.block_rows, ids_slot_addr(slot), ids_split_read);
    };
    // Broadcast realization, the root's reads: key k (row tile k = m * tensor_row_tiles + R) at k * ids_key_bytes of
    // slot 0, in the split layout, tagged with slot 0's trid (broadcast_ids waits for them). The keys walk (m, R) and
    // the ids row (l, b) incrementally: no division on the root's way to its first read.
    auto read_ids_keys = [&]() {
        dataflow_kernel_lib::set_read_trid(noc, 1);
        uint32_t tile_row = 0, r = 0, l = 0, b = 0;  // key 0: m = 0, R = 0
        for (uint32_t key = 0; key < ids_keys; ++key) {
            const uint32_t rows_left = tensor_rows - tile_row * TILE_HEIGHT;
            issue_ids_read(
                l,
                b,
                tile_row,
                rows_left < TILE_HEIGHT ? rows_left : TILE_HEIGHT,
                ids_base + key * ids_key_bytes,
                true);
            if (++tile_row == tensor_row_tiles) {  // next matrix: its ids row r + 1 (mod ids_rows)
                tile_row = 0;
                if (++r == ids_rows) {
                    r = l = b = 0;
                } else if (++b == ids_b) {
                    b = 0;
                    ++l;
                }
            }
        }
    };

    // ---- resolve_rows_block ----
    uint32_t row_page[TILE_HEIGHT];  // first page of table row v's tile row: (v / 32) * tensor_col_tiles
    uint32_t row_off[TILE_HEIGHT];   // byte offset of row v's first face row inside its table tile
    const int32_t last_row = static_cast<int32_t>(table_rows) - 1;
    // The segment's ids at L1 address `ids_addr` (landed), in the split layout or the span's.
    auto resolve_rows_block = [&](uint32_t ids_addr, bool split, const Segment& seg) {
        volatile tt_l1_ptr int32_t* ids = reinterpret_cast<volatile tt_l1_ptr int32_t*>(ids_addr);
        for (uint32_t t = 0; t < seg.block_rows; ++t) {
            // id t: the face 0 / 2 row for t < 16, the face 1 / 3 row (ids_face_bytes further) otherwise
            // (split read: the face 1 / 3 row lands right after the face 0 / 2 row)
            const uint32_t e = t < ids_per_face_row || split ? t : ids_face_elems + (t - ids_per_face_row);
            // signed clamp before any address is formed: an out-of-range id never leaves x's buffer
            const uint32_t rv = clamp_entry(ids[e], last_row);
            row_page[t] = (rv / TILE_HEIGHT) * tensor_col_tiles;
            row_off[t] = row_offset<face_row_bytes, face_bytes>(rv & (TILE_HEIGHT - 1));
        }
    };

    // ---- gather_rows_block ----
    // Sliding window over cb_staging pages: page k lives in ring slot k % staging_depth (pages are pushed once each, in
    // order, so the CB write pointer walks the same ring) and carries trid ids_depth + (k % staging_depth) + 1, shared
    // with page k - staging_depth: page k is issued only once page k - staging_depth is pushed, moved and popped.
    const uint32_t staging_base = get_write_ptr(cb_staging);  // before any push: the start of the CB region
    auto page_addr = [=](uint32_t kk) { return staging_base + (kk % staging_depth) * staging_page_bytes; };
    uint32_t k = 0;       // cb_staging pages issued by this core
    uint32_t pushed = 0;  // pages whose reads have landed, pushed to the writer (in issue order)
    uint32_t moved = 0;   // pages whose reader rows are moved (moved <= pushed)
    auto staging_trid = [](uint32_t kk) { return ids_depth + (kk % staging_depth) + 1; };
    // Per in-flight page: its first row t0, its row count, and whether it opens / closes its output tile (kept here:
    // the next segment's resolve overwrites the resolved rows before an issued page retires).
    // META_PARTIAL: the page's tile is the partial last tile column (only with last_cols < TILE_WIDTH)
    constexpr uint32_t META_FIRST = 1u << 16, META_LAST = 1u << 17, META_PARTIAL = 1u << 18;
    uint32_t page_meta[staging_depth];
    // sparse_write: the NoC address of each in-flight page's output page (resolved when the page is issued: off the
    // dependent chain)
    [[maybe_unused]] uint64_t page_dst[staging_depth];
    uint32_t out_slot = 0;  // cb_output_tiles page of the tile the reader is moving rows into

    // sparse_write: place_rows_block + store_tiles_block of one page — rows [t0, t0 + rows) of the output page at dst,
    // each row's two face rows written from its span (slot + its landing offset) straight to the output. The write
    // command buffer is programmed (destination core, face-row size) BEFORE the page's reads are waited for; once they
    // land each face row costs only its source / destination address words.
    [[maybe_unused]] auto write_page_rows =
        [&](uint32_t page, uint32_t trid, uint32_t t0, uint32_t rows, uint64_t dst) {
            noc_async_write_one_packet_set_state(dst, face_row_bytes);
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
            volatile tt_l1_ptr uint32_t* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
            const uint32_t slots = page + header_bytes;
            const uint32_t dst_addr =
                static_cast<uint32_t>(dst);  // the page's address in its bank (the state holds the core)
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t src = slots + i * slot_bytes + header[i];
                const uint32_t off = row_offset<face_row_bytes, face_bytes>(t0 + i);
                noc_async_write_one_packet_with_state(src, dst_addr + off);
                noc_async_write_one_packet_with_state(src + face_bytes, dst_addr + off + face_bytes);
            }
        };

    // place_rows_block, the reader's share: rows [0, rr) of the page at `page` into output rows t0 .. t0 + rr - 1 (the
    // header holds this RISC's own stores). cols: the tile's valid columns.
    auto move_reader_rows = [&](uint32_t page, uint32_t t0, uint32_t rr, uint32_t cols) {
        dataflow_kernel_lib::set_read_trid(noc, move_trid);  // sticky: the moves below carry move_trid
        issue_row_moves<elem_bytes, face_row_bytes, face_bytes, slot_bytes, header_bytes>(
            noc, page, out_slot, t0, 0, rr, cols);
        // the rows are in the slot, and this RISC no longer reads the page (its ring slot may be re-issued)
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, move_trid);
        if constexpr (last_cols < TILE_WIDTH) {
            zero_row_tails<elem_bytes, face_row_bytes, face_bytes>(out_slot, t0, t0 + rr, cols);  // after they landed
        }
    };

    // Hand every issued page whose reads have landed to the writer, in order, without waiting: the writer starts on a
    // landed page at once instead of after the reader's moves of the page before it.
    auto push_landed = [&]() {
        if constexpr (sparse_write) {
            return;  // no consumer: retire_landed writes the landed pages out instead
        }
        while (pushed < k && noc.is_read_trid_flushed(staging_trid(pushed))) {
            cb_push_back(cb_staging, 1);
            ++pushed;
        }
    };
    // Retire the oldest unmoved page: wait for it to land if it has not been pushed yet, push whatever else has landed,
    // then move its reader rows (the writer moves rows [rr, rows) meanwhile).
    auto retire_page = [&]() {
        const uint32_t kk = moved;
        if constexpr (sparse_write) {
            const uint32_t meta = page_meta[kk % staging_depth];
            write_page_rows(
                page_addr(kk), staging_trid(kk), meta & 0xFF, (meta >> 8) & 0xFF, page_dst[kk % staging_depth]);
            ++moved;
            return;
        }
        if (pushed == kk) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, staging_trid(kk));
            cb_push_back(cb_staging, 1);
            ++pushed;
        }
        push_landed();
        const uint32_t meta = page_meta[kk % staging_depth];
        const uint32_t t0 = meta & 0xFF;
        const uint32_t rows = (meta >> 8) & 0xFF;
        const uint32_t page = page_addr(kk);
        if constexpr (split_moves) {
            if (meta & META_FIRST) {
                cb_reserve_back(cb_output_tiles, 1);  // the writer has written out this slot's previous tile
                out_slot = get_write_ptr(cb_output_tiles);
            }
            const uint32_t rr = rows * reader_move_rows / staging_rows;
            if (rr > 0) {
                move_reader_rows(page, t0, rr, (meta & META_PARTIAL) ? last_cols : TILE_WIDTH);
            }
            if (meta & META_LAST) {
                cb_push_back(cb_output_tiles, 1);  // the reader's rows of this tile have landed
            }
        }
        ++moved;
    };
    auto span_src = [&](uint32_t page, uint32_t offset) -> uint64_t { return x_acc.get_noc_addr(page, offset); };
    // sparse_write: write out every issued page whose reads have landed, in order, without waiting
    auto retire_landed = [&]() {
        if constexpr (sparse_write) {
            while (moved < k && noc.is_read_trid_flushed(staging_trid(moved))) {
                retire_page();
            }
        }
    };
    auto gather_rows_block = [&](const Segment& seg, uint32_t u0) {
        const uint32_t x_base = seg.matrix * x_matrix_pages;  // first page of x's matrix m (embedding: the table)
        for (uint32_t j = 0; j < seg.num_cols; ++j) {
            // one output tile's span reads, its pages' reserve waits and the retires (+ this RISC's moves) they trigger
            MaybeDeviceZoneScope("rg_tile_spans");
            const uint32_t c = x_base + seg.first_col + j;
            const uint32_t partial = tile_cols<last_cols>(seg.first_col + j, tensor_col_tiles) < TILE_WIDTH;
            // the tile's valid rows, staging_rows per page (the last page of a partial tile row may hold fewer)
            for (uint32_t t0 = 0; t0 < seg.block_rows; t0 += staging_rows, ++k) {
                const uint32_t rows = seg.block_rows - t0 < staging_rows ? seg.block_rows - t0 : staging_rows;
                while (moved + staging_depth <= k) {  // page k's ring slot and trid belong to page k - staging_depth
                    retire_page();
                }
                page_meta[k % staging_depth] = t0 | (rows << 8) | (t0 == 0 ? META_FIRST : 0) |
                                               (t0 + rows >= seg.block_rows ? META_LAST : 0) |
                                               (partial ? META_PARTIAL : 0);
                if constexpr (sparse_write) {
                    if (k >= staging_depth) {
                        noc_async_writes_flushed();  // page k - staging_depth's face-row writes have left its slot
                    }
                } else {
                    // free pages >= the issued-but-unpushed ones + 1  <=>  the writer has popped page k - staging_depth
                    cb_reserve_back(cb_staging, k - pushed + 1);
                }
                const uint32_t page = page_addr(k);
                volatile tt_l1_ptr uint32_t* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
                const uint32_t slots = page + header_bytes;
                dataflow_kernel_lib::set_read_trid(noc, staging_trid(k));
                for (uint32_t i = 0; i < rows; ++i) {
                    const uint32_t t = t0 + i;
                    const uint32_t land = row_off[t] & (landing_align - 1);
                    header[i] = land;  // RISC store into bytes disjoint from every span read of this page
                    noc_async_read<span_bytes>(
                        span_src(row_page[t] + c, row_off[t]), slots + i * slot_bytes + land, span_bytes);
                }
                if constexpr (sparse_write) {  // resolved while the page's reads are in flight
                    page_dst[k % staging_depth] = out_acc.get_noc_addr(u0 + j);  // output page order = unit order
                }
                push_landed();  // a page of an earlier tile may have landed meanwhile
                retire_landed();
            }
        }
    };

    auto out_slot_row = [](uint32_t slot, uint32_t t) { return slot + row_offset<face_row_bytes, face_bytes>(t); };
    // ---- gather_rows_block, direct (no staging, no moves): a sliding window of out_reader_window tiles ----
    // Tile i lands in cb_output_tiles slot i % out_depth (reserved in order), its reads tagged with its own trid;
    // retired in order: trid wait, the partial face-row tails, push. The window is the slot protocol's
    // (row_gather_common.hpp): the reader never reserves past what the lagging writer leaves free.
    constexpr uint32_t window = out_reader_window(out_depth);
    static_assert(window >= 1 && window <= out_depth);
    // before any push: the CB start (cb_output_tiles is not allocated for sparse_write)
    [[maybe_unused]] const uint32_t out_ring = direct ? get_write_ptr(cb_output_tiles) : 0;
    uint32_t d_issued = 0;   // tiles whose reads are issued
    uint32_t d_retired = 0;  // tiles pushed to the writer
    [[maybe_unused]] uint32_t d_rows[out_depth];
    [[maybe_unused]] uint32_t d_cols[out_depth];
    auto direct_trid = [](uint32_t i) { return ids_depth + 1 + (i % out_depth); };
    auto retire_direct = [&]() {
        const uint32_t i = d_retired;
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, direct_trid(i));
        if constexpr (last_cols < TILE_WIDTH) {
            if (d_cols[i % out_depth] < TILE_WIDTH) {  // after the reads landed (same RISC)
                zero_row_tails<elem_bytes, face_row_bytes, face_bytes>(
                    out_ring + (i % out_depth) * tile_bytes, 0, d_rows[i % out_depth], d_cols[i % out_depth]);
            }
        }
        cb_push_back(cb_output_tiles, 1);
        ++d_retired;
    };
    auto gather_rows_direct = [&](const Segment& seg) {
        const uint32_t x_base = seg.matrix * x_matrix_pages;
        for (uint32_t j = 0; j < seg.num_cols; ++j) {
            // one output tile's direct reads, with the window's retires (trid waits, tails, pushes) they trigger
            MaybeDeviceZoneScope("rg_direct_tile");
            const uint32_t c = x_base + seg.first_col + j;
            const uint32_t cols = tile_cols<last_cols>(seg.first_col + j, tensor_col_tiles);
            while (d_issued - d_retired >= window) {  // at most window - 1 unpushed tiles + this one reserved
                retire_direct();
            }
            cb_reserve_back(cb_output_tiles, d_issued - d_retired + 1);
            const uint32_t slot = out_ring + (d_issued % out_depth) * tile_bytes;
            d_rows[d_issued % out_depth] = seg.block_rows;
            d_cols[d_issued % out_depth] = cols;
            // the valid columns' bytes of each face-row part (whole face rows when the tile column is full)
            const uint32_t b0 = cols < FACE_WIDTH ? cols * elem_bytes : face_row_bytes;
            const uint32_t b1 =
                cols <= FACE_WIDTH ? 0 : (cols < TILE_WIDTH ? (cols - FACE_WIDTH) * elem_bytes : face_row_bytes);
            dataflow_kernel_lib::set_read_trid(noc, direct_trid(d_issued));
            for (uint32_t t = 0; t < seg.block_rows; ++t) {
                const uint32_t dst = out_slot_row(slot, t);
                noc_async_read<face_row_bytes>(span_src(row_page[t] + c, row_off[t]), dst, b0);
                if (b1) {
                    noc_async_read<face_row_bytes>(
                        span_src(row_page[t] + c, row_off[t] + face_bytes), dst + face_bytes, b1);
                }
            }
            ++d_issued;
            while (d_retired < d_issued && noc.is_read_trid_flushed(direct_trid(d_retired))) {
                retire_direct();  // hand every landed tile to the writer at once
            }
        }
    };

    // ---- schedule ----
    uint32_t fetch_u = core_first_tile;  // first unit of the next segment whose ids are not yet requested
    uint32_t first_fetch_slot = 0;
    {
        MaybeDeviceZoneScope("rg_prologue");  // the first ids reads issued (and the broadcast root's key reads)
        if (ids_bcast) {                      // the first segment's ids come from the broadcast into slot 0
            ASSERT(ids_keys >= 1 && ids_keys * ids_key_bytes <= ids_span_bytes);
            ASSERT(core_first_tile / tensor_col_tiles < ids_keys);
            if (ids_mcast.can_send()) {
                read_ids_keys();
            }
            fetch_u += segment(fetch_u).num_cols;
            first_fetch_slot = 1;
        }
        for (uint32_t slot = first_fetch_slot; slot < ids_depth && fetch_u < end; ++slot) {
            const Segment ahead = segment(fetch_u);
            fetch_ids_block(slot, ahead);
            fetch_u += ahead.num_cols;
        }
    }
    uint32_t seg_idx = 0;
    for (uint32_t u = core_first_tile; u < end; ++seg_idx) {
        const Segment seg = segment(u);
        const uint32_t slot = seg_idx % ids_depth;
        if (ids_bcast && seg_idx == 0) {
            {
                MaybeDeviceZoneScope("rg_ids_wait");  // the segment's ids land (here: the broadcast)
                broadcast_ids(ids_mcast, noc, ids_base, ids_keys * ids_key_bytes, 1);
            }
            MaybeDeviceZoneScope("rg_resolve");
            resolve_rows_block(ids_base + (u / tensor_col_tiles) * ids_key_bytes, true, seg);
        } else {
            {
                MaybeDeviceZoneScope("rg_ids_wait");  // the segment's ids land (a dependent DRAM round trip)
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, slot + 1);
            }
            MaybeDeviceZoneScope("rg_resolve");  // clamps + address math of the segment's rows (pure RISC work)
            resolve_rows_block(ids_slot_addr(slot), ids_split_read, seg);
        }
        if (fetch_u < end) {  // the freed ids slot takes the segment ids_depth ahead
            const Segment ahead = segment(fetch_u);
            fetch_ids_block(slot, ahead);
            fetch_u += ahead.num_cols;
        }
        if constexpr (direct) {
            gather_rows_direct(seg);
        } else {
            gather_rows_block(seg, u);
        }
        u += seg.num_cols;
    }

    // drain the window in issue order
    MaybeDeviceZoneScope("rg_drain");  // the last pages' / tiles' retires and the final barriers
    while (moved < k) {
        retire_page();
    }
    while (d_retired < d_issued) {
        retire_direct();
    }
    noc_async_read_barrier();  // everything is already retired; belt and braces
    if constexpr (sparse_write) {
        noc_async_write_barrier();  // the valid rows' writes have landed
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
}
