// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cat reader (op_design.md → Blocking Model). NCRISC, NoC0. One file, three program variants selected on host by
// the CT `regime` (never by a runtime branch per tile):
//
//   tile_runs  (regime 0): for each block: gather_block (mask on: gather_block_masked) -> read barrier ->
//   [partial-face-
//                          row fills] -> push
//   assemble_h (regime 1): for each block: gather_sources_block -> shift_block (rows) -> mask_partial_cols_block ->
//   push assemble_w (regime 2): for each block: aten_cat_w_compose.hpp assemble_w_block (zeros + direct / staged reads
//   ->
//                          per tile: its read transaction id retired -> NoC / RISC column copies of valid positions
//                          only) -> push
//
// The writer's store_block drains every block in every variant; it also takes part in the assembly (op_design.md perf
// lamp "Assembly placement", aten_cat_writer.cpp): the whole-face-row padding zeros of tile_runs (mask on) and
// assemble_h, and — every core holding one block (CT writer_shares) — assemble_h's odd contributions' reads and
// assemble_w's tile rows 16..31.
//
// gather_block gathers this core's output pages, block by block, straight into cb_output_tiles: output page
// g·run_out + prefix_k + i is input k's page g·run_k + i, walked incrementally by (g, k, i) with no division per tile.
// Each input tile is read into the slot it becomes (pack into the destination: no input CB). The core's pages are a
// contiguous range of the row-wise split, or (CT bank_split, perf lamp "Core placement": a DRAM output whose input
// pages sit in their output pages' banks) its DRAM column's pages of the bank-affine split (aten_cat_common.hpp
// COMMON_ARG_CLASS), so its reads and NoC1 writes stay in the bank column just west of it. The default schedule is one
// read barrier and one push per block (tile_runs_blocks); the HANDSHAKE_TILES / READ_AHEAD knobs select the trid
// pipeline (tile_runs_pipeline, perf lamps "Overlap" + "Read pipelining across barriers"; parked, measured slower).
// With the mask on (the output has tile padding across dim), tile_runs_blocks reads a tile with whole-face-row padding
// only where it holds valid data (read_masked_tile, Perf 1 "Masked-tile reads") while the writer zeroes the rest into
// the slot; the parked pipeline still reads masked tiles whole and masks after its barrier (mask_padding_block).
//
// assemble_h serves a cat along the second-last dim where some input starts or ends mid-tile. Output page
// (g·Ht + t)·Wt + j holds output rows [32t, 32t + 32) of tile column j of matrix g; every input k whose rows
// [off_k, off_k + along_k) overlap them contributes (AssembleWalker::for_each_segment, shared with the writer).
// Refinement 3 (perf lamps "Direct sub-tile reads" + "Masked-tile reads"): a contribution whose row shift is
// DRAM-congruent (source and slot offsets equal mod 64 B: every shift for 4-byte dtypes, even shifts for bf16, the
// shift-0 base included) is read straight from DRAM into its rows of the slot — only its valid face rows, and faces 1 /
// 3 only when they hold valid columns — by this kernel or, for odd-numbered contributions of a tile when every core
// holds one block, by the writer. Any other contribution's rows are read into cb_staging_tiles at their own in-tile
// offsets (a DRAM read cannot land at a non-congruent row) and shift_block copies them into the slot as face-row L1 ->
// L1 NoC self-reads (a face row is 32 / 64 B, always 16 B-congruent) after the read barrier, one copy barrier —
// except, when every core holds one block, the odd-numbered ones of <= WRITER_STAGED_ROWS rows, which the writer
// stages and RISC-copies (Perf 2, aten_cat_writer.cpp: the odd decode step's new row leaves the reader's path). The
// output's whole-face-row padding (rows >= H mod 32 of the last tile row; faces 1 / 3 when the last tile column has <=
// 16 valid columns) is zeroed by the writer (or here, ASSEMBLE_ZEROS_ON_WRITER) concurrently with the reads: no read or
// copy writes those bytes. mask_partial_cols_block zeroes the rest of the padding across dim (partial face rows) by
// RISC stores after the barriers — with writer_shares only in the rows this kernel wrote, the writer zeroing its own
// after its barrier (Refinement 5). A position is either read, copied or zeroed exactly once; a block has one read
// barrier (plus one copy barrier when it stages).
//
// assemble_w is the same walk along the last dim (op_design.md → Host geometry, ``assemble, w``): a "group" is one tile
// row (matrix·Ht + ht), output page g·Wt + t holds output columns [32t, 32t + 32) and input k's source page for source
// tile column st is g·ceil(along_k / 32) + st (inner = 1). Perf 1 (aten_cat_w_compose.hpp, where the measured win and
// the raw-API justification live): the padding and the RISC-target face rows are zeroed over the NoC first, the base
// is read straight into its fully valid face halves and every whole-face-row segment straight into its destination
// face; every other column segment is staged and moved by NoC (16 B-congruent) or by the RISC column engine, which
// writes valid positions only.
//
// Raw dataflow API for gather_block / gather_sources_block / read_masked_tile: there is no kernel-library helper that
// gathers interleaved pages into a CB, nor one that reads a sub-tile byte range of a page at an offset (op_design.md →
// API Mapping; recorded gaps: a gather_pages(cb, accessor, page_walker, n) and a read_page_range dataflow helper).
// shift_block uses dataflow_kernel_lib::local_addr (local_copy_helpers_dataflow.hpp) for the self-aimed source; the
// copy sizes vary per segment, so the single-size set_read_state / read_with_state pair does not apply. The padding
// zeros use Noc::async_write_zeros and the partial face rows dataflow_kernel_lib::fill_l1_range.
//
// CT args: [cb_output_tiles, block_tiles, tile_bytes, elem_bytes, mask_padding, regime, cb_staging_tiles,
//           staging_tiles, writer_zeros, writer_shares, cb_depth_blocks, handshake_tiles, read_ahead, bank_split,
//           TensorAccessorArgs(input spec)...]
// tile_runs  common RT: [n_inputs, Ht, Wt, valid_rows_last, valid_cols_last, grid_x, base_tiles, extra_tiles, run_out,
//                        banks, (x0, cols, base, extra, bank mask, bank count) × 2, (addr_k, run_k) × n_inputs]
// assemble_h/w common RT: [n_inputs, Ht, Wt, valid_rows_last, valid_cols_last, grid_x, base_tiles, extra_tiles,
//                          out_along_tiles, inner, total_along, (addr_k, along_k, off_k) × n_inputs]
// No unique RT args: each core derives its output-page range and walker state from its logical index
// (aten_cat_common.hpp core_assignment / from_start), so a dispatch writes no per-core record.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_common.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_w_compose.hpp"

namespace {

using namespace aten_cat;

using ReaderAssembleWalker = AssembleWalker<0>;  // the reader's common args start with the geometry

// Walker over the folded out_page axis: input k, group g, page i within input k's run of group g.
struct RunWalker {
    uint32_t n_inputs;
    uint32_t g;
    uint32_t k;
    uint32_t i;

    uint32_t addr() const {
        return get_common_arg_val<uint32_t>(tile_runs_arg::TABLE + TABLE_STRIDE * k + run_record::INPUT_ADDR);
    }
    uint32_t run() const {
        return get_common_arg_val<uint32_t>(tile_runs_arg::TABLE + TABLE_STRIDE * k + run_record::RUN_PAGES);
    }

    // Positioned at output page `start` = g·run_out + prefix_k + i.
    static RunWalker from_start(uint32_t start) {
        const uint32_t run_out = get_common_arg_val<uint32_t>(tile_runs_arg::RUN_OUT);
        const DivMod group = divmod(start, run_out);
        RunWalker w{get_common_arg_val<uint32_t>(common_arg::N_INPUTS), group.q, 0, group.r};
        while (w.i >= w.run()) {
            w.i -= w.run();
            ++w.k;
        }
        return w;
    }

    // Advance by n pages that stay inside the current run (n <= run - i).
    void advance(uint32_t n, uint32_t run_len) {
        i += n;
        if (i == run_len) {
            i = 0;
            if (++k == n_inputs) {
                k = 0;
                ++g;
            }
        }
    }

    // Advance by m pages, across runs (bank-affine split: the pages of other classes' banks are skipped).
    void step(uint32_t m) {
        i += m;
        for (uint32_t r = run(); i >= r; r = run()) {
            i -= r;
            if (++k == n_inputs) {
                k = 0;
                ++g;
            }
        }
    }
};

// gather_block: issue the reads of the core's next `extent` output pages' input tiles into consecutive slots starting
// at l1_slot (no barrier: the caller retires them — tile_runs_blocks with one read barrier, tile_runs_pipeline by
// transaction id). The pages follow `pages`: consecutive
// (contiguous split: one run segment per transfer batch) or the bank-affine class's pages (one page at a time, the
// walker skipping the other classes' pages).
template <uint32_t tile_bytes, bool split, typename InArgs>
FORCE_INLINE void gather_block(
    const InArgs& in_args, RunWalker& walker, OutPages<split, split>& pages, uint32_t l1_slot, uint32_t extent) {
    if constexpr (split) {
        for (uint32_t t = 0; t < extent; ++t) {
            const auto in_acc = TensorAccessor(in_args, walker.addr(), tile_bytes);
            if constexpr (keep(ABLATE_READS)) {
                noc_async_read_page(walker.g * walker.run() + walker.i, in_acc, l1_slot);
            }
            l1_slot += tile_bytes;
            walker.step(1 + pages.next());
        }
        return;
    }
    uint32_t filled = 0;
    while (filled < extent) {
        // One run segment: consecutive pages of one input (each in its own DRAM bank: one page per transfer).
        const uint32_t run_len = walker.run();
        const uint32_t left_in_run = run_len - walker.i;
        const uint32_t left_in_block = extent - filled;
        const uint32_t n = left_in_run < left_in_block ? left_in_run : left_in_block;
        const auto in_acc = TensorAccessor(in_args, walker.addr(), tile_bytes);
        const uint32_t src_page = walker.g * run_len + walker.i;
        for (uint32_t t = 0; t < n; ++t) {
            if constexpr (keep(ABLATE_READS)) {
                noc_async_read_page(src_page + t, in_acc, l1_slot);
            }
            l1_slot += tile_bytes;
        }
        filled += n;
        walker.advance(n, run_len);
    }
    pages.page += extent;
}

// assemble_h: where one staged source tile's rows go.
struct StagedCopy {
    uint8_t dst_tile;     // output tile index within the block (block_tiles <= 256)
    uint8_t src_pos;      // first source row inside the staged tile
    uint8_t dst_pos;      // first destination row inside the output tile
    uint8_t count;        // rows copied (1..32)
    uint8_t right_faces;  // 1 if faces 1 / 3 (columns 16..31) hold valid columns, so they are copied
};

// The staged sources of one batch: staged tile s lives at base + s·tile_bytes, records[s] says where it goes.
template <uint32_t staging_tiles>
struct StagingBatch {
    uint32_t base;
    uint32_t count;
    StagedCopy records[staging_tiles];
};

// Copy `rows` tile rows from src_row of the staged tile at src_tile_l1 to dst_row of the output slot at
// dst_tile_offset (bytes past the reserved block). A tile row r is face row r % 16 of faces 2·(r / 16) and
// 2·(r / 16) + 1; each segment keeps both the source and the destination inside one face-row run, so it is one
// contiguous self-read per face (<= 3 segments per 16-row boundary crossing on either side). The right face (columns
// 16..31) is copied only when right_faces: otherwise it is all padding, zeroed concurrently by the mask.
template <uint32_t elem_bytes>
FORCE_INLINE void copy_tile_rows(
    const Noc& noc,
    const CircularBuffer& cb,
    uint32_t src_tile_l1,
    uint32_t dst_tile_offset,
    uint32_t src_row,
    uint32_t dst_row,
    uint32_t rows,
    bool right_faces) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    UnicastEndpoint self_ep;
    const uint8_t noc_id = noc.get_noc_id();
    while (rows > 0) {
        const uint32_t src_left = FACE_DIM - (src_row % FACE_DIM);
        const uint32_t dst_left = FACE_DIM - (dst_row % FACE_DIM);
        uint32_t n = src_left < dst_left ? src_left : dst_left;
        n = n < rows ? n : rows;
        const uint32_t src =
            src_tile_l1 + (src_row / FACE_DIM) * 2 * face_bytes + (src_row % FACE_DIM) * face_row_bytes;
        const uint32_t dst =
            dst_tile_offset + (dst_row / FACE_DIM) * 2 * face_bytes + (dst_row % FACE_DIM) * face_row_bytes;
        const uint32_t n_bytes = n * face_row_bytes;
        if constexpr (keep(ABLATE_SHIFT_NOC)) {
            noc.async_read(self_ep, cb, n_bytes, dataflow_kernel_lib::local_addr(src, noc_id), {.offset_bytes = dst});
        }
        if (right_faces && keep(ABLATE_SHIFT_NOC)) {
            noc.async_read(
                self_ep,
                cb,
                n_bytes,
                dataflow_kernel_lib::local_addr(src + face_bytes, noc_id),
                {.offset_bytes = dst + face_bytes});
        }
        src_row += n;
        dst_row += n;
        rows -= n;
    }
}

// shift_block (assemble_h): issue the face-row copies of every staged source tile of the batch, then one copy barrier;
// the staging region is free again afterwards. The caller has already retired the staged tiles' DRAM reads.
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t staging_tiles>
FORCE_INLINE void shift_block(
    const Noc& noc, const CircularBuffer& cb, uint32_t l1_block, StagingBatch<staging_tiles>& batch) {
    if (batch.count == 0) {
        return;
    }
    {
        MaybeDeviceZoneScope("reader_shift_noc");  // face-row NoC self-reads and their barrier
        for (uint32_t s = 0; s < batch.count; ++s) {
            const StagedCopy& rec = batch.records[s];
            copy_tile_rows<elem_bytes>(
                noc,
                cb,
                batch.base + s * tile_bytes,
                rec.dst_tile * tile_bytes,
                rec.src_pos,
                rec.dst_pos,
                rec.count,
                rec.right_faces != 0);
        }
        noc.async_read_barrier();
    }
    batch.count = 0;
}

// Zero one tile's padding after the data that covers it has landed (the parked tile_runs pipeline): the whole-face-row
// part over the NoC, the partial-face-row part by RISC stores (disjoint bytes, so they run concurrently).
template <uint32_t elem_bytes>
FORCE_INLINE void zero_tile_padding(
    const Noc& noc,
    const CoreLocalMem<uint32_t>& slots,
    uint32_t l1_block,
    uint32_t tile_offset,
    uint32_t valid_rows,
    uint32_t valid_cols) {
    zero_tile_noc<elem_bytes>(noc, slots, tile_offset, valid_rows, valid_cols);
    fill_tile_partial_cols<elem_bytes>(l1_block + tile_offset, valid_rows, valid_cols);
}

// gather_sources_block (assemble_h): every source of the block's `extent` output tiles, one read barrier. The tile's
// contribution segments come from AssembleWalker::for_each_segment (the writer enumerates the same ones). A
// contribution's rows whose shift is DRAM-congruent (rows_congruent: every shift for 4-byte dtypes, an even one for
// bf16, the shift-0 base included) are read straight into the slot, only their valid face rows and faces
// (read_tile_rows: "Direct sub-tile reads" + "Masked-tile reads"); with writer_reads (CT writer_shares) the writer
// reads the tile's odd-numbered such contributions instead (writer_reads_contribution: the issue work is split over
// both RISCs), and stages and copies the odd-numbered non-congruent ones of <= WRITER_STAGED_ROWS rows
// (writer_stages_contribution, Perf 2: the odd decode step's new row). Any other contribution's rows go to the staging
// region at their own in-tile offsets, copied into the slot by shift_block after the barrier (flushed through
// shift_block only when the region is full). The tile's
// whole-face-row padding (zero_tile_noc) is disjoint from every read and copy (rows >= valid_rows; faces 1 / 3 when
// valid_cols <= 16, which reads and copies skip): with writer_zeros the writer issues it ("Assembly placement"),
// otherwise it is issued here and shares the barrier. tile_mask (a copy of the mask walker at the block's first tile)
// gives each output tile's valid rows / columns.
template <
    uint32_t tile_bytes,
    uint32_t elem_bytes,
    uint32_t staging_tiles,
    bool writer_zeros,
    bool writer_reads,
    typename InArgs>
FORCE_INLINE void gather_sources_block(
    const InArgs& in_args,
    ReaderAssembleWalker& w,
    MaskWalker tile_mask,
    const Noc& noc,
    const CircularBuffer& cb,
    StagingBatch<staging_tiles>& batch,
    uint32_t l1_block,
    uint32_t extent) {
    [[maybe_unused]] bool any_zeros = false;
    {
        MaybeDeviceZoneScope("reader_read_issue");  // RISC issue cost: walker, accessors, direct / staged reads, zeros
        for (uint32_t tile = 0; tile < extent; ++tile) {
            const uint32_t valid_rows = tile_mask.valid_rows();
            const uint32_t valid_cols = tile_mask.valid_cols();
            tile_mask.advance();
            const bool right_faces = valid_cols > FACE_DIM;  // faces 1 / 3 hold valid columns
            const uint32_t slot = l1_block + tile * tile_bytes;
            w.for_each_segment([&](uint32_t c,
                                   uint32_t k,
                                   uint32_t page,
                                   uint32_t src_pos,
                                   uint32_t dst_pos,
                                   uint32_t n) __attribute__((always_inline)) {  // inlined into the visitor's loop
                                                                                 // (kernels build -O2)
                const auto in_acc = TensorAccessor(in_args, ReaderAssembleWalker::addr(k), tile_bytes);
                const uint64_t src_noc = in_acc.get_noc_addr(page);
                if (rows_congruent<elem_bytes>(src_noc, slot, src_pos, dst_pos)) {
                    if (!(writer_reads && writer_reads_contribution(c))) {
                        read_tile_rows<elem_bytes>(src_noc, slot, src_pos, dst_pos, n, right_faces);
                    }
                    return;
                }
                if (writer_reads && __builtin_expect(writer_stages_contribution(c, n), 1)) {
                    return;  // the writer stages and copies it (Perf 2)
                }
                if (batch.count == staging_tiles) {  // flush: retire the reads, apply the copies, reuse the region
                    noc.async_read_barrier();
                    shift_block<tile_bytes, elem_bytes, staging_tiles>(noc, cb, l1_block, batch);
                }
                const uint32_t staged = batch.base + batch.count * tile_bytes;
                // only the contribution's rows, at their own in-tile offsets (congruent with the source page)
                read_tile_rows<elem_bytes>(src_noc, staged, src_pos, src_pos, n, right_faces);
                batch.records[batch.count++] = StagedCopy{
                    static_cast<uint8_t>(tile),
                    static_cast<uint8_t>(src_pos),
                    static_cast<uint8_t>(dst_pos),
                    static_cast<uint8_t>(n),
                    static_cast<uint8_t>(right_faces)};
            });
            if constexpr (!writer_zeros) {
                any_zeros |= zero_tile_noc<elem_bytes>(noc, cb, tile * tile_bytes, valid_rows, valid_cols);
            }
            w.advance();
        }
    }
    MaybeDeviceZoneScope("reader_read_barrier");  // the block's source reads (and zeros) landing
    noc.async_read_barrier();
    if constexpr (!writer_zeros) {
        if (any_zeros) {
            noc.write_zeros_l1_barrier();  // the read barrier on Wormhole / Blackhole (a zero is a loopback read)
        }
    }
}

// mask_partial_cols_block (assemble_h): the partial-face-row column zeros of every tile of the block (valid_cols not a
// multiple of 16) by RISC stores, after every read and copy that wrote those bytes has retired; the whole-face-row
// zeros went out with the reads (writer or gather_sources_block). Only when this kernel wrote every valid row: with
// writer_shares each RISC zeroes its own rows (Refinement 5, aten_cat_common.hpp fill_owned_partial_cols_block).
// Advances the mask walker over the block.
template <uint32_t tile_bytes, uint32_t elem_bytes>
FORCE_INLINE void mask_partial_cols_block(MaskWalker& mask, uint32_t l1_block, uint32_t extent) {
    for (uint32_t t = 0; t < extent; ++t) {
        fill_tile_partial_cols<elem_bytes>(l1_block + t * tile_bytes, mask.valid_rows(), mask.valid_cols());
        mask.advance();
    }
}

// mask_padding_block: zero the padding of every tile of the `extent` slots at l1_block that lies in the output's last
// tile row or column (after the data barrier of those slots: whole-tile reads and face-row copies wrote those bytes).
// One zero barrier per call that holds a masked tile (a read barrier on Wormhole / Blackhole: it also retires any later
// tile_runs sub-block still in flight, which is safe — those land in other slots).
// next_gap() is called after each tile and returns the output pages to skip before the next one (the bank-affine split
// skips other classes' pages; NoGap: consecutive pages).
struct NoGap {
    uint32_t operator()() const { return 0; }
};
template <uint32_t tile_bytes, uint32_t elem_bytes, typename NextGap = NoGap>
FORCE_INLINE void mask_padding_block(MaskWalker& mask, uint32_t l1_block, uint32_t extent, NextGap&& next_gap = {}) {
    Noc noc;
    const CoreLocalMem<uint32_t> slots(l1_block);
    bool any_masked = false;
    for (uint32_t t = 0; t < extent; ++t) {
        const uint32_t valid_rows = mask.valid_rows();
        const uint32_t valid_cols = mask.valid_cols();
        if (valid_rows < TILE_DIM || valid_cols < TILE_DIM) {
            zero_tile_padding<elem_bytes>(noc, slots, l1_block, t * tile_bytes, valid_rows, valid_cols);
            any_masked = true;
        }
        mask.advance();
        for (uint32_t gap = next_gap(); gap > 0; --gap) {
            mask.advance();
        }
    }
    if (any_masked) {
        noc.write_zeros_l1_barrier();
    }
}

// Masked-tile reads (tile_runs with the mask on; op_design.md perf lamp "Masked-tile reads", Perf 1 idea
// tile_runs_masked_reads, measured in perf_experiments/tile_runs_masked_reads/): a tile of the output's last tile row /
// column whose padding includes whole face rows (rows >= valid_rows, or faces 1 / 3 when valid_cols <= 16) is read only
// where it holds valid data (read_tile_rows at the same in-tile rows; faces 1 / 3 only when they hold a valid column),
// so the writer zeroes those whole face rows into the slot concurrently (disjoint bytes; aten_cat_writer.cpp
// zero_padding_block, issued before its cb_wait_front) and the reader keeps one read barrier per block; only the
// partial-face-row RISC fills (valid_cols % 16 != 0, inside valid rows) follow the barrier. Before Perf 1 every masked
// tile was read whole and its zeros (+ their own barrier) followed the read barrier. Measured (p150b, device kernel
// ns): rotary_q_15 1987 -> 1788, rotary_q_decode 2037 -> 1836, their float32 / int32 cells -11.5 .. -17.5 %,
// multi-block and bank-split masked cells -5 .. -15 %. Raw noc_async_read at a byte offset into the source page
// (read_tile_rows): no kernel-library helper reads a sub-tile range of a page (recorded gap read_page_range — a
// capability gap). The legality needs no per-tile check: source and destination sit at the same in-tile offset (shift
// 0), the slot is the CB base (DRAM-aligned) plus a multiple of tile_bytes, a DRAM page is DRAM-aligned and an L1 page
// 16 B-aligned; every segment is a multiple of face_row_bytes. A fully valid tile, or one whose only padding is partial
// face rows, is read whole. Returns whether the tile needs the post-barrier partial-face-row fill.
template <uint32_t tile_bytes, uint32_t elem_bytes, typename Acc>
FORCE_INLINE bool read_masked_tile(const Acc& in_acc, uint32_t page, const MaskWalker& mask, uint32_t slot) {
    const uint32_t valid_rows = mask.valid_rows();
    const uint32_t valid_cols = mask.valid_cols();
    if (valid_rows == TILE_DIM && valid_cols > FACE_DIM) {  // every byte but partial columns is data: whole tile
        if constexpr (keep(ABLATE_READS)) {
            noc_async_read_page(page, in_acc, slot);
        }
        return valid_cols != TILE_DIM;
    }
    read_tile_rows<elem_bytes>(in_acc.get_noc_addr(page), slot, 0, 0, valid_rows, valid_cols > FACE_DIM);
    return (valid_cols % FACE_DIM) != 0;
}

// gather_block_masked: gather_block for a mask-on program, each tile through read_masked_tile, the mask walker advanced
// in step with the pages (the bank-affine split's gaps included). Returns whether any tile of the block needs a
// partial-face-row fill.
template <uint32_t tile_bytes, uint32_t elem_bytes, bool split, typename InArgs>
FORCE_INLINE bool gather_block_masked(
    const InArgs& in_args,
    RunWalker& walker,
    OutPages<split, split>& pages,
    MaskWalker& mask,
    uint32_t l1_block,
    uint32_t extent) {
    bool any_partial = false;
    if constexpr (split) {
        for (uint32_t t = 0; t < extent; ++t) {
            const auto in_acc = TensorAccessor(in_args, walker.addr(), tile_bytes);
            any_partial |= read_masked_tile<tile_bytes, elem_bytes>(
                in_acc, walker.g * walker.run() + walker.i, mask, l1_block + t * tile_bytes);
            const uint32_t gap = pages.next();
            walker.step(1 + gap);
            mask.advance();
            for (uint32_t g = gap; g > 0; --g) {
                mask.advance();
            }
        }
        return any_partial;
    }
    uint32_t filled = 0;
    while (filled < extent) {
        const uint32_t run_len = walker.run();
        const uint32_t left_in_run = run_len - walker.i;
        const uint32_t left_in_block = extent - filled;
        const uint32_t n = left_in_run < left_in_block ? left_in_run : left_in_block;
        const auto in_acc = TensorAccessor(in_args, walker.addr(), tile_bytes);
        const uint32_t src_page = walker.g * run_len + walker.i;
        for (uint32_t t = 0; t < n; ++t) {
            any_partial |= read_masked_tile<tile_bytes, elem_bytes>(
                in_acc, src_page + t, mask, l1_block + (filled + t) * tile_bytes);
            mask.advance();
        }
        filled += n;
        walker.advance(n, run_len);
    }
    pages.page += extent;
    return any_partial;
}

// The post-barrier partial-face-row fills of a masked block (RISC stores; fill_tile_partial_cols is a no-op on a tile
// whose valid_cols is a multiple of 16). mask / pages: copies at the block's first tile.
template <uint32_t tile_bytes, uint32_t elem_bytes, bool split>
FORCE_INLINE void fill_partial_block(
    MaskWalker mask, OutPages<split, split> pages, uint32_t l1_block, uint32_t extent) {
    for (uint32_t t = 0; t < extent; ++t) {
        fill_tile_partial_cols<elem_bytes>(l1_block + t * tile_bytes, mask.valid_rows(), mask.valid_cols());
        mask.advance();
        for (uint32_t gap = pages.next(); gap > 0; --gap) {
            mask.advance();
        }
    }
}

// tile_runs_blocks: the default schedule (HANDSHAKE_TILES = BLOCK_TILES, READ_AHEAD = 1): per block of block_tiles
// output pages, reserve, gather (gather_block; with the mask on gather_block_masked: masked-tile reads, the writer
// zeroes the whole-face-row padding), one read barrier, the partial-face-row fills (mask on, when the block has any),
// push — nominal block_tiles per reserve / push (CB ring-wrap invariant), only `extent` tiles move.
template <
    uint32_t tile_bytes,
    uint32_t elem_bytes,
    uint32_t block_tiles,
    bool mask_padding,
    bool split,
    typename InArgs>
FORCE_INLINE void tile_runs_blocks(
    const InArgs& in_args, RunWalker& walker, MaskWalker& mask, OutPages<split, split> pages, uint32_t cb_id) {
    for (uint32_t remaining = pages.tiles; remaining > 0;) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;  // ragged last block
        {
            MaybeDeviceZoneScope("reader_reserve");  // back-pressure: the writer has not popped a block yet
            cb_reserve_back(cb_id, block_tiles);
        }
        const uint32_t l1_block = get_write_ptr(cb_id);
        if constexpr (mask_padding) {
            const MaskWalker block_mask = mask;  // the block's first tile, for the post-barrier pass
            const OutPages<split, split> block_pages = pages;
            bool any_partial;
            {
                MaybeDeviceZoneScope("reader_read_issue");  // RISC issue cost of the block's (valid-row) reads
                any_partial =
                    gather_block_masked<tile_bytes, elem_bytes, split>(in_args, walker, pages, mask, l1_block, extent);
            }
            {
                MaybeDeviceZoneScope("reader_read_barrier");  // the block's reads landing (DRAM / NoC latency)
                noc_async_read_barrier();
            }
            if (any_partial) {
                MaybeDeviceZoneScope("reader_mask");  // partial-face-row RISC fills
                fill_partial_block<tile_bytes, elem_bytes, split>(block_mask, block_pages, l1_block, extent);
            }
        } else {
            {
                MaybeDeviceZoneScope("reader_read_issue");  // RISC issue cost of the block's page reads
                gather_block<tile_bytes>(in_args, walker, pages, l1_block, extent);
            }
            {
                MaybeDeviceZoneScope("reader_read_barrier");  // the block's reads landing (DRAM / NoC latency)
                noc_async_read_barrier();
            }
        }
        cb_push_back(cb_id, block_tiles);
        remaining -= extent;
    }
}

// tile_runs_pipeline (op_design.md perf lamps "Overlap" + "Read pipelining across barriers"): this core's output pages,
// block by block (block_tiles pages per CB block, cb_depth_blocks blocks in cb_output_tiles), as sub-blocks of
// handshake_tiles pages. Each sub-block's reads carry their own transaction id (catalog trid_double_issue); up to
// read_ahead sub-blocks are in flight at once, across sub-block and block boundaries. Sub-blocks retire in issue
// order — a per-id barrier, then mask_padding_block (CT mask_padding), then the push — so the writer starts on a
// sub-block while later ones are still in flight. (handshake_tiles = block_tiles with read_ahead = 1, the default,
// compiles tile_runs_blocks instead.)
//
// CB accounting: block j occupies slots [(j mod cb_depth_blocks)·block_tiles, +block_tiles) of the ring at ring_base,
// and its sub-blocks' pushes sum to the nominal block_tiles (the last one pushes the rest), so the CB write pointer
// stays block-aligned and equals the slot of the oldest sub-block in flight. Issued-but-unpushed sub-blocks sit
// ahead of the write pointer, so a sub-block reserves the in-flight pages plus its own; while that is not reservable
// the oldest in-flight sub-block is retired first (the writer may be waiting on it: no deadlock for any read_ahead).
template <
    uint32_t tile_bytes,
    uint32_t elem_bytes,
    uint32_t block_tiles,
    uint32_t cb_depth_blocks,
    uint32_t handshake_tiles,
    uint32_t read_ahead,
    bool mask_padding,
    bool split,
    typename InArgs>
FORCE_INLINE void tile_runs_pipeline(
    const InArgs& in_args,
    RunWalker& walker,
    MaskWalker& mask,
    OutPages<split, split> pages,
    uint32_t cb_id,
    uint32_t ring_base) {
    static_assert(read_ahead >= 1 && read_ahead <= NOC_MAX_TRANSACTION_ID, "aten_cat: transaction ids 1..15");
    static_assert(handshake_tiles >= 1 && handshake_tiles <= block_tiles, "aten_cat: a sub-block lies in one block");
    struct InFlight {
        uint32_t slot;   // L1 address of the sub-block's first slot
        uint32_t tiles;  // pages read
        uint32_t span;   // pages pushed (a block's last sub-block: the rest of the nominal block)
    };
    InFlight ring[read_ahead];
    const Noc noc;
    uint32_t oldest = 0;     // ring index of the oldest in-flight sub-block; ring index i carries trid i + 1
    uint32_t next = 0;       // ring index of the next sub-block to issue
    uint32_t in_flight = 0;  // sub-blocks issued and not yet pushed
    uint32_t in_flight_pages = 0;
    [[maybe_unused]] OutPages<split, split> mask_pages = pages;  // the pages the mask walker follows, in retire order
    auto retire = [&]() __attribute__((always_inline)) {
        const InFlight& f = ring[oldest];
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, oldest + 1);
        if constexpr (mask_padding) {
            mask_padding_block<tile_bytes, elem_bytes>(
                mask, f.slot, f.tiles, [&]() __attribute__((always_inline)) { return mask_pages.next(); });
        }
        cb_push_back(cb_id, f.span);
        in_flight_pages -= f.span;
        --in_flight;
        oldest = oldest + 1 == read_ahead ? 0 : oldest + 1;
    };

    uint32_t remaining = pages.tiles;
    uint32_t block_slot = ring_base;
    uint32_t ring_block = 0;
    while (remaining > 0) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;  // ragged last block
        for (uint32_t done = 0; done < extent;) {
            const uint32_t n = extent - done < handshake_tiles ? extent - done : handshake_tiles;
            const uint32_t span = done + n == extent ? block_tiles - done : n;
            if (in_flight == read_ahead) {  // the next id is the oldest's: retire its sub-block first
                retire();
            }
            while (in_flight > 0 && !cb_pages_reservable_at_back(cb_id, in_flight_pages + span)) {
                retire();
            }
            cb_reserve_back(cb_id, in_flight_pages + span);
            const uint32_t slot = block_slot + done * tile_bytes;
            dataflow_kernel_lib::set_read_trid(noc, next + 1);
            gather_block<tile_bytes>(in_args, walker, pages, slot, n);
            ring[next] = InFlight{slot, n, span};
            next = next + 1 == read_ahead ? 0 : next + 1;
            ++in_flight;
            in_flight_pages += span;
            done += n;
        }
        remaining -= extent;
        if (++ring_block == cb_depth_blocks) {
            ring_block = 0;
            block_slot = ring_base;
        } else {
            block_slot += block_tiles * tile_bytes;
        }
    }
    while (in_flight > 0) {
        retire();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(reader_ct::CB_OUTPUT_TILES);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(reader_ct::BLOCK_TILES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(reader_ct::TILE_BYTES);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(reader_ct::ELEM_BYTES);
    constexpr uint32_t mask_padding = get_compile_time_arg_val(reader_ct::MASK_PADDING);
    constexpr uint32_t variant = get_compile_time_arg_val(reader_ct::REGIME);
    constexpr uint32_t cb_staging_tiles = get_compile_time_arg_val(reader_ct::CB_STAGING_TILES);
    constexpr uint32_t staging_tiles = get_compile_time_arg_val(reader_ct::STAGING_TILES);
    // the writer issues the whole-face-row padding zeros (assemble_h; tile_runs with the mask on: see tile_runs_blocks)
    constexpr bool writer_zeros = get_compile_time_arg_val(reader_ct::WRITER_ZEROS) != 0;
    // assemble, every core holding one block: the writer shares each tile's assembly (assemble_h: it reads the odd
    // contributions; assemble_w: it assembles tile rows 16..31 and writes each tile as soon as it is done)
    constexpr bool writer_shares = get_compile_time_arg_val(reader_ct::WRITER_SHARES) != 0;
    // tile_runs: cb_output_tiles depth in blocks
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(reader_ct::CB_DEPTH_BLOCKS);
    // tile_runs: pages per reader -> writer push
    constexpr uint32_t handshake_tiles = get_compile_time_arg_val(reader_ct::HANDSHAKE_TILES);
    constexpr uint32_t read_ahead = get_compile_time_arg_val(reader_ct::READ_AHEAD);   // tile_runs: trids in flight
    constexpr bool bank_split = get_compile_time_arg_val(reader_ct::BANK_SPLIT) != 0;  // tile_runs: bank-affine split
    constexpr auto in_args = TensorAccessorArgs<reader_ct::COUNT>();
    static_assert(tile_bytes == TILE_DIM * TILE_DIM * elem_bytes, "aten_cat: a page is one 32x32 tile");
    static_assert(
        variant == regime::TILE_RUNS || variant == regime::ASSEMBLE_H || variant == regime::ASSEMBLE_W,
        "aten_cat: unknown reader regime");
    static_assert(block_tiles <= 256 && staging_tiles >= 1, "aten_cat: staging records pack the tile index in 8 bits");
    static_assert(
        variant != regime::ASSEMBLE_W || block_tiles <= wcompose::MAX_BLOCK_TILES,
        "aten_cat: assemble_w gives each tile of a block its own read transaction id");
    static_assert(variant == regime::TILE_RUNS || !bank_split, "aten_cat: the bank-affine split serves tile_runs");
    // tile_runs with the mask on: the default schedule reads masked tiles' valid rows only and the writer zeroes the
    // rest (CT writer_zeros); the parked pipeline reads them whole and masks itself, so the writer must not zero
    static_assert(
        variant != regime::TILE_RUNS || mask_padding == 0 ||
            writer_zeros == (handshake_tiles == block_tiles && read_ahead == 1),
        "aten_cat: tile_runs masked reads need the writer's zeros, the pipeline excludes them");
    static_assert(!writer_shares || variant != regime::TILE_RUNS, "aten_cat: writer_shares serves assemble");

    if constexpr (variant == regime::TILE_RUNS) {
        // No per-core runtime args: the core's pages derive from its logical index (contiguous or bank-affine split).
        const auto pages = out_pages<0, bank_split, bank_split>();
        RunWalker walker = RunWalker::from_start(pages.page);
        MaskWalker mask{};
        if constexpr (mask_padding) {
            mask = MaskWalker::from_start<0>(pages.page);
        }
        if constexpr (handshake_tiles == block_tiles && read_ahead == 1) {
            tile_runs_blocks<tile_bytes, elem_bytes, block_tiles, mask_padding != 0>(
                in_args, walker, mask, pages, cb_output_tiles);
        } else {
            MaybeDeviceZoneScope("reader_pipeline");  // parked trid pipeline: whole span (per-sub-block zones
                                                      // would exhaust the profiler's marker budget)
            // The ring starts at the CB's base: nothing has been pushed yet, so the write pointer is there.
            tile_runs_pipeline<
                tile_bytes,
                elem_bytes,
                block_tiles,
                cb_depth_blocks,
                handshake_tiles,
                read_ahead,
                mask_padding != 0>(in_args, walker, mask, pages, cb_output_tiles, get_write_ptr(cb_output_tiles));
        }
    } else if constexpr (variant == regime::ASSEMBLE_W) {
        // aten_cat_w_compose.hpp: zeros first, direct base reads, staged column segments (NoC / RISC column engine),
        // valid positions only; with writer_shares this kernel owns tile rows 0..15 and pushes tile by tile
        const CoreAssignment assignment = core_assignment<0>();  // no per-core runtime args: from the core index
        const uint32_t core_tiles = assignment.tiles;
        MaskWalker mask = MaskWalker::from_start<0>(assignment.start);
        const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
        ReaderAssembleWalker walker = ReaderAssembleWalker::from_start(assignment.start);
        const Noc noc;
        constexpr uint32_t row_hi = writer_shares ? FACE_DIM : TILE_DIM;  // the writer assembles rows 16..31
        wcompose::WBatch<staging_tiles> batch;
        wcompose::init_batch<tile_bytes, elem_bytes, staging_tiles, 0, row_hi>(
            noc, batch, get_write_ptr(cb_staging_tiles));
        uint32_t remaining = core_tiles;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;  // ragged last block
            {
                MaybeDeviceZoneScope("reader_reserve");  // back-pressure: the writer has not popped a block yet
                cb_reserve_back(cb_output_tiles, block_tiles);
            }
            const uint32_t l1_block = get_write_ptr(cb_output_tiles);
            // zones w_read_issue / w_consume (per tile: w_tile_wait / w_shift_noc / w_shift_risc) inside
            if constexpr (writer_shares) {
                // each tile is pushed as soon as its copies are done (the writer writes it while later tiles
                // assemble); the pushes sum to the nominal block_tiles
                wcompose::assemble_w_block<tile_bytes, elem_bytes, staging_tiles, 0, row_hi>(
                    in_args, walker, mask, noc, batch, l1_block, extent, [&](uint32_t) __attribute__((always_inline)) {
                        cb_push_back(cb_output_tiles, 1);
                    });
                if (block_tiles > extent) {
                    cb_push_back(cb_output_tiles, block_tiles - extent);
                }
            } else {
                wcompose::assemble_w_block<tile_bytes, elem_bytes, staging_tiles, 0, row_hi>(
                    in_args, walker, mask, noc, batch, l1_block, extent);
                cb_push_back(cb_output_tiles, block_tiles);
            }
            for (uint32_t t = 0; t < extent; ++t) {
                mask.advance();
            }
            remaining -= extent;
        }
    } else {                                                     // assemble_h
        const CoreAssignment assignment = core_assignment<0>();  // no per-core runtime args: from the core index
        const uint32_t core_tiles = assignment.tiles;
        MaskWalker mask = MaskWalker::from_start<0>(assignment.start);
        const CircularBuffer cb(cb_output_tiles);
        const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
        ReaderAssembleWalker walker = ReaderAssembleWalker::from_start(assignment.start);
        // cb_staging_tiles is reader-private scratch (DRAM reads in, face-row copies out, both in this kernel): no
        // reserve / push handshake, the region is addressed from the CB's base.
        StagingBatch<staging_tiles> batch;
        batch.base = get_write_ptr(cb_staging_tiles);
        batch.count = 0;
        Noc noc;
        uint32_t remaining = core_tiles;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;  // ragged last block
            {
                MaybeDeviceZoneScope("reader_reserve");  // back-pressure: the writer has not popped a block yet
                cb_reserve_back(cb_output_tiles, block_tiles);
            }
            const uint32_t l1_block = get_write_ptr(cb_output_tiles);
            // zones reader_read_issue / reader_read_barrier inside
            gather_sources_block<tile_bytes, elem_bytes, staging_tiles, writer_zeros, writer_shares>(
                in_args, walker, mask, noc, cb, batch, l1_block, extent);
            // zone reader_shift_noc inside
            shift_block<tile_bytes, elem_bytes, staging_tiles>(noc, cb, l1_block, batch);
            {
                MaybeDeviceZoneScope("reader_mask");  // partial-face-row RISC fills (whole face rows: with the reads)
                if constexpr (writer_shares) {
                    // Refinement 5: only the rows this kernel wrote — the writer zeroes its own after its barrier
                    // (aten_cat_common.hpp fill_owned_partial_cols_block; out of line, only with partial face rows)
                    if (mask.valid_cols_last % FACE_DIM != 0) {
                        fill_owned_partial_cols_block<tile_bytes, elem_bytes, 0, false>(
                            in_args, assignment.start + block_idx * block_tiles, mask, l1_block, extent);
                    }
                    for (uint32_t t = 0; t < extent; ++t) {
                        mask.advance();
                    }
                } else {
                    mask_partial_cols_block<tile_bytes, elem_bytes>(mask, l1_block, extent);
                }
            }
            cb_push_back(cb_output_tiles, block_tiles);
            remaining -= extent;
        }
    }
}
