// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cat writer — store_block (op_design.md → Blocking Model), shared by every regime. BRISC, NoC1.
//
// Drains cb_output_tiles block by block into this core's contiguous range of output pages: one cb_wait_front per
// sub-block of handshake_tiles pages (tile_runs, op_design.md perf lamp "Overlap": the reader pushes each sub-block as
// its transaction id retires, so the first pages are written while later ones are still being read; assemble: one
// sub-block = the block), one whole-tile write per actual page, one writes-flushed before the block's pop, one write
// barrier per kernel.
//
// op_design.md perf lamp "Assembly placement" (CT, host knobs ASSEMBLE_SPLIT_READS / ASSEMBLE_ZEROS_ON_WRITER /
// ASSEMBLE_W_SPLIT): before waiting for a block, the writer works on the slots the reader is filling — the front of the
// CB, whose previous block's writes were flushed before its pop:
//   - zero_padding (tile_runs with the mask on — Perf 1 "Masked-tile reads": the reader reads masked tiles' valid rows
//     only — and assemble_h): it zeroes the tiles' whole-face-row padding (aten_cat::zero_tile_noc), its mask walker
//     following the core's pages (the bank-affine split's gaps included);
//   - writer_shares, assemble_h: it reads the odd-numbered direct (DRAM-congruent) contributions of each output tile
//     (aten_cat::writer_reads_contribution; the reader skips exactly those), so the reads' issue work is split over
//     both data-movement RISCs (catalog split_reader: the reader of an assembled tile is issue-bound); and (Perf 2,
//     perf_experiments/decode_critical_issue) it stages the odd-numbered NON-congruent contributions of <=
//     WRITER_STAGED_ROWS rows (aten_cat::writer_stages_contribution: the odd decode step's new row) into the second
//     block of cb_output_tiles — never reserved on a one-block core — and copies them into the slot by RISC loads /
//     stores after its own read barrier, before it waits for the reader (split_reads_block / copy_staged_rows), so
//     the reader's staged read, NoC self-copy and second barrier leave the odd step's critical path (measured in the
//     op, zones compiled out, 3 alternated runs: kv_append_decode_odd 1909 -> 1745 ns, phi2_kv_decode_odd 3039 ->
//     2797; the even step, the L1-output cell, float32 / int32 and paged_kv_64 flat);
//   - writer_shares, assemble_w (Perf 1, aten_cat_w_compose.hpp): it assembles tile rows 16..31 of every tile of its
//     (single) block while the reader assembles rows 0..15, staging into faces 2 / 3 of the reader's staging region,
//     and writes each tile as soon as its own rows are done and the reader has pushed it (the reader pushes tile by
//     tile), so the block's writes start after its first tile instead of colliding in one burst across the grid.
// The bytes it writes are disjoint from everything the reader writes into those slots (each contribution's valid rows
// go to exactly one RISC; zeros cover rows >= valid_rows and faces 1 / 3 when they hold no valid column, which reads
// and copies skip; assemble_w's rows are split by face half). A tile row's partial-column zeros (valid_cols not a
// multiple of 16) are written by the RISC that wrote the row's data, after its own barrier: a sub-tile read or a
// face-row copy carries the source's padding columns into those bytes (Refinement 5, aten_cat_common.hpp
// fill_owned_partial_cols_block — the reader used to zero every valid row, unordered with this kernel's reads / copies,
// and the inputs' padding leaked into the output's). Its reads and zeros are retired after the wait, before the block
// is written — or before the wait when it has staged rows to copy or the output has partial face rows. The CB's
// pointers stay single-producer / single-consumer.
//
// Raw dataflow API for store_block, no kernel-library helper: there is no helper that writes CB pages to interleaved
// pages (op_design.md → API Mapping; recorded gap: a store_pages(cb, accessor, start, n) dataflow helper).
// Raw RISC L1 loads / stores for copy_staged_rows (Perf 2): no kernel-library helper copies tile rows between two L1
// tiles; the NoC self-copy it replaces (dataflow_kernel_lib::local_addr + Noc::async_read, the reader's shift_block)
// costs a second read barrier, and a one- or two-row copy is 8-32 words (measured: 8 batched loads then 8 stores per
// face row, 42 cycles for a bf16 tile row vs 151 with each store waiting on its load).
//
// CT args: [cb_output_tiles, block_tiles, tile_bytes, elem_bytes, zero_padding, writer_shares, handshake_tiles,
//           bank_split, bank_nocs, regime, cb_staging_tiles, staging_tiles, TensorAccessorArgs(output)...,
//           TensorAccessorArgs(input spec)...]
// Common RT args: [out_addr] + the reader's common args (geometry, core split, per-input table)
// No unique RT args: the output-page range and the walker state derive from the core's logical index
// (aten_cat_common.hpp core_assignment / from_start).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_common.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_w_compose.hpp"

namespace {

using namespace aten_cat;

constexpr uint32_t READER_ARGS = writer_arg::READER_BASE;  // the reader's common args follow out_addr
using WriterAssembleWalker = AssembleWalker<READER_ARGS>;

// store_block: the block's `extent` slots from l1_slot to the core's next `extent` output pages (`pages`: consecutive,
// or the bank-affine class's pages), each sub-block of handshake_tiles pages written as soon as the reader has pushed
// it (the first wait is the caller's), flushed before the caller pops. bank_nocs (tile_runs, perf lamp "Core
// placement"): a page in the core's own DRAM column goes west on this kernel's NoC (NoC1), any other east on the other
// NoC (dynamic NoC mode), so no write wraps around the row.
template <uint32_t tile_bytes, uint32_t handshake_tiles, bool bank_nocs, typename Pages, typename OutAcc>
FORCE_INLINE void store_block(
    const OutAcc& out_acc, uint32_t cb_id, Pages& pages, uint32_t l1_slot, uint32_t first, uint32_t extent) {
    uint32_t t = 0;
    {
        MaybeDeviceZoneScope("writer_write_issue");  // RISC issue cost of the block's page writes (+ sub-block waits)
        for (uint32_t ready = first;;) {
            for (; t < ready; ++t) {
                if constexpr (!keep(ABLATE_WRITES)) {
                } else if constexpr (bank_nocs) {
                    const uint8_t noc = pages.near_bank() ? noc_index : 1 - noc_index;
                    noc_async_write_page(pages.page, out_acc, l1_slot, 0, 0, noc);
                } else {
                    noc_async_write_page(pages.page, out_acc, l1_slot);
                }
                pages.next();
                l1_slot += tile_bytes;
            }
            if (ready == extent) {
                break;
            }
            ready = extent - ready < handshake_tiles ? extent : ready + handshake_tiles;
            cb_wait_front(cb_id, ready);
        }
    }
    MaybeDeviceZoneScope("writer_flush");  // the block's writes leaving L1 (the slots may be popped after)
    noc_async_writes_flushed();
    if constexpr (bank_nocs) {
        noc_async_writes_flushed(1 - noc_index);
    }
}

// Where one of the writer's staged source tiles' rows go (writer_stages_contribution, Perf 2).
struct StagedRows {
    uint8_t dst_tile;     // output tile index within the block
    uint8_t src_pos;      // first source row inside the staged tile
    uint8_t dst_pos;      // first destination row inside the output tile
    uint8_t count;        // rows (1..WRITER_STAGED_ROWS)
    uint8_t right_faces;  // faces 1 / 3 hold valid columns, so they are copied
};

// The writer's staged contributions of a block: staged tile s at base + s·tile_bytes (the second block of
// cb_output_tiles, never reserved on a one-block core), records[s] says where its rows go.
template <uint32_t slots>
struct WriterStaging {
    uint32_t base;
    uint32_t count;
    StagedRows records[slots];
};

// One face row (face_row_bytes / 4 words) by RISC: each group of 8 loads before its 8 stores (one L1 load latency per
// group, not per word); the asm barriers keep the loads ahead of the stores and the stores ahead of what follows.
template <uint32_t words>
FORCE_INLINE void copy_face_row(uint32_t src, uint32_t dst) {
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
    tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 2
    for (uint32_t b = 0; b < words; b += 8) {
        uint32_t w0 = s[b + 0], w1 = s[b + 1], w2 = s[b + 2], w3 = s[b + 3];
        uint32_t w4 = s[b + 4], w5 = s[b + 5], w6 = s[b + 6], w7 = s[b + 7];
        asm volatile("" : "+r"(w0), "+r"(w1), "+r"(w2), "+r"(w3), "+r"(w4), "+r"(w5), "+r"(w6), "+r"(w7)::"memory");
        d[b + 0] = w0;
        d[b + 1] = w1;
        d[b + 2] = w2;
        d[b + 3] = w3;
        d[b + 4] = w4;
        d[b + 5] = w5;
        d[b + 6] = w6;
        d[b + 7] = w7;
    }
    asm volatile("" ::: "memory");
}

// copy_staged_rows: every staged record's rows from its staged tile into its output slot (the left face row, and the
// right one when right_faces), then the records are dropped. The caller retired the staged reads with a read barrier
// (which invalidates the L1 cache). Face rows are 32 / 64 B and aligned on both sides, so no store shares a 16 B word
// with any in-flight transfer (every other byte of those rows' face is another contribution's or padding).
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t slots>
__attribute__((noinline)) void copy_staged_rows(WriterStaging<slots>& ws, uint32_t l1_block) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    for (uint32_t s = 0; s < ws.count; ++s) {
        const StagedRows& r = ws.records[s];
        const uint32_t src_tile = ws.base + s * tile_bytes;
        const uint32_t dst_tile = l1_block + r.dst_tile * tile_bytes;
        for (uint32_t i = 0; i < r.count; ++i) {
            const uint32_t src = src_tile + tile_row_offset<elem_bytes>(r.src_pos + i);
            const uint32_t dst = dst_tile + tile_row_offset<elem_bytes>(r.dst_pos + i);
            if constexpr (keep(ABLATE_SHIFT_RISC)) {
                copy_face_row<face_row_bytes / 4>(src, dst);
                if (r.right_faces) {
                    copy_face_row<face_row_bytes / 4>(src + face_bytes, dst + face_bytes);
                }
            }
        }
    }
    ws.count = 0;
}

// Stage one writer_stages_contribution (rows [src_pos, src_pos + n) of the source page at src_noc for output tile
// `tile`, landing at dst_pos) into the next slot of ws, flushing ws first when it is full. Out of line: the even decode
// step (and every all-congruent cat) never stages, and keeping this off the inlined visitor keeps its hot path compact.
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t slots>
__attribute__((noinline)) void stage_rows(
    WriterStaging<slots>& ws,
    uint32_t l1_block,
    uint64_t src_noc,
    uint32_t tile,
    uint32_t src_pos,
    uint32_t dst_pos,
    uint32_t n,
    bool right_faces) {
    if (ws.count == slots) {  // flush: retire the staged reads, copy, reuse the slots
        noc_async_read_barrier();
        copy_staged_rows<tile_bytes, elem_bytes, slots>(ws, l1_block);
    }
    // only the contribution's rows, at their own in-tile offsets (congruent with the source page)
    read_tile_rows<elem_bytes>(src_noc, ws.base + ws.count * tile_bytes, src_pos, src_pos, n, right_faces);
    ws.records[ws.count++] = StagedRows{
        static_cast<uint8_t>(tile),
        static_cast<uint8_t>(src_pos),
        static_cast<uint8_t>(dst_pos),
        static_cast<uint8_t>(n),
        static_cast<uint8_t>(right_faces)};
}

// split_reads_block: the writer's share of the block's direct reads (assemble_h) into the slots at l1_block, and its
// staged reads (writer_stages_contribution) into ws (flushed — read barrier, copies — only when ws is full, which a
// two-input seam never reaches: one per output tile). tile_mask is a copy of the mask walker at the block's first tile.
// Returns whether a read was issued.
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t slots, typename InArgs>
FORCE_INLINE bool split_reads_block(
    const InArgs& in_args,
    WriterAssembleWalker& w,
    MaskWalker tile_mask,
    uint32_t l1_block,
    uint32_t extent,
    WriterStaging<slots>& ws) {
    bool any = false;
    for (uint32_t tile = 0; tile < extent; ++tile) {
        const bool right_faces = tile_mask.valid_cols() > FACE_DIM;
        tile_mask.advance();
        const uint32_t slot = l1_block + tile * tile_bytes;
        w.for_each_segment([&](uint32_t c, uint32_t k, uint32_t page, uint32_t src_pos, uint32_t dst_pos, uint32_t n)
                               __attribute__((always_inline)) {  // inlined into the visitor's loop (kernels build -O2)
                                   if (!writer_reads_contribution(c)) {
                                       return;
                                   }
                                   const auto in_acc =
                                       TensorAccessor(in_args, WriterAssembleWalker::addr(k), tile_bytes);
                                   const uint64_t src_noc = in_acc.get_noc_addr(page);
                                   if (rows_congruent<elem_bytes>(src_noc, slot, src_pos, dst_pos)) {
                                       read_tile_rows<elem_bytes>(src_noc, slot, src_pos, dst_pos, n, right_faces);
                                       any = true;
                                       return;
                                   }
                                   if (__builtin_expect(writer_stages_contribution(c, n), 0)) {
                                       stage_rows<tile_bytes, elem_bytes, slots>(
                                           ws, l1_block, src_noc, tile, src_pos, dst_pos, n, right_faces);
                                       any = true;
                                   }  // else: the reader stages it
                               });
        w.advance();
    }
    return any;
}

// zero_padding_block: the whole-face-row padding of the block's `extent` output tiles in the slots at l1_block. mask /
// pages: copies of the mask walker and the core's page walker at the block's first tile (the page walker's gaps — the
// tile_runs bank-affine split skips the other class's pages — advance the mask in step). Returns whether a zero was
// issued.
template <uint32_t tile_bytes, uint32_t elem_bytes, typename Pages>
FORCE_INLINE bool zero_padding_block(const Noc& noc, MaskWalker mask, Pages pages, uint32_t l1_block, uint32_t extent) {
    const CoreLocalMem<uint32_t> slots(l1_block);
    bool any = false;
    for (uint32_t t = 0; t < extent; ++t) {
        any |= zero_tile_noc<elem_bytes>(noc, slots, t * tile_bytes, mask.valid_rows(), mask.valid_cols());
        mask.advance();
        for (uint32_t gap = pages.next(); gap > 0; --gap) {
            mask.advance();
        }
    }
    return any;
}

// Advance the mask walker and its page walker past a block of `extent` pages (gaps included).
template <typename Pages>
FORCE_INLINE void advance_block(MaskWalker& mask, Pages& pages, uint32_t extent) {
    for (uint32_t t = 0; t < extent; ++t) {
        mask.advance();
        for (uint32_t gap = pages.next(); gap > 0; --gap) {
            mask.advance();
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(writer_ct::CB_OUTPUT_TILES);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(writer_ct::BLOCK_TILES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(writer_ct::TILE_BYTES);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(writer_ct::ELEM_BYTES);
    // the writer zeroes the block's whole-face-row padding before it waits (tile_runs with the mask on: the reader
    // reads masked tiles' valid rows only; assemble_h: ASSEMBLE_ZEROS_ON_WRITER)
    constexpr bool zero_padding = get_compile_time_arg_val(writer_ct::ZERO_PADDING) != 0;
    // assemble, every core holding one block: the writer shares each tile's assembly (assemble_h: the odd
    // contributions' reads; assemble_w: tile rows 16..31, each tile written as soon as it is done)
    constexpr bool writer_shares = get_compile_time_arg_val(writer_ct::WRITER_SHARES) != 0;
    // pages per reader push (tile_runs: "Overlap")
    constexpr uint32_t handshake_tiles = get_compile_time_arg_val(writer_ct::HANDSHAKE_TILES);
    // tile_runs with a DRAM output (perf lamp "Core placement", aten_cat_common.hpp COMMON_ARG_CLASS): bank_split, the
    // pages follow the bank-affine split; bank_nocs (parked), each page is written on the NoC with the short route to
    // its bank (dynamic NoC mode)
    constexpr bool bank_split = get_compile_time_arg_val(writer_ct::BANK_SPLIT) != 0;
    constexpr bool bank_nocs = get_compile_time_arg_val(writer_ct::BANK_NOCS) != 0;
    constexpr uint32_t variant = get_compile_time_arg_val(writer_ct::REGIME);  // the reader's regime
    // assemble_w share: the staging region
    constexpr uint32_t cb_staging_tiles = get_compile_time_arg_val(writer_ct::CB_STAGING_TILES);
    constexpr uint32_t staging_tiles = get_compile_time_arg_val(writer_ct::STAGING_TILES);
    constexpr bool split_reads = writer_shares && variant == regime::ASSEMBLE_H;
    constexpr bool w_split = writer_shares && variant == regime::ASSEMBLE_W;
    static_assert(handshake_tiles >= 1 && handshake_tiles <= block_tiles, "aten_cat: a sub-block lies in one block");
    static_assert(
        handshake_tiles == block_tiles || !(writer_shares || zero_padding),
        "aten_cat: the writer shares waits only with whole-block pushes");
    static_assert(!((bank_split || bank_nocs) && writer_shares), "aten_cat: the DRAM bank classes serve tile_runs");
    static_assert(!writer_shares || variant != regime::TILE_RUNS, "aten_cat: writer_shares serves assemble");
    static_assert(
        !w_split || block_tiles <= wcompose::MAX_BLOCK_TILES,
        "aten_cat: assemble_w gives each tile of a block its own read transaction id");
    constexpr auto out_args = TensorAccessorArgs<writer_ct::COUNT>();
    [[maybe_unused]] constexpr auto in_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_arg::OUT_ADDR);
    // No per-core runtime args: the core's pages derive from its logical index (contiguous or bank-affine split).
    auto pages = out_pages<READER_ARGS, bank_split, bank_split || bank_nocs>();
    const uint32_t core_tiles = pages.tiles;
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    [[maybe_unused]] MaskWalker mask{};
    [[maybe_unused]] auto mask_pages = pages;  // the pages the mask walker follows
    if constexpr (writer_shares || zero_padding) {
        mask = MaskWalker::from_start<READER_ARGS>(pages.page);
    }
    [[maybe_unused]] WriterAssembleWalker walker{};
    if constexpr (writer_shares) {
        walker = WriterAssembleWalker::from_start(pages.page);
    }
    [[maybe_unused]] Noc noc;
    // kernel_main is not a template: a discarded if-constexpr branch is still type-checked, so every use of the batch
    // shares this size (1 when unused)
    constexpr uint32_t w_batch_tiles = w_split ? staging_tiles : 1;
    [[maybe_unused]] wcompose::WBatch<w_batch_tiles> wbatch;
    if constexpr (w_split) {
        // the reader's staging region; this kernel stages faces 2 / 3 (rows 16..31), disjoint from the reader's
        wcompose::init_batch<tile_bytes, elem_bytes, w_batch_tiles, FACE_DIM, TILE_DIM>(
            noc, wbatch, get_write_ptr(cb_staging_tiles));
    }

    // assemble_h with writer_shares (Perf 2): the writer's staged rows go to the second block of cb_output_tiles, which
    // a one-block core never reserves (the host sizes the CB at CB_DEPTH_BLOCKS >= 2 blocks); one slot per tile
    constexpr uint32_t stage_slots = split_reads ? block_tiles : 1;
    [[maybe_unused]] WriterStaging<stage_slots> staged;
    staged.base = get_read_ptr(cb_output_tiles) + block_tiles * tile_bytes;
    staged.count = 0;
    const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
    uint32_t remaining = core_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;  // ragged last block
        if constexpr (w_split) {
            // assemble_w (aten_cat_w_compose.hpp): this kernel assembles tile rows 16..31 of the block's tiles while
            // the reader assembles rows 0..15, and writes tile t as soon as its own rows are done and the reader has
            // pushed it (zones w_read_issue / w_consume, and per tile w_tile_wait / w_shift_noc / w_shift_risc, inside)
            const uint32_t l1_block = get_read_ptr(cb_output_tiles);
            wcompose::assemble_w_block<tile_bytes, elem_bytes, w_batch_tiles, FACE_DIM, TILE_DIM>(
                in_args, walker, mask, noc, wbatch, l1_block, extent, [&](uint32_t t) __attribute__((always_inline)) {
                    cb_wait_front(cb_output_tiles, t + 1);
                    if constexpr (keep(ABLATE_WRITES)) {
                        noc_async_write_page(pages.page, out_acc, l1_block + t * tile_bytes);
                    }
                    pages.next();
                });
            {
                MaybeDeviceZoneScope("writer_flush");  // the block's writes leaving L1 (the slots may be popped after)
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_output_tiles, block_tiles);
            advance_block(mask, mask_pages, extent);
            remaining -= extent;
            continue;
        }
        [[maybe_unused]] bool read = false;
        [[maybe_unused]] bool zeroed = false;
        // Reads first: their DRAM latency overlaps the zero issue.
        if constexpr (split_reads || zero_padding) {
            MaybeDeviceZoneScope("writer_assist_issue");  // the writer's share of reads and zeros
            if constexpr (split_reads) {
                read = split_reads_block<tile_bytes, elem_bytes, stage_slots>(
                    in_args, walker, mask, get_read_ptr(cb_output_tiles), extent, staged);
            }
            if constexpr (zero_padding) {
                zeroed = zero_padding_block<tile_bytes, elem_bytes>(
                    noc, mask, mask_pages, get_read_ptr(cb_output_tiles), extent);
            }
        }
        if constexpr (split_reads) {
            // Perf 2: with staged rows, the writer's reads / zeros land and its rows are copied before it waits for
            // the reader (whose push is the later event on the odd decode step); without, the order below
            if (__builtin_expect(staged.count > 0, 0)) {
                {
                    MaybeDeviceZoneScope("writer_assist_barrier");  // the writer's reads / zeros landing
                    noc.async_read_barrier();  // also retires the zeros (a loopback read on Wormhole / Blackhole)
                }
                {
                    MaybeDeviceZoneScope("writer_stage_copy");  // RISC row copies of the writer's staged rows
                    copy_staged_rows<tile_bytes, elem_bytes, stage_slots>(staged, get_read_ptr(cb_output_tiles));
                }
                read = false;
                zeroed = false;
            }
            // Refinement 5: with partial face rows in the output, the zeros of those columns in the rows this kernel
            // wrote follow its own reads / copies, before it waits (off the reader's path, like the copies). Its own
            // unlikely block, so the paths above stay as they were for every other output.
            if (__builtin_expect(mask.valid_cols_last % FACE_DIM != 0, 0)) {
                if (read || zeroed) {
                    MaybeDeviceZoneScope("writer_assist_barrier");  // the writer's reads / zeros landing
                    noc.async_read_barrier();  // also retires the zeros (a loopback read on Wormhole / Blackhole)
                    read = false;
                    zeroed = false;
                }
                MaybeDeviceZoneScope("writer_mask");  // partial-face-row RISC fills of the writer's rows
                // pages / mask still at the block's first page (store_block / advance_block below move them)
                fill_owned_partial_cols_block<tile_bytes, elem_bytes, READER_ARGS, true>(
                    in_args, pages.page, mask, get_read_ptr(cb_output_tiles), extent);
            }
        }
        if constexpr (split_reads || zero_padding) {
            advance_block(mask, mask_pages, extent);
        }
        // The first sub-block (assemble: the whole block, pushed as the nominal block_tiles); the reader's pushes sum
        // to the nominal block_tiles per block (CB ring-wrap invariant), popped at once after the block's writes
        // flushed.
        const uint32_t first = extent < handshake_tiles ? extent : handshake_tiles;
        {
            MaybeDeviceZoneScope("writer_wait");  // starved: the reader has not pushed the block yet
            cb_wait_front(cb_output_tiles, first);
        }
        if constexpr (split_reads || zero_padding) {
            if (!split_reads || read || zeroed) {  // split_reads: nothing left when the staged path retired it all
                MaybeDeviceZoneScope("writer_assist_barrier");  // the writer's reads / zeros landing
                if constexpr (split_reads) {
                    if (read) {
                        noc.async_read_barrier();
                    }
                }
                if constexpr (zero_padding) {
                    if (zeroed) {
                        noc.write_zeros_l1_barrier();
                    }
                }
            }
        }
        // zones writer_write_issue / writer_flush inside
        store_block<tile_bytes, handshake_tiles, bank_nocs>(
            out_acc, cb_output_tiles, pages, get_read_ptr(cb_output_tiles), first, extent);
        cb_pop_front(cb_output_tiles, block_tiles);
        remaining -= extent;
    }
    MaybeDeviceZoneScope("writer_final_barrier");  // the last writes acknowledged by DRAM
    noc_async_write_barrier();
    if constexpr (bank_nocs) {
        noc_async_write_barrier(1 - noc_index);
    }
}
