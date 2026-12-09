// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_where writer (BRISC / NoC1) — block operations `store_block`, `load_elements` and, for a split stream,
// `load_block_noc1`.
//
// Per block of `extent` walk positions: the block's pages are written as compute publishes them, in groups of
// `push_tiles` (a cumulative wait_front per group: the block's front is popped once, at the end), every write issued
// back to back (page id from the same walk odometer the reader advances), ONE noc_async_write_barrier and one
// pop_front per block. push_tiles == extent is the plain one-wait-per-block batch.
//
// Split reader (Refinement 5, catalog `noc_placement` / `split_reader`): the stream operands the host marked
// MODE_STREAM_NOC1 are read HERE, on this RISC's NoC (NoC1), instead of by the reader on NoC0, so the stream regime's
// read bytes ride both NoCs (the host balances the bytes per NoC: reads + this kernel's writes on NoC1). Per block,
// every such read is issued up front, tagged with its push group's transaction id (group_trid, the reader's scheme on
// the other NoC); before the writer waits for an output group it hands compute that group's operand pages, plus every
// later group whose reads have already landed (a non-blocking trid check), so compute never waits on the write loop.
// The next block's reads are issued before this block's write barrier. This RISC owns every NoC1 transaction it
// waits on: the edge-tile epilogue's NoC zeroing (a read barrier on NoC1) also waits for any of these reads still in
// flight, which is conservative and correct.
//
// One-element tensors (MODE_ELEMENT, Perf 2: perf_experiments/elem_lreg): each one's element (one 64-B read, into its
// 1-page CB) is read HERE, on NoC1, first thing (this RISC is idle until compute's first output), on the one
// transaction id the split reader's group ids never use, and pushed before the first output wait. Compute reads the
// word once. Every core reads the same 64 B from one DRAM bank: issued by the reader on NoC0 next to block 0's stream
// reads, those requests queued the stream reads of the cores on that bank (gpt2_f32: reader_bcast_wait max 1.5 us).
// Measured (device ns): gpt2_f32 6606 -> 5804 (median of 3, together with compute's word path); with the element read
// by the reader instead, 6765 in its old slot and 6166 after the stream reads (one run each, vs 6656), and with half
// the cores reading it on NoC0, +11% over this (median of 3).
//
// Edge-tile zeroing epilogue (Refinement 4, op_design.md "edge-tile zeroing epilogue"): a non-tile-aligned output
// carries zeros in its tile padding. Before a group's writes, the padding of its edge tiles (last tile row: rows >=
// valid_rows_last; last tile column: columns >= valid_cols_last) is zeroed in place in the CB pages, then ONE
// zero barrier per group. Operand padding only ever lands on output padding positions (an operand with the output's
// last two dims shares its padding layout; broadcast expansion reads only row 0 / column 0 / element (0,0)), so
// zeroing the output's padding removes all of it. Tile-aligned outputs (valid_* == 32) compile the epilogue out.
// The short column segments a column boundary cuts are stored from a register as CT-shaped word runs (Perf 2:
// perf_experiments/dm_fixed_cost): one per face row, up to 32 per last-column tile, on the critical chain of the cores
// that hold the last tile column.
//
// Stage zones (MaybeDeviceZoneScope, PERMANENT; free when the profiler is off), one set per block, never per tile:
//   writer_noc1_issue  split reader: a block's NoC1 operand reads issued
//   writer_wait_first  the block's first output group: hand compute its operand group 0 (split reader) and (block 0)
//                      the one-element pages, then wait for compute's first output pages (starvation: everything
//                      upstream of the first tile)
//   writer_store       the rest of the group loop: later groups' hand-overs and waits, edge zeroing, writes issued
//   writer_barrier     the block's write barrier and pop

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_where_walk.hpp"

using namespace aten_where;

// Ablation hooks (perf debugging only; aten_where_program_descriptor.py ATEN_WHERE_ABLATE): AW_ABLATE_WRITES=1 drops
// the output writes and the edge zeroing, AW_ABLATE_READS=1 the split reader's NoC1 reads; every wait, barrier, push
// and pop stays, so the CB handshake and trip counts are unchanged and the output is garbage.
#ifndef AW_ABLATE_WRITES
#define AW_ABLATE_WRITES 0
#endif
#ifndef AW_ABLATE_READS
#define AW_ABLATE_READS 0
#endif

namespace {

constexpr bool ABLATE_WRITES = AW_ABLATE_WRITES != 0;
constexpr bool ABLATE_READS = AW_ABLATE_READS != 0;
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;

// Zeros in the tile padding of an edge tile: rows >= ValidRows of a last-tile-row tile, columns >= ValidCols of a
// last-tile-column tile (32: that dim is tile-aligned, nothing to zero). A tile is 4 faces of 16 x 16 elements (face
// f: rows 16 * (f / 2).., columns 16 * (f % 2)..), each face row-major, so:
//   - a face's padding rows are one contiguous range of face rows (32 or 64 B each, so 16-B aligned), and a face whose
//     columns are all padding is the whole face: both are zeroed by the NoC from the core's zero region
//     (noc.async_write_zeros, a loopback read), never by RISC-V stores;
//   - a face a column boundary cuts carries a (16 - c)-element segment per face row: the RISC-V stores those short
//     segments, and only in the rows the row padding leaves (one row in the corner tile of a one-row output).
// Raw-store note (helper bypass): the segments are zeroed with unrolled register word stores, not
// dataflow_kernel_lib::fill_l1_range. Every segment has the same CT shape (start column c = valid_cols_last % 16, so a
// 16-bit store when a 2-byte segment starts mid-word, then whole words to the end of the face row); fill_l1_range takes
// a runtime range, re-derives its alignment per call and loops per word: ~26 ns per 16-B call, against ~16 ns per
// segment for the stores (a store run after an address jump costs ~15 ns, whatever its length). Measured (device ns,
// nonaligned bf16 (3,50,200), median of 3): 3244 -> 2607; a last-column tile's writer_store 1104 -> 524.
template <uint32_t PageBytes, uint32_t ValidRows, uint32_t ValidCols>
struct EdgeTilePadding {
    static constexpr bool zero_rows = ValidRows < TILE_DIM;
    static constexpr bool zero_cols = ValidCols < TILE_DIM;
    static constexpr bool enabled = zero_rows || zero_cols;
    static constexpr uint32_t ElemBytes = PageBytes / (TILE_DIM * TILE_DIM);
    static constexpr uint32_t FaceBytes = PageBytes / 4;
    static constexpr uint32_t RowBytes = FaceBytes / FACE_DIM;
    static_assert(ValidRows >= 1 && ValidRows <= TILE_DIM, "valid_rows_last must be in [1, 32]");
    static_assert(ValidCols >= 1 && ValidCols <= TILE_DIM, "valid_cols_last must be in [1, 32]");
    static_assert(RowBytes % NOC_L1_READ_ALIGNMENT_BYTES == 0, "NoC zeroing needs 16-B aligned face rows");

    // The face column a column boundary cuts (ValidCols % 16 != 0: faces f % 2 == ValidCols / 16) keeps CutCols valid
    // columns per face row, so each of its rows carries the padding segment [SegStart, RowBytes): a 16-bit store when
    // it starts mid-word (a 2-byte element at an odd column), then SegWords whole words.
    static constexpr uint32_t CutCols = ValidCols % FACE_DIM;
    static constexpr uint32_t SegStart = CutCols * ElemBytes;
    static constexpr uint32_t SegHead = SegStart % sizeof(uint32_t);  // 0 or 2 bytes
    static constexpr uint32_t SegWords = (RowBytes - SegStart - SegHead) / sizeof(uint32_t);
    static_assert(SegHead == 0 || (ElemBytes == 2 && SegHead == 2), "a mid-word segment start is one 2-byte element");

    // Zero the padding segment of the first `rows` face rows of the cut face at L1 address `face`.
    static FORCE_INLINE void zero_segments(uint32_t face, uint32_t rows) {
        for (uint32_t r = 0; r < rows; ++r, face += RowBytes) {
            if constexpr (SegHead != 0) {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face + SegStart) = 0;
            }
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face + SegStart + SegHead);
#pragma GCC unroll 16
            for (uint32_t i = 0; i < SegWords; ++i) {
                w[i] = 0;
            }
        }
    }

    // Valid rows (columns) of a face starting at row (column) `origin`, given `valid` valid rows (columns).
    static constexpr uint32_t face_valid(uint32_t valid, uint32_t origin) {
        return valid <= origin ? 0 : (valid - origin >= FACE_DIM ? FACE_DIM : valid - origin);
    }

    // Zero the padding of the tile at L1 address `tile`. Returns whether NoC zeroing was issued: the caller runs
    // noc.write_zeros_l1_barrier() before writing the tile out.
    static bool issue(const Noc& noc, uint32_t tile, bool last_row, bool last_col) {
        bool issued = false;
#pragma GCC unroll 4
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t face = tile + f * FaceBytes;
            uint32_t rows = (zero_rows && last_row) ? face_valid(ValidRows, (f / 2) * FACE_DIM) : FACE_DIM;
            const uint32_t cols = (zero_cols && last_col) ? face_valid(ValidCols, (f % 2) * FACE_DIM) : FACE_DIM;
            if (cols == 0) {
                rows = 0;  // every column of the face is padding: the whole face
            }
            if (rows < FACE_DIM) {  // face rows [rows, 16)
                noc.async_write_zeros(CoreLocalMem<uint32_t>(face + rows * RowBytes), (FACE_DIM - rows) * RowBytes);
                issued = true;
            }
            if (cols < FACE_DIM) {  // columns [cols, 16) of the face rows the row padding left (none if cols == 0)
                zero_segments(face, rows);  // 0 < cols < 16 means cols == CutCols; cols == 0 left rows == 0
            }
        }
        return issued;
    }
};

// One operand's NoC1 reads (split reader); every method compiles to nothing unless Mode == MODE_STREAM_NOC1.
template <uint32_t Mode, uint32_t Cb, uint32_t PageBytes, typename Accessor>
struct Noc1Operand {
    static constexpr bool on = Mode == MODE_STREAM_NOC1;

    Accessor acc;
    uint32_t l1 = 0;  // the block's first slot

    void reserve(uint32_t extent) {
        if constexpr (on) {
            cb_reserve_back(Cb, extent);
            l1 = get_write_ptr(Cb);
        }
    }
    void issue(uint32_t page, uint32_t slot) const {
        if constexpr (on && !ABLATE_READS) {
            noc_async_read(acc.get_noc_addr(page), l1 + slot * PageBytes, PageBytes);
        }
    }
    void push(uint32_t n) const {
        if constexpr (on) {
            cb_push_back(Cb, n);
        }
    }
};

template <uint32_t Mode, uint32_t Cb, uint32_t PageBytes, typename Accessor>
Noc1Operand<Mode, Cb, PageBytes, Accessor> make_noc1_operand(const Accessor& acc) {
    return {acc};
}

// load_elements: a one-element tensor's element, on ELEM_TRID; every method compiles to nothing unless Mode ==
// MODE_ELEMENT.
constexpr uint32_t ELEM_TRID = NOC_MAX_TRANSACTION_ID;  // above every group_trid
template <uint32_t Mode, uint32_t Cb, typename Accessor>
struct Noc1Element {
    static constexpr bool on = is_element(Mode);

    Accessor acc;

    void issue() const {
        if constexpr (on) {
            cb_reserve_back(Cb, 1);
            if constexpr (!ABLATE_READS) {
                noc_async_read(acc.get_noc_addr(0), get_write_ptr(Cb), ELEM_READ_BYTES);
            }
        }
    }
    void push() const {
        if constexpr (on) {
            cb_push_back(Cb, 1);
        }
    }
};

template <uint32_t Mode, uint32_t Cb, typename Accessor>
Noc1Element<Mode, Cb, Accessor> make_noc1_element(const Accessor& acc) {
    return {acc};
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(writer_ct::CB_OUT);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(writer_ct::BLOCK_TILES);
    constexpr uint32_t push_tiles = get_compile_time_arg_val(writer_ct::PUSH_TILES);
    constexpr uint32_t walk_order = get_compile_time_arg_val(writer_ct::WALK_ORDER);
    constexpr uint32_t tensor_mat = get_compile_time_arg_val(writer_ct::TENSOR_MAT);
    constexpr uint32_t tensor_ht = get_compile_time_arg_val(writer_ct::TENSOR_HT);
    constexpr uint32_t tensor_wt = get_compile_time_arg_val(writer_ct::TENSOR_WT);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(writer_ct::OUT_PAGE_BYTES);
    // valid rows of the last tile row (32: aligned)
    constexpr uint32_t valid_rows_last = get_compile_time_arg_val(writer_ct::VALID_ROWS_LAST);
    // valid columns of the last tile column
    constexpr uint32_t valid_cols_last = get_compile_time_arg_val(writer_ct::VALID_COLS_LAST);
    // Split reader: the operand CBs, modes and page sizes (only MODE_STREAM_NOC1 operands are read here).
    constexpr uint32_t cb_cond_tiles = get_compile_time_arg_val(writer_ct::CB_COND);
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(writer_ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(writer_ct::CB_B);
    constexpr uint32_t mode_cond = get_compile_time_arg_val(writer_ct::MODE_COND);
    constexpr uint32_t mode_a = get_compile_time_arg_val(writer_ct::MODE_A);
    constexpr uint32_t mode_b = get_compile_time_arg_val(writer_ct::MODE_B);
    constexpr uint32_t cond_page_bytes = get_compile_time_arg_val(writer_ct::COND_PAGE_BYTES);
    constexpr uint32_t value_page_bytes = get_compile_time_arg_val(writer_ct::VALUE_PAGE_BYTES);
    constexpr auto out_args = TensorAccessorArgs<writer_ct::COUNT>();
    [[maybe_unused]] constexpr auto cond_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto a_args = TensorAccessorArgs<cond_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    static_assert(push_tiles >= 1 && push_tiles <= block_tiles, "push_tiles must be in [1, block_tiles]");
    static_assert(
        group_reads_per_tile<mode_cond, mode_a, mode_b>() * push_tiles <= NOC_MAX_TRANSACTION_ID_COUNT,
        "a push group's reads exceed the per-trid counter");
    using Padding = EdgeTilePadding<out_page_bytes, valid_rows_last, valid_cols_last>;
    constexpr bool split_reads =
        mode_cond == MODE_STREAM_NOC1 || mode_a == MODE_STREAM_NOC1 || mode_b == MODE_STREAM_NOC1;
    constexpr bool elem_reads = is_element(mode_cond) || is_element(mode_a) || is_element(mode_b);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    using Odometer = WalkOdometer<walk_order, tensor_mat, tensor_ht, tensor_wt>;
    Odometer pos{
        get_arg_val<uint32_t>(writer_rt::M), get_arg_val<uint32_t>(writer_rt::H), get_arg_val<uint32_t>(writer_rt::W)};
    const uint32_t core_tiles = get_arg_val<uint32_t>(writer_rt::CORE_TILES);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    [[maybe_unused]] const Noc noc;

    const auto cond_acc =
        TensorAccessor(cond_args, get_common_arg_val<uint32_t>(writer_common::COND_ADDR), cond_page_bytes);
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(writer_common::A_ADDR), value_page_bytes);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(writer_common::B_ADDR), value_page_bytes);
    auto cond_rd = make_noc1_operand<mode_cond, cb_cond_tiles, cond_page_bytes>(cond_acc);
    auto a_rd = make_noc1_operand<mode_a, cb_a_tiles, value_page_bytes>(a_acc);
    auto b_rd = make_noc1_operand<mode_b, cb_b_tiles, value_page_bytes>(b_acc);
    auto cond_el = make_noc1_element<mode_cond, cb_cond_tiles>(cond_acc);
    auto a_el = make_noc1_element<mode_a, cb_a_tiles>(a_acc);
    auto b_el = make_noc1_element<mode_b, cb_b_tiles>(b_acc);
    if constexpr (elem_reads) {
        // load_elements: first on the wire (compute needs the words before its first select).
        dataflow_kernel_lib::set_read_trid(noc, ELEM_TRID);
        cond_el.issue();
        a_el.issue();
        b_el.issue();
        dataflow_kernel_lib::set_read_trid(noc, 0);  // waits for the read command buffer: fences the reads above
    }
    // load_block_noc1: reserve the block's slots and issue its reads, one transaction id per push group. `rd` is the
    // read cursor: it runs one block ahead of `pos` once the next block's reads are issued early.
    [[maybe_unused]] Odometer rd = pos;
    auto issue_block = [&](uint32_t extent) {
        cond_rd.reserve(extent);
        a_rd.reserve(extent);
        b_rd.reserve(extent);
        uint32_t trid = 0;
        for (uint32_t slot = 0; slot < extent; ++slot) {
            const uint32_t slot_trid = group_trid(slot / push_tiles);
            if (slot_trid != trid) {
                trid = slot_trid;
                dataflow_kernel_lib::set_read_trid(noc, trid);
            }
            const uint32_t page = rd.page_id();
            cond_rd.issue(page, slot);
            a_rd.issue(page, slot);
            b_rd.issue(page, slot);
            rd.advance();
        }
        // Untagged again (e.g. the epilogue's zeroing reads). Setting the id waits for the read command buffer, so it
        // also fences the reads above: a transaction-id check (hand_over) reads the NIU's per-id outstanding counter,
        // which counts a read only once the command buffer has sent it (Perf 2, aten_where_reader.cpp issue_fence).
        dataflow_kernel_lib::set_read_trid(noc, 0);
    };

    const uint32_t blocks = num_blocks(core_tiles, block_tiles);
    if constexpr (split_reads) {
        MaybeDeviceZoneScope("writer_noc1_issue");
        issue_block(block_extent(0, blocks, core_tiles, block_tiles));
    }
    for (uint32_t block_idx = 0; block_idx < blocks; ++block_idx) {
        const uint32_t extent = block_extent(block_idx, blocks, core_tiles, block_tiles);
        const uint32_t groups = (extent + push_tiles - 1) / push_tiles;
        // Hand compute operand group g (it cannot produce output group g without it), then every later group whose
        // reads have already landed, without blocking on them.
        [[maybe_unused]] uint32_t handed = 0;
        auto hand_over = [&](uint32_t g) {
            while (handed < groups && (handed <= g || noc.is_read_trid_flushed(group_trid(handed)))) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, group_trid(handed));
                const uint32_t first = handed * push_tiles;
                const uint32_t n = (extent - first) < push_tiles ? (extent - first) : push_tiles;
                cond_rd.push(n);
                a_rd.push(n);
                b_rd.push(n);
                ++handed;
            }
        };

        {
            // The first group's hand-over and wait, hoisted out of the loop only to time it apart (the loop repeats
            // both: a no-op once done).
            MaybeDeviceZoneScope("writer_wait_first");
            if constexpr (split_reads) {
                hand_over(0);
            }
            if constexpr (elem_reads) {
                if (block_idx == 0) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, ELEM_TRID);
                    cond_el.push();
                    a_el.push();
                    b_el.push();
                }
            }
            cb_wait_front(cb_out_tiles, extent < push_tiles ? extent : push_tiles);
        }
        {
            MaybeDeviceZoneScope("writer_store");
            uint32_t out_l1 = 0;
            for (uint32_t t0 = 0, g = 0; t0 < extent; t0 += push_tiles, ++g) {
                const uint32_t n = (extent - t0) < push_tiles ? (extent - t0) : push_tiles;
                if constexpr (split_reads) {
                    hand_over(g);
                }
                cb_wait_front(cb_out_tiles, t0 + n);  // cumulative: the block's front stays until the block's pop
                if (t0 == 0) {
                    out_l1 = get_read_ptr(cb_out_tiles);
                }
                if constexpr (Padding::enabled && !ABLATE_WRITES) {
                    // The group's edge tiles zeroed in place, one zero barrier, then the group's writes.
                    Odometer edge = pos;
                    bool issued = false;
                    for (uint32_t i = 0; i < n; ++i) {
                        issued |= Padding::issue(
                            noc, out_l1 + i * out_page_bytes, edge.h == tensor_ht - 1, edge.w == tensor_wt - 1);
                        edge.advance();
                    }
                    if (issued) {
                        noc.write_zeros_l1_barrier();
                    }
                }
                for (uint32_t i = 0; i < n; ++i) {
                    if constexpr (!ABLATE_WRITES) {
                        noc_async_write(out_l1, out_acc.get_noc_addr(pos.page_id()), out_page_bytes);
                    }
                    out_l1 += out_page_bytes;
                    pos.advance();
                }
            }
        }
        if constexpr (split_reads) {
            // The next block's reads go on the wire before this block's write barrier. Its slots are free: compute has
            // consumed every operand page of this block (it produced all of this block's output).
            if (block_idx + 1 < blocks) {
                MaybeDeviceZoneScope("writer_noc1_issue");
                issue_block(block_extent(block_idx + 1, blocks, core_tiles, block_tiles));
            }
        }
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
        cb_pop_front(cb_out_tiles, extent);
    }
}
