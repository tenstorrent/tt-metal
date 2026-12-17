// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the 16 new state tiles to the lane's state and the head's 4 gated tiles to the output (whole
// tiles when rows == 1, else only the lane's row of each tile).
// Compile-time args: 0 rows; then TensorAccessorArgs of state and out.  Runtime args: 0 state, 1 out addresses, then
// items, then (lane, head) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "trace.h"

#ifndef GDN_STATE_IN_WRITER
#define GDN_STATE_IN_WRITER 0
#endif
// 1: the new state goes to a SECOND state tensor with the same layout (runtime arg after the out address), the old one
// is only read (b2-gdn L-A: the S1 snapshot is written by the first call, no ttnn.copy); 0: in place over the state
// that was read
#ifndef GDN_STATE_OUT
#define GDN_STATE_OUT 0
#endif
// 1 (b2-gdn L-B): runtime arg out_row_base (after the state_out arg, if any): lane L's gated output goes to tile row L
// + out_row_base of the out tensor (the d rows of a two-row round land in rows B..2B-1 of the SAME out tensor, no
// shift.down / add programs); always the per-row path (also at rows == 1).  0: row L.
#ifndef GDN_ROW_BASES
#define GDN_ROW_BASES 0
#endif
// bytes per state transaction: 0 = one page (tile) per transaction (any layout), else the item's 16 tiles in chunks of
// that size (the state tensor must keep each item's tiles contiguous, e.g. DRAM height-sharded by item)
#ifndef GDN_STATE_WRITE_IN_READER
#define GDN_STATE_WRITE_IN_READER 0
#endif
#ifndef GDN_STATE_CHUNK
#define GDN_STATE_CHUNK 0
#endif
// 1: the state tensor is head-major [HEADS, rows, 128, 128] (item (lane, head) at tile (head * rows + lane) * 16)
// instead of lane-major [rows, HEADS, 128, 128]
#ifndef GDN_STATE_HEAD_MAJOR
#define GDN_STATE_HEAD_MAJOR 0
#endif
// the last GDN_STATE_SPLIT_TILES tiles of every item's state are read by the reader RISC on NoC 1 into a
// second CB (the DRAM read bandwidth of both NoCs adds up); this RISC reads the others into cb_state
#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
// the last GDN_OUT_SPLIT_TILES tiles of every item's new state are written by the reader RISC on NoC 1 (second CB pair,
// see compute.cpp); this RISC writes the others from cb_outs
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif

// G-A0b (see compute.cpp): R rows per lane, tile row lane * R + j of repetition j.  rec_on: every repetition's pending
// record (k, u, g rows) goes to the record buffer; snap_on: every repetition but the last writes its state to its own
// snapshot tensor (V1).
#ifndef GDN_ROWS_STUB
#define GDN_ROWS_STUB 1
#endif
#ifndef GDN_ROWS_FULL
#define GDN_ROWS_FULL 0
#endif
namespace {
constexpr bool pr = GDN_ROWS_STUB > 1 && (GDN_ROWS_FULL & 1), rec_on = pr && (GDN_ROWS_FULL & 2),
               snap_on = pr && (GDN_ROWS_FULL & 4);
constexpr uint32_t pr_rows = pr ? GDN_ROWS_STUB : 1, cb_rec = 37, rec_tiles = 9;
// the page stride of one item's pending records (reader.cpp: GDN_REC_STRIDE, default 0 = R)
#ifndef GDN_REC_STRIDE
#define GDN_REC_STRIDE 0
#endif
constexpr uint32_t rec_stride = GDN_REC_STRIDE ? GDN_REC_STRIDE : pr_rows;
// G-A0c (compute.cpp): ONE o / record set per item with all R rows, not one per repetition
#ifndef GDN_ROWS_CHUNKED
#define GDN_ROWS_CHUNKED 0
#endif
constexpr bool chunked = GDN_ROWS_CHUNKED != 0;
// perf ablation of the chunked stub (garbage results), writer bits: 4096 skip the record NoC writes, 8192 the state
// write, 16384 the o merge; GDN_CHUNK_OPT & 1: the chunked writer issues the state write and the record writes BEFORE
// it waits for o and closes them with ONE barrier (compute.cpp lists the compute bits)
#ifndef GDN_CHUNK_ABL
#define GDN_CHUNK_ABL 0
#endif
#ifndef GDN_CHUNK_OPT
#define GDN_CHUNK_OPT 0
#endif
constexpr bool chunk_fast = chunked && (GDN_CHUNK_OPT & 1);
// GDN_CHUNK_OPT & 2 (needs & 1): the writer, idle until the compute's first round is done, also builds the item's chunk
// inputs the reader builds otherwise: the pending record's k / u row tiles + decay tile (cb_rk, cb_ru, cb_decay) and
// the five mask tiles (cb_cm), with 16-word-unrolled fills (the reader's rolled fills, 14 k words, are on the critical
// path without the F1 lever)
constexpr bool chunk_prep = chunk_fast && (GDN_CHUNK_OPT & 2);
constexpr uint32_t cb_rk = 35, cb_ru = 36, cb_decay = 19, cb_cm = 38;
// G-A1 (reader.cpp): QWEN4_GDN_CHUNK_REAL=1, the carrier row j * B + u of round row j of user (lane) u; the replay
// count n of the lane is its word of the commit table (the previous round's advance, 0 = nothing to replay) and the
// replay is of n records with the decays of KA_DESIGN.md section 2.2 (cb_gam: the row scale gamma_j = prod_(i > j) g_i,
// cb_decay: prod_(i < n) g_i)
#ifndef GDN_CHUNK_REAL
#define GDN_CHUNK_REAL 0
#endif
constexpr uint32_t cb_gam = 60, cb_tab = 61;
static_assert(
    !GDN_CHUNK_REAL || chunk_prep, "GDN_CHUNK_REAL needs GDN_CHUNK_OPT & 3 == 3 (the writer builds the replay inputs)");
// K7 half-tile layout (reader.cpp, QWEN4_GDN_TILE_LANES = TL, default 0 = off): lane u of half h = u / TL is row j TL +
// u % TL of out tile h; state / records / the commit table keep the global lane
#ifndef GDN_TILE_LANES
#define GDN_TILE_LANES 0
#endif
constexpr uint32_t tile_lanes = GDN_TILE_LANES ? GDN_TILE_LANES : get_compile_time_arg_val(0);
static_assert(!GDN_TILE_LANES || GDN_CHUNK_REAL, "GDN_TILE_LANES needs the real chunked round");
constexpr uint32_t carrier_row(uint32_t lane, uint32_t j) {
    return GDN_CHUNK_REAL ? j * tile_lanes + lane % tile_lanes : lane * pr_rows + j;
}
inline void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {  // words: a multiple of 16
    volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(l1_addr);
    for (uint32_t k = 0; k < words; k += 16) {
        dst[k + 0] = value;
        dst[k + 1] = value;
        dst[k + 2] = value;
        dst[k + 3] = value;
        dst[k + 4] = value;
        dst[k + 5] = value;
        dst[k + 6] = value;
        dst[k + 7] = value;
        dst[k + 8] = value;
        dst[k + 9] = value;
        dst[k + 10] = value;
        dst[k + 11] = value;
        dst[k + 12] = value;
        dst[k + 13] = value;
        dst[k + 14] = value;
        dst[k + 15] = value;
    }
}
constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}
constexpr uint32_t cb_state = 7, cb_outs = 25, cb_outg = 26, cb_osend = 30, cb_om = 31;
constexpr bool state_in_writer = GDN_STATE_IN_WRITER;
constexpr uint32_t state_chunk = GDN_STATE_CHUNK;
constexpr bool state_head_major = GDN_STATE_HEAD_MAJOR;
#ifndef GDN_VALUE_HEADS
#error "gdn_step writer needs -DGDN_VALUE_HEADS"
#endif
constexpr uint32_t value_heads = GDN_VALUE_HEADS, head_tiles = 4, head_state_tiles = 16;
constexpr uint32_t state_read_tiles = head_state_tiles - GDN_STATE_SPLIT_TILES;
constexpr uint32_t state_write_tiles = head_state_tiles - GDN_OUT_SPLIT_TILES;
#ifndef GDN_ABLATE
#define GDN_ABLATE 0
#endif
constexpr bool skip_state_read = GDN_ABLATE & 4,
               skip_state_write = (GDN_ABLATE & 16) || (GDN_CHUNK_ABL & 8192);  // perf ablation only, see reader.cpp
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;

// the state item's index in the state tensor
constexpr uint32_t item_page(uint32_t lane, uint32_t head, uint32_t rows) {
    return state_head_major ? head * rows + lane : lane * value_heads + head;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#if GDN_ROWS_REC
    constexpr auto rec_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
#endif
#if GDN_CHUNK_REAL
    constexpr auto table_args = TensorAccessorArgs<rec_args.next_compile_time_args_offset()>();
#endif
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
#if GDN_STATE_OUT
    const uint32_t state_out_addr = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_ROW_BASES
    const uint32_t out_row_base = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_ROWS_REC
    const uint32_t rec_addr = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_CHUNK_REAL
    const uint32_t table_addr = get_arg_val<uint32_t>(arg++);
#endif
    const uint32_t snap_arg0 = arg;  // G-A0b V1: the R - 1 snapshot tensors' addresses (same layout as the state)
    if constexpr (snap_on) {
        arg += pr_rows - 1;
    }
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto state = TensorAccessor(state_args, state_addr);
#if GDN_STATE_OUT
    const auto state_w = TensorAccessor(state_args, state_out_addr);  // same layout, other base: the writes only
#else
    const auto& state_w = state;
#endif
    const auto out = TensorAccessor(out_args, out_addr);
#if GDN_ROWS_REC
    const auto rec = TensorAccessor(rec_args, rec_addr);
#endif
#if GDN_CHUNK_REAL
    const auto table = TensorAccessor(
        table_args, table_addr);  // the commit table (K-B1 GdnCommitWide): words 0 .. 31 = the advance of each lane
#endif
    const Noc noc;
    GDN_STAMP(1);

    if constexpr (state_in_writer) {
        // Stream every item's state in right away (the compute pops them in order): the DRAM reads overlap the conv and
        // the earlier items' recurrence instead of waiting for them.
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(arg + 2 * item + 1);
            CircularBuffer cb(cb_state);
            cb.reserve_back(state_read_tiles);
            if constexpr (state_chunk) {
                for (uint32_t c = 0; c < (skip_state_read ? 0 : state_read_tiles * fp32_tile_bytes / state_chunk);
                     ++c) {
                    noc.async_read(
                        state,
                        cb,
                        state_chunk,
                        {.page_id =
                             item_page(lane, head, rows) * head_state_tiles + c * (state_chunk / fp32_tile_bytes)},
                        {.offset_bytes = c * state_chunk});
                }
            } else {
                for (uint32_t t = 0; t < (skip_state_read ? 0 : state_read_tiles); ++t) {
                    noc.async_read(
                        state,
                        cb,
                        state.get_aligned_page_size(),
                        {.page_id = item_page(lane, head, rows) * head_state_tiles + t},
                        {.offset_bytes = t * fp32_tile_bytes});
                }
            }
            noc.async_read_barrier();
            cb.push_back(state_read_tiles);
            GDN_STAMP(20 + item);
        }
    }

    if constexpr (pr) {
        // G-A0b: R rows per lane.  Per repetition: the o row (merged into row lane * R + j of cb_om), the V2 record
        // rows, the state (V1: every repetition; else the last one only)
        constexpr uint32_t rows = get_compile_time_arg_val(0);
        CircularBuffer om(cb_om);
        om.reserve_back(head_tiles);
        const uint32_t om_l1 = om.get_write_ptr();
        const uint32_t items_arg0 = arg;
        const auto issue_state = [&](const auto& dst, uint32_t lane, uint32_t head) {
            CircularBuffer(cb_outs).wait_front(state_write_tiles);
            if constexpr (state_chunk) {
                for (uint32_t c = 0; c < (skip_state_write ? 0 : state_write_tiles * fp32_tile_bytes / state_chunk);
                     ++c) {
                    noc.async_write(
                        CircularBuffer(cb_outs),
                        dst,
                        state_chunk,
                        {.offset_bytes = c * state_chunk},
                        {.page_id =
                             item_page(lane, head, rows) * head_state_tiles + c * (state_chunk / fp32_tile_bytes)});
                }
            } else {
                for (uint32_t t = 0; t < (skip_state_write ? 0 : state_write_tiles); ++t) {
                    noc.async_write(
                        CircularBuffer(cb_outs),
                        dst,
                        dst.get_aligned_page_size(),
                        {.offset_bytes = t * fp32_tile_bytes},
                        {.page_id = item_page(lane, head, rows) * head_state_tiles + t});
                }
            }
        };
        const auto write_state = [&](const auto& dst, uint32_t lane, uint32_t head) {
            issue_state(dst, lane, head);
            noc.async_write_barrier();
            CircularBuffer(cb_outs).pop_front(state_write_tiles);
        };
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg++);
            const uint32_t head = get_arg_val<uint32_t>(arg++);
#if GDN_ROWS_REC
            if constexpr (chunk_fast) {
                // the state (compute pushes it early) and the records (pushed before o is computed) go out first, o is
                // merged while they are in flight, ONE barrier closes all of it.  The g words of the R records are
                // gathered before any is overwritten: record j's g segment is the 64 B at word 16 j of the g tile (word
                // 0 = g_j)
                if constexpr (chunk_prep) {
                    // the pending record (P = 1: page row 0 of this item) -> row 0 of the k / u row tiles (every other
                    // row zero) and g -> a decay tile; then the masks (reader.cpp: 0 strictly lower, 1 lower with the
                    // diagonal, both on the lane's R x R block, 2 the head's one-hot column select, 3 identity, 4 ones)
                    CircularBuffer rk(cb_rk), ru(cb_ru), dec(cb_decay), cm(cb_cm);
                    rk.reserve_back(head_tiles);
                    ru.reserve_back(head_tiles);
                    dec.reserve_back(1);
                    const uint32_t rk_l1 = rk.get_write_ptr(), ru_l1 = ru.get_write_ptr(), dec_l1 = dec.get_write_ptr();
                    fill_words(rk_l1, head_tiles * fp32_tile_bytes / 4, 0);
                    fill_words(ru_l1, head_tiles * fp32_tile_bytes / 4, 0);
                    const uint32_t rec_page = item_page(lane, head, rows) * rec_stride;
#if GDN_CHUNK_REAL
                    // G-A1: n pending records (j < n) -> rows 0 .. n - 1 of the k / u row tiles (rows >= n stay zero:
                    // no NaN reaches the replay matmul), their g words -> the scratch after the table copy
                    CircularBuffer gam(cb_gam), tab(cb_tab);
                    gam.reserve_back(1);
                    tab.reserve_back(1);
                    const uint32_t gam_l1 = gam.get_write_ptr(), tab_l1 = tab.get_write_ptr();
                    fill_words(gam_l1, fp32_tile_bytes / 4, 0);
                    noc.async_read(
                        table,
                        CoreLocalMem<uint32_t>(tab_l1),
                        32 * 4,
                        {.page_id = 0, .offset_bytes = 0},
                        {.offset_bytes = 0});
                    noc.async_read_barrier();
                    invalidate_l1_cache();  // the table landed by NoC
                    uint32_t n = CoreLocalMem<volatile uint32_t>(
                        tab_l1)[lane];  // the lane's advance of the previous round (K-B1 word: 0 = idle / first round)
                    n = n < rec_stride ? n : rec_stride;  // the PREVIOUS round's width may exceed this round's (K-F's
                                                          // adaptive widths): up to the record page stride (MAX_W)
                    for (uint32_t j = 0; j < n; ++j) {
                        const uint32_t row_k =
                            (j >> 4) * 2 * 1024 +
                            (j & 15) *
                                64;  // row j of an fp32 tile: face (j >> 4) * 2 (+ 1 for the right half), 64 B per row
                        for (uint32_t t = 0; t < head_tiles; ++t) {
                            for (uint32_t half = 0; half < 2; ++half) {
                                const uint32_t dst = t * fp32_tile_bytes + row_k + half * 1024,
                                               src = (2 * t + half) * 64;
                                noc.async_read(
                                    rec,
                                    CoreLocalMem<uint32_t>(rk_l1),
                                    64,
                                    {.page_id = rec_page + j, .offset_bytes = src},
                                    {.offset_bytes = dst});
                                noc.async_read(
                                    rec,
                                    CoreLocalMem<uint32_t>(ru_l1),
                                    64,
                                    {.page_id = rec_page + j, .offset_bytes = 512 + src},
                                    {.offset_bytes = dst});
                            }
                        }
                        noc.async_read(
                            rec,
                            CoreLocalMem<uint32_t>(tab_l1),
                            64,
                            {.page_id = rec_page + j, .offset_bytes = 1024},
                            {.offset_bytes = 128 + 64 * j});
                    }
#else
                    for (uint32_t t = 0; t < head_tiles; ++t) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            const uint32_t dst = t * fp32_tile_bytes + half * 1024, src = (2 * t + half) * 64;
                            noc.async_read(
                                rec,
                                CoreLocalMem<uint32_t>(rk_l1),
                                64,
                                {.page_id = rec_page, .offset_bytes = src},
                                {.offset_bytes = dst});
                            noc.async_read(
                                rec,
                                CoreLocalMem<uint32_t>(ru_l1),
                                64,
                                {.page_id = rec_page, .offset_bytes = 512 + src},
                                {.offset_bytes = dst});
                        }
                    }
                    noc.async_read(
                        rec,
                        CoreLocalMem<uint32_t>(dec_l1),
                        64,
                        {.page_id = rec_page, .offset_bytes = 1024},
                        {.offset_bytes = 0});
#endif
                    // (the masks are built while the reads are in flight)
                    constexpr uint32_t one = 0x3F800000u, tile_words = fp32_tile_bytes / 4;
                    cm.reserve_back(5);
                    const uint32_t cm_l1 = cm.get_write_ptr();
                    fill_words(cm_l1, 4 * tile_words, 0);
                    fill_words(cm_l1 + 4 * fp32_tile_bytes, tile_words, one);
                    CoreLocalMem<volatile uint32_t> words(cm_l1);
                    for (uint32_t a = 0; a < pr_rows; ++a) {
                        const uint32_t r = carrier_row(lane, a);
                        for (uint32_t b = 0; b <= a; ++b) {
                            const uint32_t e = face_element(r, carrier_row(lane, b));
                            words[tile_words + e] = one;
                            if (b < a) {
                                words[e] = one;
                            }
                        }
                    }
                    words[2 * tile_words + face_element(head, 0)] = one;
                    for (uint32_t i = 0; i < 32; ++i) {
                        words[3 * tile_words + face_element(i, i)] = one;
                    }
                    cm.push_back(5);
                    noc.async_read_barrier();
                    invalidate_l1_cache();  // g landed by NoC
#if GDN_CHUNK_REAL
                    {
                        // S_n = (g_0 .. g_(n-1)) S_stored + sum_j (g_(j+1) .. g_(n-1)) k_j u_j^T: the suffix products
                        // gamma_j (row j of cb_gam, every column) scale the u rows, the total is the state's decay
                        // (fp32 on the RISC: the same rounding as the serial chain's n multiplies, up to the order)
                        CoreLocalMem<volatile uint32_t> g_words(tab_l1 + 128), gam_words(gam_l1);
                        uint32_t prod_bits = 0x3F800000u;
                        for (uint32_t j = n; j-- > 0;) {
                            for (uint32_t half = 0; half < 2; ++half) {
                                for (uint32_t w = 0; w < 16; ++w) {
                                    gam_words[((j >> 4) * 2 + half) * 256 + (j & 15) * 16 + w] = prod_bits;
                                }
                            }
                            float a, b;
                            const uint32_t g_bits = g_words[16 * j];
                            __builtin_memcpy(&a, &prod_bits, 4);
                            __builtin_memcpy(&b, &g_bits, 4);
                            a *= b;
                            __builtin_memcpy(&prod_bits, &a, 4);
                        }
                        fill_words(dec_l1, fp32_tile_bytes / 4, prod_bits);
                    }
                    gam.push_back(1);
#else
                    const uint32_t g_bits = CoreLocalMem<volatile uint32_t>(dec_l1)[0];
                    fill_words(dec_l1, fp32_tile_bytes / 4, g_bits);
#endif
                    dec.push_back(1);
                    rk.push_back(head_tiles);
                    ru.push_back(head_tiles);
                }
                issue_state(state_w, lane, head);
                CircularBuffer rc(cb_rec);
                rc.wait_front(rec_tiles);
                CoreLocalMem<volatile uint32_t> g(rc.get_read_ptr() + 8 * fp32_tile_bytes);
                uint32_t g_row[pr_rows];
                for (uint32_t j = 0; j < pr_rows; ++j) {
                    const uint32_t row = carrier_row(lane, j);
                    g_row[j] = g[((row >> 4) * 2 + (head >> 4)) * 256 + (row & 15) * 16 + (head & 15)];
                }
                for (uint32_t j = 0; j < pr_rows; ++j) {
                    g[16 * j] = g_row[j];
                }
                for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 4096 ? 0 : pr_rows); ++j) {
                    const uint32_t row = carrier_row(lane, j);
                    const uint32_t page = item_page(lane, head, rows) * rec_stride + j;
                    const uint32_t src_row = ((row >> 4) * 2) * 1024 + (row & 15) * 64;
                    for (uint32_t t = 0; t < 8; ++t) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            noc.async_write(
                                rc,
                                rec,
                                64,
                                {.offset_bytes = t * fp32_tile_bytes + src_row + half * 1024},
                                {.page_id = page, .offset_bytes = (t * 2 + half) * 64});
                        }
                    }
                    noc.async_write(
                        rc,
                        rec,
                        64,
                        {.offset_bytes = 8 * fp32_tile_bytes + 64 * j},
                        {.page_id = page, .offset_bytes = 1024});
                }
                {
                    // o arrives tile by tile (compute.cpp, GDN_CHUNK_OPT & 4; all at once otherwise): tile c is merged
                    // as it lands
                    const uint32_t send_l1 = CircularBuffer(cb_osend).get_read_ptr();
                    for (uint32_t c = 0; c < head_tiles; ++c) {
                        CircularBuffer(cb_osend).wait_front(c + 1);
                        for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 16384 ? 0 : pr_rows); ++j) {
                            const uint32_t row = carrier_row(lane, j);
                            const uint32_t row_offset = ((row >> 4) * 2) * face_bytes + (row & 15) * half_row_bytes;
                            for (uint32_t half = 0; half < 2; ++half) {
                                const uint32_t offset = c * bf16_tile_bytes + row_offset + half * face_bytes;
                                CoreLocalMem<volatile uint32_t> src(send_l1 + offset), dst(om_l1 + offset);
                                for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                                    dst[w] = src[w];
                                }
                            }
                        }
                    }
                }
                CircularBuffer(cb_osend).pop_front(head_tiles);
                if (item + 1 == items) {
                    om.push_back(head_tiles);
                }
                noc.async_write_barrier();
                rc.pop_front(rec_tiles);
                CircularBuffer(cb_outs).pop_front(state_write_tiles);
            }
#endif
            for (uint32_t j = 0; j < (chunk_fast ? 0 : pr_rows); ++j) {
                const uint32_t row = carrier_row(lane, j);
                if (!chunked || j == 0) {
                    CircularBuffer(cb_osend).wait_front(head_tiles);
                }
                {
                    const uint32_t send_l1 = CircularBuffer(cb_osend).get_read_ptr();
                    const uint32_t row_offset = ((row >> 4) * 2) * face_bytes + (row & 15) * half_row_bytes;
                    for (uint32_t c = 0; c < (GDN_CHUNK_ABL & 16384 ? 0 : head_tiles); ++c) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            const uint32_t offset = c * bf16_tile_bytes + row_offset + half * face_bytes;
                            CoreLocalMem<volatile uint32_t> src(send_l1 + offset), dst(om_l1 + offset);
                            for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                                dst[w] = src[w];
                            }
                        }
                    }
                }
                if (!chunked || j + 1 == pr_rows) {
                    CircularBuffer(cb_osend).pop_front(head_tiles);
                }
                if (item + 1 == items && j + 1 == pr_rows) {
                    om.push_back(head_tiles);
                }
#if GDN_ROWS_REC
                if constexpr (rec_on) {
                    // 1,088 B record: k rows (tiles 0-3) | u rows (tiles 4-7) | g (tile 8), one 64 B segment per (tile,
                    // face half): row r of an fp32 tile is at face (r >> 4) * 2 + half, (r & 15) * 64 B in it
                    CircularBuffer rc(cb_rec);
                    if (!chunked || j == 0) {
                        rc.wait_front(rec_tiles);
                    }
                    if constexpr (chunked) {
                        // the g tile is the compute's gate tile (element (row, head) = this row's decay): word 0 of the
                        // 64 B segment that goes out becomes it
                        CoreLocalMem<volatile uint32_t> g(rc.get_read_ptr() + 8 * fp32_tile_bytes);
                        g[0] = g[((row >> 4) * 2 + (head >> 4)) * 256 + (row & 15) * 16 + (head & 15)];
                    }
                    const uint32_t page = item_page(lane, head, rows) * rec_stride + j;
                    const uint32_t src_row = ((row >> 4) * 2) * 1024 + (row & 15) * 64;
                    for (uint32_t t = 0; t < (GDN_CHUNK_ABL & 4096 ? 0 : 8); ++t) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            noc.async_write(
                                rc,
                                rec,
                                64,
                                {.offset_bytes = t * fp32_tile_bytes + src_row + half * 1024},
                                {.page_id = page, .offset_bytes = (t * 2 + half) * 64});
                        }
                    }
                    if constexpr (!(GDN_CHUNK_ABL & 4096)) {
                        noc.async_write(
                            rc,
                            rec,
                            64,
                            {.offset_bytes = 8 * fp32_tile_bytes},
                            {.page_id = page, .offset_bytes = 1024});
                    }
                    noc.async_write_barrier();
                    if (!chunked || j + 1 == pr_rows) {
                        rc.pop_front(rec_tiles);
                    }
                }
#endif
                if (j + 1 == pr_rows) {
                    write_state(state_w, lane, head);
                } else if constexpr (snap_on) {
                    const auto snap = TensorAccessor(state_args, get_arg_val<uint32_t>(snap_arg0 + j));
                    write_state(snap, lane, head);
                }
            }
        }
        // the gated outputs of all the core's rows (one gated norm per core)
        CircularBuffer(cb_outg).wait_front(head_tiles);
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(items_arg0 + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(items_arg0 + 2 * item + 1);
            for (uint32_t j = 0; j < pr_rows; ++j) {
                const uint32_t row = carrier_row(lane, j);
                const uint32_t row_offset = ((row >> 4) * 2) * face_bytes + (row & 15) * half_row_bytes;
                for (uint32_t c = 0; c < head_tiles; ++c) {
                    // (half-tile layout: the item's out tile h is value_heads * head_tiles pages further per half)
                    const uint32_t page = (GDN_TILE_LANES ? lane / tile_lanes * value_heads * head_tiles : 0) +
                                          head * head_tiles + c,
                                   tile_offset = c * bf16_tile_bytes;
                    noc.async_write(
                        CircularBuffer(cb_outg),
                        out,
                        half_row_bytes,
                        {.offset_bytes = tile_offset + row_offset},
                        {.page_id = page, .offset_bytes = row_offset});
                    noc.async_write(
                        CircularBuffer(cb_outg),
                        out,
                        half_row_bytes,
                        {.offset_bytes = tile_offset + row_offset + face_bytes},
                        {.page_id = page, .offset_bytes = row_offset + face_bytes});
                }
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outg).pop_front(head_tiles);
    } else {
        // The items' read-outs o (4 bf16 tiles each, only the item's lane row valid) are merged row by row into one set
        // of tiles (cb_om) for the gated norm, which the compute then runs once per core for all of the core's lanes.
        CircularBuffer om(cb_om);
        om.reserve_back(head_tiles);
        const uint32_t om_l1 = om.get_write_ptr();
        const uint32_t items_arg0 = arg;

        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg++);
            const uint32_t head = get_arg_val<uint32_t>(arg++);

            CircularBuffer(cb_osend).wait_front(head_tiles);
            {
                const uint32_t send_l1 = CircularBuffer(cb_osend).get_read_ptr();
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                for (uint32_t c = 0; c < head_tiles; ++c) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t offset = c * bf16_tile_bytes + row_offset + half * face_bytes;
                        CoreLocalMem<volatile uint32_t> src(send_l1 + offset), dst(om_l1 + offset);
                        for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                            dst[w] = src[w];
                        }
                    }
                }
            }
            CircularBuffer(cb_osend).pop_front(head_tiles);
            GDN_STAMP(30 + item);
            if (item + 1 == items) {
                om.push_back(head_tiles);
            }

            if constexpr (!GDN_STATE_WRITE_IN_READER) {
                CircularBuffer(cb_outs).wait_front(state_write_tiles);
                if constexpr (state_chunk) {
                    for (uint32_t c = 0; c < (skip_state_write ? 0 : state_write_tiles * fp32_tile_bytes / state_chunk);
                         ++c) {
                        noc.async_write(
                            CircularBuffer(cb_outs),
                            state_w,
                            state_chunk,
                            {.offset_bytes = c * state_chunk},
                            {.page_id =
                                 item_page(lane, head, rows) * head_state_tiles + c * (state_chunk / fp32_tile_bytes)});
                    }
                } else {
                    for (uint32_t t = 0; t < (skip_state_write ? 0 : state_write_tiles); ++t) {
                        noc.async_write(
                            CircularBuffer(cb_outs),
                            state_w,
                            state_w.get_aligned_page_size(),
                            {.offset_bytes = t * fp32_tile_bytes},
                            {.page_id = item_page(lane, head, rows) * head_state_tiles + t});
                    }
                }
                noc.async_write_barrier();
                CircularBuffer(cb_outs).pop_front(state_write_tiles);
            }
            GDN_STAMP(40 + item);
        }
        // the gated outputs of all the core's lanes (one gated norm per core)
        CircularBuffer(cb_outg).wait_front(head_tiles);
        GDN_STAMP(50);
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(items_arg0 + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(items_arg0 + 2 * item + 1);
            for (uint32_t c = 0; c < head_tiles; ++c) {
                const uint32_t page = head * head_tiles + c;
                const uint32_t tile_offset = c * bf16_tile_bytes;
                if constexpr (rows == 1 && !GDN_ROW_BASES) {
                    noc.async_write(
                        CircularBuffer(cb_outg),
                        out,
                        out.get_aligned_page_size(),
                        {.offset_bytes = tile_offset},
                        {.page_id = page});
                } else {
                    // the lane's tile row: its left 16 columns at row_offset, the right 16 one face further
#if GDN_ROW_BASES
                const uint32_t out_lane = lane + out_row_base;
#else
                const uint32_t out_lane = lane;
#endif
                const uint32_t row_offset =
                    ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;  // in the core's gated tile
                const uint32_t dst_row_offset =
                    ((out_lane >> 4) * 2) * face_bytes + (out_lane & 15) * half_row_bytes;  // in the out page
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset},
                    {.page_id = page, .offset_bytes = dst_row_offset});
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset + face_bytes},
                    {.page_id = page, .offset_bytes = dst_row_offset + face_bytes});
                }
            }
        }
    noc.async_write_barrier();
    CircularBuffer(cb_outg).pop_front(head_tiles);
    }
    GDN_STAMP(90);
    GDN_DUMP("W");
}
