// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The per-row inputs of a decode pass, made on the chip (fused/model/ends_fused.py StepInputs): what the host wrote
// per pass before (AttnLayer.set_positions, AttnLayer.set_rope, Scan.set_contexts), from ONE page the chip keeps.
//
// One instance a chip, in the IN program, on the attention's query hub core (free in IN; the RoPE row tiles are an
// L1 tensor of this core). Data movement only: NoC reads from DRAM into this core's L1, word stores inside this
// core's L1, NoC writes from this core's L1 into DRAM. No circular buffer wait, no semaphore, no fabric, no other
// core: it cannot stall on a peer. It is the only reader and the only writer of its page.
//
// The step page (DRAM, 192 B, page 0 of its tensor), uint32 words:
//    0..15   the rows' positions of THIS pass (0xFFFFFFFF, or anything from 2^27 on: an idle row, as the appends
//            read it)
//   16..31   what a live row's position advances by when the pass has taken its inputs (1: plain decode)
//   32       passes that took their inputs from this page (counted here)
//   40..47   (HY4_STEP_DELTA, 8 rows) the row's M-RoPE delta, int32 (spec 2.3; 0 for text): the RoPE tiles are the
//            table's at position + delta (clamped to the table); the positions, the contexts and every storage
//            address keep the position itself (the token index). The host writes the words; the kernel copies them
//            into the next page as they are.
// Per pass:
//   1. the page -> L1;
//   2. per row one page of the RoPE table (DRAM, 128 B a position: the 32 pairs' cos, then their sin, BF16) -> L1:
//      the row's position, position 0 for an idle row (what the host wrote for one), the table's last position for
//      one beyond it;
//   3. the page's first 64 B -> the positions tensor (DRAM, 16 words: the appends' input), as they are;
//   4. per user of the scan a 64-byte page [0, 0, 0, 0, context, 0 ..] -> bytes 0..63 of the user's page of the
//      scan's step tensor (context = position + 1, 0 for an idle row; bytes 64..127 are the multipliers P1 writes);
//   5. the RoPE tiles, by word stores from the table rows:
//        the query hub's row tiles (this core's L1): tile 0 cos, tile 1 sin, [ROWS, 32] BF16 row tiles in the SFPU's
//        order (projections/layout.py rope_tile): word l of (tile T, face t, row r) = pair 16 t + l | pair
//        16 t + 8 + l << 16;
//        the append's tiles (DRAM, 4 standard BF16 tiles: cos 0, cos 1, sin 0, sin 1; rows 0..ROWS-1 the token
//        rows, both dims of a pair the pair's value): word w of (tile 2 T + j, face h, row r) = pair
//        16 j + 8 h + w twice; built in L1 and written as 8 runs of ROWS x 32 B (a face's first ROWS rows);
//   6. the page with every live row's position advanced and the pass counted -> DRAM (from a second copy: the
//      first one is still the source of write 3).
// Every DRAM read and write has its address, its L1 end and its length on whole 64-byte words.
//
// Compile-time args: [scratch CB, ROWS (8 | 16), the scan's users (0: no scan), positions in the RoPE table]
// Runtime args: 0 the step page's address  1 the positions tensor's  2 the append's cos / sin tensor's (0: none)
//   3 the scan's step tensor's (0: none)  4 the RoPE row tiles' (this core's L1)  5 the RoPE table's

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifndef HY4_IN_WALK
#define HY4_IN_WALK 0
#endif
#ifndef HY4_STEP_DELTA
#define HY4_STEP_DELTA 0
#endif
#if HY4_IN_WALK
#include "layer_common.hpp"
#endif

namespace {

constexpr uint32_t PAGE = 192;        // the step page
constexpr uint32_t POS_BYTES = 64;    // its positions: 16 words
constexpr uint32_t W_STEP = 16;       // its increments
constexpr uint32_t W_PASSES = 32;     // its pass counter
constexpr uint32_t W_DELTA = 40;      // its rows' RoPE deltas (HY4_STEP_DELTA)
constexpr uint32_t TABLE_PAGE = 128;  // a position of the RoPE table: 32 cos | 32 sin, BF16
constexpr uint32_t PAIRS = 32;
constexpr uint32_t PIECE = 32;        // 16 BF16 values: a row of a face
constexpr uint32_t TILE16 = 2048;     // a standard BF16 tile
constexpr uint32_t STEP_PAGE = 128;   // a user's page of the scan's step tensor (indexer_scan scan_common.hpp)
constexpr uint32_t STEP_CONTEXT = 4;  // its word "positions the user sees"
constexpr uint32_t CTX_BYTES = 64;    // the half of it this kernel writes
constexpr uint32_t IDLE_FROM = 1u << 27;

// Page `page` of an interleaved DRAM tensor (what the consumers of these tensors address them with).
FORCE_INLINE uint64_t dram_page(uint32_t base, uint32_t page, uint32_t page_bytes, uint32_t offset) {
    return get_noc_addr_from_bank_id<true>(page % NUM_DRAM_BANKS, base + (page / NUM_DRAM_BANKS) * page_bytes + offset);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t users = get_compile_time_arg_val(2);
    constexpr uint32_t table_positions = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_TILE = 2 * rows * PIECE;  // a [ROWS, 32] BF16 row tile
    constexpr uint32_t FACE = rows * PIECE;          // the token rows of a face of a standard tile
    static_assert(rows == 8 || rows == 16, "8 or 16 token rows");
    static_assert(users <= rows && table_positions > 0);
    static_assert(!HY4_STEP_DELTA || rows == 8, "the page holds 8 rows' deltas");
    static_assert(FACE % 64 == 0);

    const uint32_t page_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t cs_addr = get_arg_val<uint32_t>(2);
    const uint32_t step_addr = get_arg_val<uint32_t>(3);
    const uint32_t rope_addr = get_arg_val<uint32_t>(4);
    const uint32_t table_addr = get_arg_val<uint32_t>(5);

    // scratch, on a 64-byte boundary: [page | next page | contexts | table rows | the append's faces]
    const uint32_t s_page = (get_write_ptr(cb_scratch) + 63u) & ~63u;
    const uint32_t s_next = s_page + PAGE;
    const uint32_t s_ctx = s_next + PAGE;
    const uint32_t s_rows = s_ctx + rows * CTX_BYTES;
    const uint32_t s_cs = s_rows + rows * TABLE_PAGE;

#if HY4_IN_WALK
    // (DecodeModel(walk=True): the chip's hub writes the pass's positions into the page first, kernels/embed_hub.cpp;
    // its count in this core's word W_GATHER is the go. Bounded: a run-out leaves its code in this core's status
    // word and the pass goes on with the page as it is.)
    if (hy4l::wait_word(hy4l::W_GATHER, 1, 0xC9u << 24)) {
        hy4l::take_word(hy4l::W_GATHER, 1);
    }
#endif
    const uint64_t page_noc = get_noc_addr_from_bank_id<true>(0, page_addr);
    noc_async_read(page_noc, s_page, PAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_page);
    volatile tt_l1_ptr uint32_t* next = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_next);
    volatile tt_l1_ptr uint32_t* ctx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_ctx);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t p = page[r];
        const bool live = p < IDLE_FROM;
        uint32_t q = live ? p : 0;
#if HY4_STEP_DELTA
        if (live) {  // (the RoPE angle's position: the token index + the request's delta; below 0 reads position 0)
            const int32_t s = static_cast<int32_t>(q) + static_cast<int32_t>(page[W_DELTA + r]);
            q = s < 0 ? 0u : static_cast<uint32_t>(s);
        }
#endif
        if (q >= table_positions) {
            q = table_positions - 1;
        }
        noc_async_read(dram_page(table_addr, q, TABLE_PAGE, 0), s_rows + r * TABLE_PAGE, TABLE_PAGE);
        const uint32_t step = page[W_STEP + r];
        next[r] = live ? p + step : p;
        next[W_STEP + r] = step;
        if (r < users) {
            for (uint32_t w = 0; w < CTX_BYTES / 4; ++w) {
                ctx[r * (CTX_BYTES / 4) + w] = 0;
            }
            ctx[r * (CTX_BYTES / 4) + STEP_CONTEXT] = live ? p + 1 : 0;
        }
    }
    for (uint32_t r = rows; r < 16; ++r) {
        next[r] = page[r];
        next[W_STEP + r] = page[W_STEP + r];
    }
    next[W_PASSES] = page[W_PASSES] + 1;
    for (uint32_t w = W_PASSES + 1; w < PAGE / 4; ++w) {
        next[w] = page[w];
    }

    // the positions and the contexts leave while the table rows arrive
    noc_async_write(s_page, get_noc_addr_from_bank_id<true>(0, pos_addr), POS_BYTES);
    if (step_addr != 0) {
        for (uint32_t u = 0; u < users; ++u) {
            noc_async_write(s_ctx + u * CTX_BYTES, dram_page(step_addr, u, STEP_PAGE, 0), CTX_BYTES);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t r = 0; r < rows; ++r) {
        const volatile tt_l1_ptr uint16_t* src =
            reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(s_rows + r * TABLE_PAGE);
        for (uint32_t T = 0; T < 2; ++T) {  // cos, sin
            uint32_t v[PAIRS];
            for (uint32_t k = 0; k < PAIRS; ++k) {
                v[k] = src[T * PAIRS + k];
            }
            for (uint32_t t = 0; t < 2; ++t) {
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rope_addr + T * ROW_TILE + (t * rows + r) * PIECE);
                for (uint32_t l = 0; l < 8; ++l) {
                    dst[l] = v[16 * t + l] | (v[16 * t + 8 + l] << 16);
                }
            }
            if (cs_addr != 0) {
                for (uint32_t f = 0; f < 4; ++f) {  // f = 2 j + h: tile j of the kind, face h
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_cs + (4 * T + f) * FACE + r * PIECE);
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[w] = v[8 * f + w] * 0x10001u;
                    }
                }
            }
        }
    }
    if (cs_addr != 0) {
        for (uint32_t b = 0; b < 8; ++b) {  // b = 2 x tile + face
            noc_async_write(s_cs + b * FACE, dram_page(cs_addr, b >> 1, TILE16, (b & 1) * (TILE16 / 4)), FACE);
        }
    }
    noc_async_write(s_next, page_noc, PAGE);
    noc_async_write_barrier();
}
