// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend part writer (BRISC): once the merges and the max core have started, the six head rows' maxima of the
// masked scores (from CB_SM, compute's copy for this RISC) to the max core's slot `part`, then O_j to merge j's slot
// `part` (j < 9), each followed by a post on the receiver.
// Compile-time args: 0 chunks, 1 parts per row of the rectangle, 2 rectangle x0, 3 rectangle y0, 4 cores that raise
//   READY (merges + max core).
// Common runtime args: 0-1 the max core's NoC (x, y), 2.. the merges' NoC (x, y), merge 0 first.

#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"
#include "stamps.h"
#include "common_rect.h"

using namespace qsa_attend;

constexpr uint32_t chunks = get_compile_time_arg_val(0);
constexpr uint32_t parts_x = get_compile_time_arg_val(1);
constexpr uint32_t x0 = get_compile_time_arg_val(2);
constexpr uint32_t y0 = get_compile_time_arg_val(3);
constexpr uint32_t ready_cores = get_compile_time_arg_val(4);
constexpr bool run_maxima = get_named_compile_time_arg_val("run_maxima") != 0;
constexpr bool fold_landing = get_named_compile_time_arg_val("fold_landing") != 0;

void kernel_main() {
    StageStamps st(1);
    st.mark();
    const uint32_t part = (get_absolute_logical_y() - y0) * parts_x + (get_absolute_logical_x() - x0);
    const uint32_t max_x = get_common_arg_val<uint32_t>(0), max_y = get_common_arg_val<uint32_t>(1);
    const halfprog::Flag ready(SEM_READY), maxima_flag(SEM_M), o_flag(SEM_O);

    // every merge and the max core run this program before this core writes into them; the reader waits on the local
    // SEM_READY for the same reason (select 2 writes into the max core)
    ready_started().begin_and_wait(ready_cores);
    *halfprog::word(get_semaphore(SEM_READY)) = 1;
    st.mark();  // READY passed
    cb_wait_front(CB_FLAGW, 1);
    invalidate_l1_cache();
    const bool live = *halfprog::word(get_read_ptr(CB_FLAGW)) != 0;
    cb_pop_front(CB_FLAGW, 1);
    volatile tt_l1_ptr uint32_t* out = halfprog::word(get_write_ptr(CB_SCRATCH));
    if (live) {
        cb_wait_front(CB_SM, chunks);
        invalidate_l1_cache();
        st.mark();  // scores in
    }
    const volatile tt_l1_ptr uint32_t* s = halfprog::word(get_read_ptr(CB_SM));
    for (uint32_t h = 0; h < HEADS && !live; ++h) {
        out[h] = 0xFF800000u;  // an empty part's maxima: -inf
    }
    for (uint32_t h = 0; h < HEADS && live; ++h) {
        uint32_t best = 0, best_bits = 0xFF800000u;  // -inf
        if constexpr (run_maxima) {
            // row h's 32 columns per chunk are two 16-word runs (faces 0 and 1), scanned in column order
            const uint32_t* scores = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_SM));
            for (uint32_t run = 0; run < 2 * chunks; ++run) {
                const uint32_t* row = scores + (run >> 1) * (TILE_FP32 / 4) + (run & 1) * 256 + h * 16;
                for (uint32_t t = 0; t < 16; ++t) {
                    const uint32_t bits = row[t];
                    const uint32_t key = order_key(bits);
                    if (key > best) {
                        best = key;
                        best_bits = bits;
                    }
                }
            }
        } else {
            for (uint32_t c = 0; c < chunks; ++c) {
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t bits = s[c * (TILE_FP32 / 4) + tile_index(h, t)];
                    const uint32_t key = order_key(bits);
                    if (key > best) {
                        best = key;
                        best_bits = bits;
                    }
                }
            }
        }
        out[h] = best_bits;
    }
    if (live) {
        cb_pop_front(CB_SM, chunks);
    }
    const uint32_t row = get_write_ptr(CB_MLAND) + part * MAXIMA_BYTES;
    if constexpr (fold_landing) {
        out[6] = 0;
        out[7] = 0;
        out[8] = out[4];
        out[9] = out[5];
        out[10] = 0;
        out[11] = MLAND_MARK;
        invalidate_l1_cache();  // a fence: the words are in L1 before the NoC reads them
    }
    noc_async_write(get_write_ptr(CB_SCRATCH), get_noc_addr(max_x, max_y, row), MAXIMA_BYTES);
    if constexpr (fold_landing) {
        noc_async_write(get_write_ptr(CB_SCRATCH) + 32, get_noc_addr(max_x, max_y, row + 16), 16);
    }
    noc_async_write_barrier();
    maxima_flag.post(max_x, max_y);
    st.mark();  // maxima posted

    // O_j to merge j (live parts only), then this part's live flag into every merge's CB_PFLAG slot, then the post
    const uint32_t land = get_write_ptr(CB_LAND) + part * TILE_FP32;
    const uint32_t pflag = get_write_ptr(CB_PFLAG) + part * 4;
    if (live) {
        cb_wait_front(CB_O, O_TILES);
        st.mark();  // O tiles in
        const uint32_t o = get_read_ptr(CB_O);
        for (uint32_t j = 0; j < O_TILES; ++j) {
            const uint32_t mx = get_common_arg_val<uint32_t>(2 + 2 * j), my = get_common_arg_val<uint32_t>(3 + 2 * j);
            noc_async_write(o + j * TILE_FP32, get_noc_addr(mx, my, land), TILE_FP32);
        }
    }
    for (uint32_t j = 0; j < O_TILES; ++j) {
        noc_inline_dw_write(
            get_noc_addr(get_common_arg_val<uint32_t>(2 + 2 * j), get_common_arg_val<uint32_t>(3 + 2 * j), pflag),
            live ? 1u : 0u);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < O_TILES; ++j) {
        o_flag.post(get_common_arg_val<uint32_t>(2 + 2 * j), get_common_arg_val<uint32_t>(3 + 2 * j));
    }
    if (live) {
        cb_pop_front(CB_O, O_TILES);
    }
    st.mark();  // O sent
    st.flush();
    noc_quiesce();
}
