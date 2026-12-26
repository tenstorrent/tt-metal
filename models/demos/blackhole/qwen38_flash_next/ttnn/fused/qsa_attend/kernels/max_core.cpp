// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend max core (BRISC): raise READY on every part, wait for the parts' row maxima, take m*[h] = their maximum
// per head and multicast it to the parts as an fp32 tile (row h = m*[h] in every column; rows 6-31 unused) into
// CB_MSTAR, then set their SEM_MSTAR.
// With select 2 it first coordinates the in-program top-512 (select_topk.h).
// Compile-time args: 0 parts, 1 select.  Common runtime args: 0-4 the parts' NoC rectangle (x0 y0 x1 y1 cores).

#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"
#include "stamps.h"
#include "common_rect.h"
#include "select_topk.h"

using namespace qsa_attend;

constexpr uint32_t parts = get_compile_time_arg_val(0);
constexpr uint32_t select = get_compile_time_arg_val(1);
constexpr bool run_maxima = get_named_compile_time_arg_val("run_maxima") != 0;
constexpr bool fold_landing = get_named_compile_time_arg_val("fold_landing") != 0;

void kernel_main() {
    StageStamps st(0);
    st.mark();
    const halfprog::Rect rect = common_rect(0);
    const halfprog::Flag ready(SEM_READY), maxima(SEM_M), mstar(SEM_MSTAR);
    if constexpr (select == 2) {
        select_zero();
    }
    volatile tt_l1_ptr uint32_t* marks = halfprog::word(get_write_ptr(CB_MLAND));
    if constexpr (fold_landing) {
        // a previous program's marks stay in L1: clear them before any part may send (READY below)
        for (uint32_t p = 0; p < parts; ++p) {
            marks[p * (MAXIMA_BYTES / 4) + 7] = 0;
        }
        invalidate_l1_cache();  // a fence: the cleared marks are in L1 before READY goes out
    }
    for (uint32_t y = rect.y0; y <= rect.y1; ++y) {
        for (uint32_t x = rect.x0; x <= rect.x1; ++x) {
            ready_started().raise(x, y);
        }
    }
    if constexpr (select == 2) {
        select_coordinate(rect, parts);
    }

    uint32_t best[HEADS], best_bits[HEADS];
    for (uint32_t h = 0; h < HEADS; ++h) {
        best[h] = 0;
        best_bits[h] = 0xFF800000u;
    }
    // the maximum per head over the parts' rows in any order (equal keys mean equal bits)
    const auto fold = [&](uint32_t bits, uint32_t h) {
        const uint32_t key = order_key(bits);
        if (key > best[h]) {
            best[h] = key;
            best_bits[h] = bits;
        }
    };
    if constexpr (fold_landing) {
        // each part's row as its mark lands, so only the last parts' rows remain after the last maxima
        bool folded[parts] = {};
        for (uint32_t left = parts; left != 0;) {
            invalidate_l1_cache();
            for (uint32_t p = 0; p < parts; ++p) {
                if (!folded[p] && marks[p * (MAXIMA_BYTES / 4) + 7] == MLAND_MARK) {
                    invalidate_l1_cache();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        fold(marks[p * (MAXIMA_BYTES / 4) + h], h);
                    }
                    folded[p] = true;
                    --left;
                }
            }
        }
        maxima.wait(parts);
        st.mark();  // maxima in
    } else {
        maxima.wait(parts);
        st.mark();  // maxima in
        invalidate_l1_cache();
        // every part's six maxima in landing order
        const uint32_t* land = reinterpret_cast<const uint32_t*>(get_write_ptr(CB_MLAND));
        for (uint32_t p = 0; p < parts; ++p) {
            const uint32_t* row = land + p * (MAXIMA_BYTES / 4);
            for (uint32_t h = 0; h < HEADS; ++h) {
                fold(run_maxima ? row[h] : marks[p * (MAXIMA_BYTES / 4) + h], h);
            }
        }
    }
    volatile tt_l1_ptr uint32_t* tile = halfprog::word(get_write_ptr(CB_SCRATCH));
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t c = 0; c < 32; ++c) {
            tile[tile_index(h, c)] = best_bits[h];
        }
    }
    noc_async_write_barrier();
    noc_async_write_multicast(get_write_ptr(CB_SCRATCH), rect.mcast(get_write_ptr(CB_MSTAR)), TILE_FP32, rect.cores);
    noc_async_write_barrier();
    *halfprog::word(mstar.addr) = 1;
    noc_async_write_barrier();
    noc_semaphore_set_multicast(mstar.addr, rect.mcast(mstar.addr), rect.cores);
    noc_async_write_barrier();
    st.mark();  // m* cast
    st.flush();
    noc_quiesce();
}
