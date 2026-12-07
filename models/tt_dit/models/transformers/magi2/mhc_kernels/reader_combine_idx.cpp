// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine with the routing index folded in (expert_kernel.combine_idx), reader. As
// reader_combine.cpp, but each token's expert rows come from the routing weights wl [1, HL, N, 32] fp32 TILE (one
// tile per 32-token tile: routed = weight > 0) and the routing index's pass-1 tables: token t of head h, routed to
// expert e, reads y row (h * 32 + e) * N + rank, rank = its expert's routed tokens before it (chunk counts of the
// earlier chunks + ltab of its tile + routed rows above it in the tile). The same rows as the ops' combine_row_index.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t DT = get_compile_time_arg_val(4);
    constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(5);
    constexpr auto y_args = TensorAccessorArgs<6>();
    constexpr auto wl_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<wl_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 4;
    constexpr uint32_t ROW = 32 * 4;
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;  // top-k: a token routes to at most this many local experts
    constexpr uint32_t B = IX_T / IX_P, R = IX_T % IX_P;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto wl_acc = TensorAccessor(wl_args, wl_addr, TILE_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    // scratch: wl tile | ltab row | rank row | zero row | per (token, slot) rows and weight bits | cnt rows
    const uint32_t tile_l1 = cbs.get_write_ptr();
    const uint32_t lt_l1 = tile_l1 + TILE_BYTES;
    const uint32_t rank_l1 = lt_l1 + ROW;
    const uint32_t zero_l1 = rank_l1 + ROW;
    const uint32_t rows_l1 = zero_l1 + ROW_BYTES;
    const uint32_t wb_l1 = rows_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t pre_l1 = cnt_l1 + IX_P * ROW;
    for (uint32_t i = 0; i < ROW_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();  // the zero row's stores land in L1 before the NoC reads it
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    volatile tt_l1_ptr uint32_t* ltrow = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lt_l1);
    volatile tt_l1_ptr uint32_t* rank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1);
    volatile tt_l1_ptr uint32_t* rowsv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);
    volatile tt_l1_ptr uint32_t* wbv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb_l1);
    volatile tt_l1_ptr uint32_t* cntv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    volatile tt_l1_ptr uint32_t* pre = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pre_l1);

    uint8_t nslots[32];
    uint32_t cur = 0xFFFFFFFFu;  // head * P + chunk of the chunk prefix in pre
    for (uint32_t tt = start; tt < start + count; ++tt) {
        const uint32_t h = tt / IX_T, lt = tt % IX_T;
        const uint32_t c = lt < R * (B + 1) ? lt / (B + 1) : R + (lt - R * (B + 1)) / B;
        const bool new_chunk = h * IX_P + c != cur;
        if (new_chunk) {
            for (uint32_t cc = 0; cc < c; ++cc) {
                noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + cc * ROW), ROW, {.page_id = h * IX_P + cc}, {});
            }
        }
        noc.async_read(wl_acc, CoreLocalMem<uint32_t>(tile_l1), TILE_BYTES, {.page_id = tt}, {});
        noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(lt_l1), ROW, {.page_id = tt}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        if (new_chunk) {
            for (uint32_t e = 0; e < 32; ++e) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cntv[cc * 32 + e];
                }
                pre[e] = s;
            }
            cur = h * IX_P + c;
        }
        for (uint32_t e = 0; e < 32; ++e) {
            rank[e] = pre[e] + ltrow[e];
        }
        uint32_t s_max = 1;
        for (uint32_t i = 0; i < 32; ++i) {
            volatile tt_l1_ptr uint32_t* row = tile + (i >> 4) * 512 + (i & 15) * 16;
            uint32_t k = 0;
            for (uint32_t e = 0; e < 32; ++e) {
                const uint32_t bits = row[(e >> 4) * 256 + (e & 15)];
                if (bits - 1u < 0x7F800000u) {  // routed: weight > 0
                    const uint32_t r = (h * 32 + e) * IX_N + rank[e];
                    rank[e] = rank[e] + 1;
                    if (k < MAX_SLOTS && r < TABLE_ROWS) {
                        rowsv[i * MAX_SLOTS + k] = r;
                        wbv[i * MAX_SLOTS + k] = bits;
                        ++k;
                    }
                }
            }
            nslots[i] = k;
            s_max = k > s_max ? k : s_max;
        }
#if CZERO_REFRESH
        // the zero row again for every token tile (its L1 is written once otherwise and read all kernel long)
        for (uint32_t i = 0; i < ROW_BYTES / 4; ++i) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
        }
        EX_STORE_FENCE();
#endif
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = s_max;
        EX_STORE_FENCE();  // the store lands in L1 before the compute can see the page
        cbm.push_back(1);
        cbw.reserve_back(MAX_SLOTS);  // one constant block per token tile (pages s < s_max used)
        const uint32_t w_tiles = cbw.get_write_ptr();
        for (uint32_t s = 0; s < s_max; ++s) {
            cbx.reserve_back(DT);
            const uint32_t x_l1 = cbx.get_write_ptr();
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_tiles + s * 4096);
            for (uint32_t i = 0; i < 32; ++i) {
                uint32_t wbits = 0;
                if (s < nslots[i]) {
                    wbits = wbv[i * MAX_SLOTS + s];
                    noc.async_read(
                        y_acc,
                        CoreLocalMem<uint32_t>(x_l1 + i * ROW_BYTES),
                        ROW_BYTES,
                        {.page_id = rowsv[i * MAX_SLOTS + s]},
                        {});
                } else {
                    noc_async_read(zero_noc, x_l1 + i * ROW_BYTES, ROW_BYTES);
                }
                // fp32 tile: datum (i, 0) in face 0 (rows 0-15) or 2 (rows 16-31), row-major 16x16 faces
                wt[(i < 16 ? 0 : 512) + (i & 15) * 16] = wbits;
            }
            noc.async_read_barrier();
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();  // the weight stores land in L1 before the compute unpacks them
        cbw.push_back(MAX_SLOTS);
    }
}
