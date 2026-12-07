// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine with the routing index folded in, reader, pipelined (expert_kernel.combine_idx with
// COMBINE_CFG["pipe"]): the same rows, weights and pages as reader_combine_idx.cpp, but per 32-token tile one read
// barrier instead of one per slot plus one for the routing tile: the next tile's routing tile / ltab row (and chunk
// counts) are read while this tile's ranks are computed, and all slot rows of a tile are read at once (the x CB holds
// two tiles' slots, so the reader runs a tile ahead of the compute).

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
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;
    constexpr uint32_t B = IX_T / IX_P, R = IX_T % IX_P;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto wl_acc = TensorAccessor(wl_args, wl_addr, TILE_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    // scratch: 2 x (wl tile | ltab row) | zero row | per (token, slot) rows and weight bits | cnt rows
    const uint32_t buf_l1 = cbs.get_write_ptr();
    constexpr uint32_t BUF = TILE_BYTES + ROW;
    const uint32_t zero_l1 = buf_l1 + 2 * BUF;  // 32 zero rows
    const uint32_t rows_l1 = zero_l1 + 32 * ROW_BYTES;
    const uint32_t wb_l1 = rows_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * MAX_SLOTS * 4;
    for (uint32_t i = 0; i < 32 * ROW_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();  // the zero rows' stores land in L1 before the NoC reads them
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint32_t* rowsv = reinterpret_cast<uint32_t*>(rows_l1);
    uint32_t* wbv = reinterpret_cast<uint32_t*>(wb_l1);
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);

    const auto chunk_of = [&](uint32_t lt) { return lt < R * (B + 1) ? lt / (B + 1) : R + (lt - R * (B + 1)) / B; };
    // reads of tile tt's routing tile and ltab row into buffer b, and its chunk's earlier counts if a new chunk
    uint32_t issued_chunk = 0xFFFFFFFFu;
    const auto issue = [&](uint32_t tt, uint32_t b) {
        const uint32_t h = tt / IX_T, c = chunk_of(tt % IX_T);
        if (h * IX_P + c != issued_chunk) {
            for (uint32_t cc = 0; cc < c; ++cc) {
                noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + cc * ROW), ROW, {.page_id = h * IX_P + cc}, {});
            }
            issued_chunk = h * IX_P + c;
        }
        noc.async_read(wl_acc, CoreLocalMem<uint32_t>(buf_l1 + b * BUF), TILE_BYTES, {.page_id = tt}, {});
        noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(buf_l1 + b * BUF + TILE_BYTES), ROW, {.page_id = tt}, {});
    };

    uint32_t pre[32];
    uint32_t rank[32];
    uint8_t nslots[32];
    uint32_t cur = 0xFFFFFFFFu;
    if (count > 0) {
        issue(start, 0);
    }
    noc.async_read_barrier();
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t tt = start + k, b = k & 1;
        invalidate_l1_cache();
        const uint32_t h = tt / IX_T, c = chunk_of(tt % IX_T);
        if (h * IX_P + c != cur) {  // the counts were read with this tile's routing tile (before the next issue)
            for (uint32_t e = 0; e < 32; ++e) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cntv[cc * 32 + e];
                }
                pre[e] = s;
            }
            cur = h * IX_P + c;
        }
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(buf_l1 + b * BUF);
        const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(buf_l1 + b * BUF + TILE_BYTES);
        for (uint32_t e = 0; e < 32; ++e) {
            rank[e] = pre[e] + ltrow[e];
        }
        uint32_t s_max = 1;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t* row = tile + (i >> 4) * 512 + (i & 15) * 16;
            uint32_t n = 0;
            for (uint32_t e = 0; e < 32; ++e) {
                const uint32_t bits = row[(e >> 4) * 256 + (e & 15)];
                if (bits - 1u < 0x7F800000u) {  // routed: weight > 0
                    const uint32_t r = (h * 32 + e) * IX_N + rank[e];
                    rank[e] = rank[e] + 1;
                    if (n < MAX_SLOTS && r < TABLE_ROWS) {
                        rowsv[i * MAX_SLOTS + n] = r;
                        wbv[i * MAX_SLOTS + n] = bits;
                        ++n;
                    }
                }
            }
            nslots[i] = n;
            s_max = n > s_max ? n : s_max;
        }
        // the next tile's routing tile: its counts would overwrite cnt rows only after this tile's pre is made
        if (k + 1 < count) {
            issue(tt + 1, b ^ 1);
        }
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = s_max;
        EX_STORE_FENCE();  // the meta store lands before the push
        cbm.push_back(1);
        cbw.reserve_back(MAX_SLOTS);
        const uint32_t w_tiles = cbw.get_write_ptr();
        cbx.reserve_back(s_max * DT);  // pushed per slot below (a push must not step over the ring's end)
        const uint32_t x_l1 = cbx.get_write_ptr();
        const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
        for (uint32_t s = 0; s < s_max; ++s) {
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_tiles + s * 4096);
            uint32_t xs = x_l1 + s * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            for (uint32_t i = 0; i < 32;) {
                if (s < nslots[i]) {
                    wt[(i < 16 ? 0 : 512) + (i & 15) * 16] = wbv[i * MAX_SLOTS + s];
                    noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + i * ROW_BYTES), ROW_BYTES,
                                   {.page_id = rowsv[i * MAX_SLOTS + s]}, {});  // fmt: skip
                    ++i;
                } else {  // a run of tokens without slot s: their zero rows in one read
                    uint32_t j = i;
                    for (; j < 32 && s >= nslots[j]; ++j) {
                        wt[(j < 16 ? 0 : 512) + (j & 15) * 16] = 0;
                    }
                    noc_async_read(zero_noc, xs + i * ROW_BYTES, (j - i) * ROW_BYTES);
                    i = j;
                }
            }
        }
        noc.async_read_barrier();
        for (uint32_t s = 0; s < s_max; ++s) {
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();  // the weight stores land before the push
        cbw.push_back(MAX_SLOTS);
    }
}
