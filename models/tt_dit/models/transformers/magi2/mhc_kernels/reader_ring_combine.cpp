// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring combine (ring_experts.combine_ring), reader: reader_combine_dense.cpp's per token tile work (the routed
// rows packed densely, W from the routing weights, the index scan's masks) over this core's tiles of each item of
// ring_combine_sched.hpp, plus, from step 1 on, the previous device's partial sum of the token tile (DT bf16 tiles of
// the ring buffer, read once READY counts the item's arrival). Meta page per token tile: [kt, has_sum].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"
#include "ring_combine_sched.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t mtab_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t buf_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t r = get_common_arg_val<uint32_t>(6);
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t DT = get_compile_time_arg_val(4);
    constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(6);
    constexpr auto y_args = TensorAccessorArgs<7>();
    constexpr auto wl_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<wl_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto buf_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 4;
    constexpr uint32_t BF_TILE = 32 * 32 * 2;
    constexpr uint32_t ROW = 32 * 4;
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;
    constexpr uint32_t KTMAX = MAX_SLOTS;
    constexpr uint32_t B = IX_T / IX_P, R = IX_T % IX_P;
    constexpr uint32_t S = RC_S;
    constexpr uint32_t ITEMS = S * 2 * RC_C;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto wl_acc = TensorAccessor(wl_args, wl_addr, TILE_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto mtab_acc = TensorAccessor(ltab_args, mtab_addr, ROW);
    const auto buf_acc = TensorAccessor(buf_args, buf_addr, BF_TILE);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM));

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr), cbsum(cb_sum);
    cbs.reserve_back(1);
    const uint32_t buf_l1 = cbs.get_write_ptr();
    constexpr uint32_t BUF = TILE_BYTES + 2 * ROW;  // wl tile | ltab row | mtab row
    constexpr uint32_t ZERO_BYTES = TILE_BYTES > ROW_BYTES ? TILE_BYTES : ROW_BYTES;
    constexpr uint32_t ZERO_ROWS = ZERO_BYTES / ROW_BYTES;
    const uint32_t zero_l1 = buf_l1 + BUF;
    const uint32_t rows_l1 = zero_l1 + ZERO_BYTES;
    const uint32_t tok_l1 = rows_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t wb_l1 = tok_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * MAX_SLOTS * 4;
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint32_t* rowsv = reinterpret_cast<uint32_t*>(rows_l1);
    uint32_t* tokv = reinterpret_cast<uint32_t*>(tok_l1);
    uint32_t* wbv = reinterpret_cast<uint32_t*>(wb_l1);
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);
    const auto chunk_of = [&](uint32_t lt) { return lt < R * (B + 1) ? lt / (B + 1) : R + (lt - R * (B + 1)) / B; };

    uint32_t pre[32];
    uint32_t rank[32];
    uint32_t cur = 0xFFFFFFFFu;
    uint32_t waited = 0;
    for (uint32_t i = 0; i < ITEMS; ++i) {
        const ring_combine::Item it = ring_combine::item<S, RC_C, RC_TS, RC_HL>(r, i);
        uint32_t m0, m1;
        ring_combine::core_range(it.m, core_i, RC_NC, &m0, &m1);
        const bool has_sum = it.k > 0;
        if (has_sum && m1 > m0) {
            const uint32_t need = i - 2 * RC_C + 1;  // items of steps >= 1 up to this one (the gate's count)
            if (waited < need) {
                do {
                    invalidate_l1_cache();
                } while (*ready < need);
                waited = need;
            }
        }
        for (uint32_t m = m0; m < m1; ++m) {
            const uint32_t tt = ring_combine::token_tile<IX_T, RC_TS>(it, m);
            const uint32_t h = tt / IX_T, c = chunk_of(tt % IX_T);
            if (h * IX_P + c != cur) {
                for (uint32_t cc = 0; cc < c; ++cc) {
                    noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + cc * ROW), ROW, {.page_id = h * IX_P + cc}, {});
                }
            }
            noc.async_read(wl_acc, CoreLocalMem<uint32_t>(buf_l1), TILE_BYTES, {.page_id = tt}, {});
            noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(buf_l1 + TILE_BYTES), ROW, {.page_id = tt}, {});
            noc.async_read(mtab_acc, CoreLocalMem<uint32_t>(buf_l1 + TILE_BYTES + ROW), ROW, {.page_id = tt}, {});
            if (has_sum) {
                cbsum.reserve_back(DT);
                const uint32_t sl = cbsum.get_write_ptr();
                for (uint32_t j = 0; j < DT; ++j) {
                    noc.async_read(buf_acc, CoreLocalMem<uint32_t>(sl + j * BF_TILE), BF_TILE, {.page_id = tt * DT + j}, {});
                }
            }
            noc.async_read_barrier();
            invalidate_l1_cache();
            if (has_sum) {
                cbsum.push_back(DT);
            }
            if (h * IX_P + c != cur) {
                for (uint32_t e = 0; e < 32; ++e) {
                    uint32_t sacc = 0;
                    for (uint32_t cc = 0; cc < c; ++cc) {
                        sacc += cntv[cc * 32 + e];
                    }
                    pre[e] = sacc;
                }
                cur = h * IX_P + c;
            }
            const uint32_t* tile = reinterpret_cast<const uint32_t*>(buf_l1);
            const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(buf_l1 + TILE_BYTES);
            const uint32_t* mrow = reinterpret_cast<const uint32_t*>(buf_l1 + TILE_BYTES + ROW);
            for (uint32_t e = 0; e < 32; ++e) {
                rank[e] = pre[e] + ltrow[e];
            }
            uint32_t npairs = 0;
            for (uint32_t ti = 0; ti < 32; ++ti) {
                uint32_t mk = mrow[ti];
                uint32_t nn = 0;
                const uint32_t* row = tile + (ti >> 4) * 512 + (ti & 15) * 16;
                while (mk != 0) {
                    const uint32_t e = __builtin_ctz(mk);
                    mk &= mk - 1;
                    const uint32_t bits = row[(e >> 4) * 256 + (e & 15)];
                    const uint32_t rr = (h * 32 + e) * IX_N + rank[e];
                    rank[e] = rank[e] + 1;
                    if (nn < MAX_SLOTS && rr < TABLE_ROWS) {
                        rowsv[npairs] = rr;
                        tokv[npairs] = ti;
                        wbv[npairs] = bits;
                        ++npairs;
                        ++nn;
                    }
                }
            }
            const uint32_t kt = npairs == 0 ? 1 : (npairs + 31) >> 5;
            cbm.reserve_back(1);
            volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr());
            meta[0] = kt;
            meta[1] = has_sum ? 1 : 0;
            EX_STORE_FENCE();
            cbm.push_back(1);
            for (uint32_t q = 0; q < ZERO_BYTES / 4; ++q) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[q] = 0;
            }
            EX_STORE_FENCE();
            cbw.reserve_back(KTMAX);
            const uint32_t w_l1 = cbw.get_write_ptr();
            for (uint32_t t = 0; t < kt; ++t) {
                noc_async_read(zero_noc, w_l1 + t * TILE_BYTES, TILE_BYTES);
            }
            cbx.reserve_back(kt * DT);
            const uint32_t x_l1 = cbx.get_write_ptr();
            const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
            for (uint32_t t = 0; t < kt; ++t) {
                uint32_t xs = x_l1 + t * DT * 2048;
                xs = xs >= x_lim ? xs - x_size : xs;
                const uint32_t j0 = t * 32;
                const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
                for (uint32_t j = j0; j < j1; ++j) {
                    noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                                   {.page_id = rowsv[j]}, {});
                }
                const uint32_t used = j1 > j0 ? j1 - j0 : 0;
                for (uint32_t q = used; q < 32; q += ZERO_ROWS) {
                    const uint32_t nr = 32 - q < ZERO_ROWS ? 32 - q : ZERO_ROWS;
                    noc_async_read(zero_noc, xs + q * ROW_BYTES, nr * ROW_BYTES);
                }
            }
            noc.async_read_barrier();
            for (uint32_t j = 0; j < npairs; ++j) {
                const uint32_t ti = tokv[j], col = j & 31;
                volatile tt_l1_ptr uint32_t* wt =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * TILE_BYTES);
                wt[((ti >> 4) * 2 + (col >> 4)) * 256 + (ti & 15) * 16 + (col & 15)] = wbv[j];
            }
            for (uint32_t t = 0; t < kt; ++t) {
                cbx.push_back(DT);
            }
            EX_STORE_FENCE();
            cbw.push_back(KTMAX);
        }
    }
}
