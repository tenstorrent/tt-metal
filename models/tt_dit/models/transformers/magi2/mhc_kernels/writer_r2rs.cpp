// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter (ring_rs.py), writer of the work cores: each token tile's 32 untilized rows, at
// steps 0 .. S - 2 into the ring buffer (one 16 KB page per token tile; the senders pass it on), at step S - 1 (this
// device's own shard) into the output [HL * R, d] row-major (row (h * TS + t) * 32 + i). After its tiles of a sent item
// (none is fine) the core adds one to the DONE semaphore of that item's direction's senders (one per link).
// Common runtime args: 0 buffer, 1 output, 2 ring index r, then per link the noc x, y of the forward sender, then of
// the backward sender.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ring_rs_sched.hpp"

void kernel_main() {
    const uint32_t buf_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr auto buf_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<buf_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TROW_BYTES = 32 * ROW_BYTES;
    constexpr uint32_t S = RC_S, L = RC_LW;  // L: sender shares per direction (links x workers per link)
    const auto buf_acc = TensorAccessor(buf_args, buf_addr, TROW_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, RC_TILEOUT ? 2048 : ROW_BYTES);
#ifndef RC_CBASE
#define RC_CBASE 0
#endif
#ifdef RC_CROWS  // a70 s24 (moe_ring): the combine cores are the grid rows below RC_CROWS, index column by column
    const uint32_t core_i = get_absolute_logical_x() * RC_CROWS + get_absolute_logical_y();
#else
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y() - RC_CBASE;
#endif
    // per-item done counters on the senders (persistent L1, same address on each sender core; the sender clears each
    // after use): a core may run items ahead of others, so one running count would not say an item is complete
    const uint32_t done = get_common_arg_val<uint32_t>(3 + 4 * L);
    uint32_t idx[2] = {0, 0};

    Noc noc;
    CircularBuffer cbo(cb_out);
#ifndef RC_PSPLIT
#define RC_PSPLIT 0
#endif
#ifndef RC_DYN
#define RC_DYN 0
#endif
#if RC_PSPLIT || RC_DYN  // a70 s24 MoE ring, split combine / run-time item order (reader_r2rs.cpp): a meta word per op
    {
#if RC_PSPLIT
        const auto pbuf_acc = TensorAccessor(buf_args, get_common_arg_val<uint32_t>(4 + 4 * L), TROW_BYTES);
        volatile tt_l1_ptr uint32_t* pdone = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_PDONE_SEM));
#else
        const auto& pbuf_acc = buf_acc;
        uint32_t pdone_dummy = 0;
        uint32_t* pdone = &pdone_dummy;
#endif
        CircularBuffer cbwm(RC_WMETA_CB);
        uint32_t pcount = 0, items_done = 0;
        while (items_done < S * 2 * RC_C) {
            cbwm.wait_front(1);
            invalidate_l1_cache();
            const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbwm.get_read_ptr())[0];
            cbwm.pop_front(1);
            if (v & (1u << 29)) {  // item done marker: one count on its direction's senders
                const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, (v >> 20) & 0xFFu);
                const uint32_t dir = it.p < RC_C ? 0 : 1;
                for (uint32_t l = 0; l < L; ++l) {
                    const uint32_t x = get_common_arg_val<uint32_t>(3 + 2 * (dir * L + l));
                    const uint32_t y = get_common_arg_val<uint32_t>(4 + 2 * (dir * L + l));
                    noc_semaphore_inc(get_noc_addr(x, y, done + 4 * idx[dir]), 1);
                }
                noc_async_atomic_barrier();
                ++idx[dir];
                ++items_done;
                continue;
            }
            const uint32_t tt = v & 0xFFFFFu;
            const bool to_p = (v >> 28) & 1u;
            cbo.wait_front(DT);
            if (to_p) {
                noc.async_write(cbo, pbuf_acc, TROW_BYTES, {.offset_bytes = 0}, {.page_id = tt});
            } else {
                noc.async_write(cbo, buf_acc, TROW_BYTES, {.offset_bytes = 0}, {.page_id = tt});
            }
            noc.async_write_barrier();
            cbo.pop_front(DT);
            if (to_p) {
                *pdone = ++pcount;
            }
        }
        (void)out_acc;
        return;
    }
#endif
#ifndef RC_RSPLIT
#define RC_RSPLIT 0
#endif
#if RC_RSPLIT
    // a70 s24: the reader's odd K tiles of y rows, read here (this RISC's NoC) on the reader's request
    constexpr auto y_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(4 + 4 * L), ROW_BYTES);
    volatile tt_l1_ptr uint32_t* rs_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_REQ));
    volatile tt_l1_ptr uint32_t* rs_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_DONE));
    uint32_t served = 0;
    constexpr uint32_t F32T_ = 32 * 32 * 4;
    constexpr uint32_t ZB = F32T_ > ROW_BYTES ? F32T_ : ROW_BYTES;
    constexpr uint32_t ZR = ZB / ROW_BYTES;
    const auto serve = [&]() {
        invalidate_l1_cache();
        if (*rs_req <= served) {
            return;
        }
        volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_MB)));
        const uint32_t x_l1 = mb[0], x_lim = mb[1], x_size = mb[2], npairs = mb[3], kpairs = mb[4];
        const uint32_t* rowsv = reinterpret_cast<const uint32_t*>(mb[5]);
        const uint64_t zero_noc = get_noc_addr(mb[6]);
        for (uint32_t tq = 1; tq < kpairs; tq += 2) {
            uint32_t xs = x_l1 + tq * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            const uint32_t j0 = tq * 32;
            const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
            for (uint32_t j = j0; j < j1; ++j) {
                noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                               {.page_id = rowsv[j]}, {});  // fmt: skip
            }
            const uint32_t used = j1 > j0 ? j1 - j0 : 0;
            for (uint32_t rz = used; rz < 32; rz += ZR) {
                const uint32_t nr = 32 - rz < ZR ? 32 - rz : ZR;
                noc_async_read(zero_noc, xs + rz * ROW_BYTES, nr * ROW_BYTES);
            }
        }
        noc.async_read_barrier();
        ++served;
        *rs_done = served;
    };
#endif
    for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
        const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
        uint32_t m0, m1;
        ring_rs::core_range(it.m, core_i, RC_ITEM_NC(it.k), &m0, &m1);
        // (a70 s23 MoE ring: every hop's sums go to the ring buffer; the senders take the last hop's to the owner)
#ifndef RC_MLAST
#define RC_MLAST 0
#endif
        // (RC_MLAST: the last step is the own shard's final sum: straight to the output tiles)
        const bool last = (!RC_MRING || RC_MLAST) && it.k == S - 1;
        for (uint32_t m = m0; m < m1; ++m) {
#if RC_RSPLIT
            while (!cbo.pages_available_at_front(DT)) {
                serve();
            }
#endif
            cbo.wait_front(DT);
            if (last) {
                const uint32_t lt = ring_rs::local_tile<RC_TS>(it, m);
#if RC_TILEOUT  // output [1, HL, R, d] TILE: the tile-row's DT tiles
                for (uint32_t j = 0; j < DT; ++j) {
                    noc.async_write(cbo, out_acc, 2048, {.offset_bytes = j * 2048}, {.page_id = lt * DT + j});
                }
#else
                for (uint32_t q = 0; q < 32; ++q) {
                    noc.async_write(cbo, out_acc, ROW_BYTES, {.offset_bytes = q * ROW_BYTES}, {.page_id = lt * 32 + q});
                }
#endif
            } else {
                const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, m);
                noc.async_write(cbo, buf_acc, TROW_BYTES, {.offset_bytes = 0}, {.page_id = tt});
            }
            noc.async_write_barrier();
            cbo.pop_front(DT);
        }
        if (!last) {
            const uint32_t dir = it.p < RC_C ? 0 : 1;
            for (uint32_t l = 0; l < L; ++l) {
                const uint32_t x = get_common_arg_val<uint32_t>(3 + 2 * (dir * L + l));
                const uint32_t y = get_common_arg_val<uint32_t>(4 + 2 * (dir * L + l));
                noc_semaphore_inc(get_noc_addr(x, y, done + 4 * idx[dir]), 1);
            }
            noc_async_atomic_barrier();
            ++idx[dir];
        }
    }
}
