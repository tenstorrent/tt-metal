// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter (ring_rs.py), reader of the work cores. reader_r2_combine.cpp's W @ Y per
// 32-token tile (this device's routed pairs of the tile's tokens, y rows packed densely, W the bf16 routing weights in
// fp32), over this core's tiles of each item of ring_rs_sched.hpp; from step 1 on the previous device's partial sum of
// the token tile (32 row-major rows, one 16 KB page of the ring buffer, read once READY counts the item's arrival) is
// one more K tile with W = identity: out = W @ Y + sum in the fp32 dest, rounded to bf16 once.
// Meta page per token tile: [kt].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "store_fence.hpp"
#include "r2_common.hpp"
#include "ring_rs_sched.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t r2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t info_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t buf_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t r = get_common_arg_val<uint32_t>(6);
#ifndef RC_CBASE
#define RC_CBASE 0
#endif
    // (a70 s23 MoE ring: the combine cores are the ids RC_CBASE .. RC_CBASE + RC_NC - 1)
#ifdef RC_CROWS  // a70 s24 (moe_ring): the combine cores are the grid rows below RC_CROWS, index column by column
    const uint32_t core_i = get_absolute_logical_x() * RC_CROWS + get_absolute_logical_y();
#else
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y() - RC_CBASE;
#endif

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t DT = get_compile_time_arg_val(4);
    constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(5);
    constexpr auto y_args = TensorAccessorArgs<6>();
    constexpr auto r2_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<r2_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto info_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();
    constexpr auto buf_args = TensorAccessorArgs<info_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TROW_BYTES = 32 * ROW_BYTES;  // a token tile's 32 rows (one ring buffer page)
    constexpr uint32_t TB = 32 * 32 * 2;
    constexpr uint32_t F32T = 32 * 32 * 4;
    constexpr uint32_t ROW = r2::ROW_WORDS * 4;
    constexpr uint32_t PAIRS = R2_K;          // pairs per token at most (top-k)
    constexpr uint32_t KTMAX = EX_SLOTS;      // K tiles: pairs + the sum
    constexpr uint32_t S = RC_S;
    constexpr uint32_t ITEMS = S * 2 * RC_C;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto r2_acc = TensorAccessor(r2_args, r2_addr, TB);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto info_acc = TensorAccessor(info_args, info_addr, r2::INFO_WORDS * 4);
    const auto buf_acc = TensorAccessor(buf_args, buf_addr, TROW_BYTES);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM));

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    // scratch: 2 x (routing tile | ltab row) | zeros | pair rows, tokens, weights | cnt rows (HL * P) | info | tile list
    const uint32_t buf_l1 = cbs.get_write_ptr();
    constexpr uint32_t BUF = TB + ROW;
    constexpr uint32_t ZERO_BYTES = F32T > ROW_BYTES ? F32T : ROW_BYTES;
    constexpr uint32_t ZERO_ROWS = ZERO_BYTES / ROW_BYTES;
    const uint32_t zero_l1 = buf_l1 + 2 * BUF;
    const uint32_t rows_l1 = zero_l1 + ZERO_BYTES;
    const uint32_t tok_l1 = rows_l1 + 32 * PAIRS * 4;
    const uint32_t wb_l1 = tok_l1 + 32 * PAIRS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * PAIRS * 4;
    const uint32_t info_l1 = cnt_l1 + IX_HL * IX_P * ROW;
    const uint32_t list_l1 = info_l1 + r2::INFO_WORDS * 4;
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint32_t* rowsv = reinterpret_cast<uint32_t*>(rows_l1);
    uint32_t* tokv = reinterpret_cast<uint32_t*>(tok_l1);
    uint32_t* wbv = reinterpret_cast<uint32_t*>(wb_l1);
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);
    const uint32_t* info = reinterpret_cast<const uint32_t*>(info_l1);
    // this core's token tiles in schedule order: tt | item << 20 (tt < 2^20)
    uint32_t* list = reinterpret_cast<uint32_t*>(list_l1);
    uint32_t count = 0;
    for (uint32_t i = 0; i < ITEMS; ++i) {
        const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
        uint32_t m0, m1;
        ring_rs::core_range(it.m, core_i, RC_ITEM_NC(it.k), &m0, &m1);
        for (uint32_t m = m0; m < m1; ++m) {
            list[count++] = ring_rs::token_tile<IX_T, RC_TS>(it, m) | (i << 20);
        }
    }
    ASSERT(count <= RC_MAXT);

    noc.async_read(info_acc, CoreLocalMem<uint32_t>(info_l1), r2::INFO_WORDS * 4, {.page_id = 0}, {});
    for (uint32_t q = 0; q < IX_HL * IX_P; ++q) {
        noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + q * ROW), 256, {.page_id = q}, {});
    }
    const auto issue = [&](uint32_t tt, uint32_t b) {
        const uint32_t h = tt / IX_T, t = tt % IX_T;
        const uint32_t bb = buf_l1 + b * BUF;
        noc.async_read(r2_acc, CoreLocalMem<uint32_t>(bb), TB, {.page_id = h * IX_T + t}, {});
        noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(bb + TB), 256, {.page_id = tt}, {});
    };

    uint32_t pre[r2::SLOTS];
    uint32_t rank[r2::SLOTS];
    uint32_t cur = 0xFFFFFFFFu;
    uint32_t waited = 0;
    uint32_t ywaited = 0, awaited[2] = {0, 0};  // (RC_MRING)
    (void)ywaited;
    (void)awaited;
    (void)waited;
    (void)ready;
    if (count > 0) {
        issue(list[0] & 0xFFFFFu, 0);
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    R2_SYNC();
    const uint32_t own = info[r2::I_CUTS + 3], prev = info[r2::I_CUTS + 4];
#ifndef RC_PSPLIT
#define RC_PSPLIT 0
#endif
#ifndef RC_RSPLIT
#define RC_RSPLIT 0
#endif
#if RC_RSPLIT  // mailbox: x_l1, x_lim, x_size, npairs, kpairs, rows_l1, zero_l1
    volatile tt_l1_ptr uint32_t* rs_mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1 + RC_MAXT * 4);
    volatile tt_l1_ptr uint32_t* rs_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_REQ));
    volatile tt_l1_ptr uint32_t* rs_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_DONE));
    rs_mb[5] = rows_l1;
    rs_mb[6] = zero_l1;
    EX_STORE_FENCE();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_RS_MB)) = list_l1 + RC_MAXT * 4;
#endif
#ifndef RC_DYN
#define RC_DYN 0
#endif
#if RC_PSPLIT || RC_DYN
    // a70 s24 RC_DYN: the plain combine, but the items of the two directions picked at run time (the direction whose
    // next item's sum has arrived first), so a late backward sum does not hold up the forward chain; writer per-op meta.
    // a70 s24 MoE ring, split combine: from hop 1 on each token tile is two ops. P: W @ Y of the hop (no sum) into
    // the partial buffer pbuf (as soon as the hop's y is written, not waiting for the accumulator); A: P + the arrived
    // sum (two K tiles with W = identity) into the ring buffer, run as soon as the sum arrived. So the accumulator chain
    // is one small add per hop instead of the whole W @ Y. Ops are picked at run time (A first when ready); the writer
    // gets one meta word per op (tt | item << 20 | P bit 28 | done-only bit 29) and counts its pbuf writes in the
    // semaphore RC_PDONE_SEM, which an A op waits for (its P landed). Hop 0 tiles: the plain combine (no sum).
    {
#if RC_PSPLIT
        const uint32_t pbuf_addr = get_common_arg_val<uint32_t>(7);
        const auto pbuf_acc = TensorAccessor(buf_args, pbuf_addr, TROW_BYTES);
        volatile tt_l1_ptr uint32_t* pdone = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_PDONE_SEM));
#endif
        CircularBuffer cbwm(RC_WMETA_CB);
        volatile tt_l1_ptr uint32_t* yready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_YREADY_SEM));
        const auto wmeta = [&](uint32_t v) {
            cbwm.reserve_back(1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbwm.get_write_ptr())[0] = v;
            EX_STORE_FENCE();
            cbwm.push_back(1);
        };
        const auto push_meta = [&](uint32_t kt, uint32_t tile_out) {
            cbm.reserve_back(1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = kt;
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[1] = tile_out;
            EX_STORE_FENCE();
            cbm.push_back(1);
        };
        // W @ Y of entry e (C: hop 0, P: hops >= 1); the hop's y is written (yready checked by the caller)
        const auto op_wy = [&](uint32_t e, bool sum) {  // (sum: the arrived sum as one more K tile, RC_DYN)
            const uint32_t tt = list[e] & 0xFFFFFu;
            const uint32_t h = tt / IX_T, t = tt % IX_T, c = r2::chunk_of(t);
            issue(tt, 0);
            noc.async_read_barrier();
            invalidate_l1_cache();
            R2_SYNC();
            if (h * IX_P + c != cur) {
                for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                    uint32_t s = 0;
                    for (uint32_t cc = 0; cc < c; ++cc) {
                        s += cntv[(h * IX_P + cc) * r2::ROW_WORDS + j];
                    }
                    pre[j] = s;
                }
                cur = h * IX_P + c;
            }
            const uint16_t* ids = reinterpret_cast<const uint16_t*>(buf_l1);
            const uint16_t* ws = ids + R2_K;
            const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(buf_l1 + TB);
            for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                rank[j] = pre[j] + ltrow[j];
            }
            uint32_t npairs = 0;
            for (uint32_t ti = 0; ti < 32; ++ti) {
                const uint32_t base = (ti >> 4) * 512 + (ti & 15) * 16;
                for (uint32_t q = 0; q < R2_K; ++q) {
                    const uint32_t w16 = ws[base + q];
                    if (!r2::routed(w16)) {
                        continue;
                    }
                    const uint32_t id = r2::bf16_int(ids[base + q]);
                    const uint32_t grp = id >> 5;
                    uint32_t j;
                    if (grp == own) {
                        j = id & 31;
                    } else if (grp == prev) {
                        j = 32 + (id & 31);
                    } else {
                        continue;
                    }
                    const uint32_t g = h * r2::SLOTS + j;
                    const bool in = info[r2::I_COUNTS + g] > 0;
                    const uint32_t rr = info[r2::I_BASE + g] + rank[j] - info[r2::I_SKIP + g];
                    rank[j] = rank[j] + 1;
                    if (in && rr < TABLE_ROWS) {
                        rowsv[npairs] = rr;
                        tokv[npairs] = ti;
                        wbv[npairs] = w16 << 16;
                        ++npairs;
                    }
                }
            }
            const uint32_t kp = (npairs + 31) >> 5;
            const uint32_t kt = sum ? kp + 1 : (kp == 0 ? 1 : kp);
            const uint32_t kpairs = sum ? kp : kt;
            push_meta(kt, (list[e] >> 20) >= (S - 1) * 2 * RC_C ? 1 : 0);
            for (uint32_t z = 0; z < ZERO_BYTES / 4; ++z) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[z] = 0;
            }
            EX_STORE_FENCE();
            cbw.reserve_back(KTMAX);
            const uint32_t w_l1 = cbw.get_write_ptr();
            for (uint32_t tq = 0; tq < kt; ++tq) {
                noc_async_read(zero_noc, w_l1 + tq * F32T, F32T);
            }
            cbx.reserve_back(kt * DT);
            const uint32_t x_l1 = cbx.get_write_ptr();
            const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
            if (sum) {
                uint32_t xs = x_l1 + kp * DT * 2048;
                xs = xs >= x_lim ? xs - x_size : xs;
                noc.async_read(buf_acc, CoreLocalMem<uint32_t>(xs), TROW_BYTES, {.page_id = tt}, {});
            }
            for (uint32_t tq = 0; tq < kpairs; ++tq) {
                uint32_t xs = x_l1 + tq * DT * 2048;
                xs = xs >= x_lim ? xs - x_size : xs;
                const uint32_t j0 = tq * 32;
                const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
                for (uint32_t j = j0; j < j1; ++j) {
                    noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                                   {.page_id = rowsv[j]}, {});  // fmt: skip
                }
                const uint32_t used = j1 > j0 ? j1 - j0 : 0;
                for (uint32_t rz = used; rz < 32; rz += ZERO_ROWS) {
                    const uint32_t nr = 32 - rz < ZERO_ROWS ? 32 - rz : ZERO_ROWS;
                    noc_async_read(zero_noc, xs + rz * ROW_BYTES, nr * ROW_BYTES);
                }
            }
            noc.async_read_barrier();
            for (uint32_t j = 0; j < npairs; ++j) {
                const uint32_t ti = tokv[j], col = j & 31;
                volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * F32T);
                wt[((ti >> 4) * 2 + (col >> 4)) * 256 + (ti & 15) * 16 + (col & 15)] = wbv[j];
            }
            if (sum) {  // identity W for the sum's K tile
                volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + kp * F32T);
                for (uint32_t ti = 0; ti < 32; ++ti) {
                    wt[((ti >> 4) * 2 + (ti >> 4)) * 256 + (ti & 15) * 16 + (ti & 15)] = 0x3F800000u;
                }
            }
            for (uint32_t tq = 0; tq < kt; ++tq) {
                cbx.push_back(DT);
            }
            EX_STORE_FENCE();
            cbw.push_back(KTMAX);
        };
#if RC_DYN
        // per direction: the next item (i = k 2 RC + p, the direction's parts p in order, then the next step); entries
        // of item i are list[istart[i] .. istart[i + 1])
        uint32_t istart[ITEMS + 1];
        {
            uint32_t e = 0;
            for (uint32_t i = 0; i <= ITEMS; ++i) {
                while (e < count && (list[e] >> 20) < i) {
                    ++e;
                }
                istart[i] = e;
            }
        }
        uint32_t nxt[2] = {0, RC_C};
        uint32_t ndone = 0;
        while (ndone < ITEMS) {
            invalidate_l1_cache();
            int pick = -1;
            for (uint32_t dir = 0; dir < 2; ++dir) {
                const uint32_t i = nxt[dir];
                if (i >= ITEMS) {
                    continue;
                }
                const uint32_t k = i / (2 * RC_C), pp = i % (2 * RC_C) - dir * RC_C;
                bool ok = *yready >= k + 1;
                if (ok && k > 0) {
                    volatile tt_l1_ptr uint32_t* ra =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM + dir));
                    ok = *ra >= (k - 1) * RC_C + pp + 1;
                }
                if (ok && (pick < 0 || i < nxt[pick])) {
                    pick = (int)dir;
                }
            }
            if (pick < 0) {
                continue;
            }
            const uint32_t i = nxt[pick];
            for (uint32_t e = istart[i]; e < istart[i + 1]; ++e) {
                op_wy(e, i >= 2 * RC_C);
                wmeta(list[e] & 0xFFFFFFFu);
            }
            wmeta((i << 20) | (1u << 29));
            ++ndone;
            const uint32_t pp = i % (2 * RC_C) - (uint32_t)pick * RC_C;
            nxt[pick] = pp + 1 < RC_C ? i + 1 : i - pp + 2 * RC_C;
        }
        return;
#endif
#if RC_PSPLIT
        // A op of entry e: P (pbuf) + the arrived sum (ring buffer), identity weights
        const auto op_add = [&](uint32_t e) {
            const uint32_t tt = list[e] & 0xFFFFFu, i = list[e] >> 20;
            push_meta(2, i >= (S - 1) * 2 * RC_C ? 1 : 0);
            for (uint32_t z = 0; z < ZERO_BYTES / 4; ++z) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[z] = 0;
            }
            EX_STORE_FENCE();
            cbw.reserve_back(KTMAX);
            const uint32_t w_l1 = cbw.get_write_ptr();
            noc_async_read(zero_noc, w_l1, F32T);
            noc_async_read(zero_noc, w_l1 + F32T, F32T);
            cbx.reserve_back(2 * DT);
            const uint32_t x_l1 = cbx.get_write_ptr();
            const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
            uint32_t x1 = x_l1 + DT * 2048;
            x1 = x1 >= x_lim ? x1 - x_size : x1;
            noc.async_read(pbuf_acc, CoreLocalMem<uint32_t>(x_l1), TROW_BYTES, {.page_id = tt}, {});
            noc.async_read(buf_acc, CoreLocalMem<uint32_t>(x1), TROW_BYTES, {.page_id = tt}, {});
            noc.async_read_barrier();
            for (uint32_t q = 0; q < 2; ++q) {
                volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + q * F32T);
                for (uint32_t ti = 0; ti < 32; ++ti) {
                    wt[((ti >> 4) * 2 + (ti >> 4)) * 256 + (ti & 15) * 16 + (ti & 15)] = 0x3F800000u;
                }
            }
            cbx.push_back(DT);
            cbx.push_back(DT);
            EX_STORE_FENCE();
            cbw.push_back(KTMAX);
        };
        // hop 0: the plain combine, item by item, a done marker after each item
        uint32_t e = 0;
        do {
            invalidate_l1_cache();
        } while (*yready < 1);
        for (uint32_t i = 0; i < 2 * RC_C; ++i) {
            for (; e < count && (list[e] >> 20) == i; ++e) {
                op_wy(e, false);
                wmeta(list[e]);
            }
            wmeta((i << 20) | (1u << 29));
        }
        const uint32_t e1 = e;  // first entry of hop 1
        uint32_t pe = e1, ae = e1, ai = 2 * RC_C;
        uint32_t ps = 0;  // P ops issued
        while (ai < ITEMS) {
            if (ae >= count || (list[ae] >> 20) != ai) {  // item ai has no (more) tiles here: its done marker
                wmeta((ai << 20) | (1u << 29));
                ++ai;
                continue;
            }
            invalidate_l1_cache();
            bool a_ok = pe > ae;
            if (a_ok) {
                const uint32_t p = ai % (2 * RC_C), dir = p < RC_C ? 0 : 1, pp = p - dir * RC_C;
                const uint32_t need = (ai / (2 * RC_C) - 1) * RC_C + pp + 1;
                volatile tt_l1_ptr uint32_t* ra =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM + dir));
                a_ok = *ra >= need;
            }
            if (a_ok) {
                do {
                    invalidate_l1_cache();
                } while (*pdone < ae - e1 + 1);  // this tile's P landed in pbuf
                op_add(ae);
                wmeta(list[ae] & 0xFFFFFFFu);
                ++ae;
                continue;
            }
            if (pe < count && *yready >= (list[pe] >> 20) / (2 * RC_C) + 1) {
                op_wy(pe, false);
                wmeta((list[pe] & 0xFFFFFFFu) | (1u << 28));
                ++pe;
                ++ps;
            }
        }
        (void)ps;
        return;
#endif
    }
#endif
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t tt = list[k] & 0xFFFFFu, i = list[k] >> 20, b = k & 1;
        const bool has_sum = i >= 2 * RC_C;  // steps >= 1
        noc.async_read_barrier();  // this tile's routing (issued last round)
        invalidate_l1_cache();
        R2_SYNC();
        const uint32_t h = tt / IX_T, t = tt % IX_T, c = r2::chunk_of(t);
        if (h * IX_P + c != cur) {
            for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cntv[(h * IX_P + cc) * r2::ROW_WORDS + j];
                }
                pre[j] = s;
            }
            cur = h * IX_P + c;
        }
        const uint32_t bb = buf_l1 + b * BUF;
        const uint16_t* ids = reinterpret_cast<const uint16_t*>(bb);
        const uint16_t* ws = ids + R2_K;  // (R2_PACK1: ids in columns 0 .. K - 1, weights in K .. 2K - 1)
        const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(bb + TB);
        for (uint32_t j = 0; j < r2::SLOTS; ++j) {
            rank[j] = pre[j] + ltrow[j];
        }
        uint32_t npairs = 0;
        for (uint32_t ti = 0; ti < 32; ++ti) {
            const uint32_t base = (ti >> 4) * 512 + (ti & 15) * 16;
            for (uint32_t q = 0; q < R2_K; ++q) {
                const uint32_t w16 = ws[base + q];
                if (!r2::routed(w16)) {
                    continue;
                }
                const uint32_t id = r2::bf16_int(ids[base + q]);
                const uint32_t grp = id >> 5;
                uint32_t j;
                if (grp == own) {
                    j = id & 31;
                } else if (grp == prev) {
                    j = 32 + (id & 31);
                } else {
                    continue;
                }
                const uint32_t g = h * r2::SLOTS + j;
                const bool in = info[r2::I_COUNTS + g] > 0;  // expert g runs on this device (whole experts move)
                const uint32_t rr = info[r2::I_BASE + g] + rank[j] - info[r2::I_SKIP + g];
                rank[j] = rank[j] + 1;
                if (in && rr < TABLE_ROWS) {
                    rowsv[npairs] = rr;
                    tokv[npairs] = ti;
                    wbv[npairs] = w16 << 16;
                    ++npairs;
                }
            }
        }
        if (k + 1 < count) {
            issue(list[k + 1] & 0xFFFFFu, b ^ 1);
        }
        const uint32_t kp = (npairs + 31) >> 5;
        const uint32_t kt = has_sum ? kp + 1 : (kp == 0 ? 1 : kp);
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = kt;
        // RC_TILEOUT: the last step's tiles (this device's own shard) are packed as tiles (the output is TILE)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[1] =
            ((RC_TILEOUT || RC_MRING) && i >= (S - 1) * 2 * RC_C) ? 1 : 0;
        EX_STORE_FENCE();
        cbm.push_back(1);
        for (uint32_t z = 0; z < ZERO_BYTES / 4; ++z) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[z] = 0;
        }
        EX_STORE_FENCE();
        cbw.reserve_back(KTMAX);
        const uint32_t w_l1 = cbw.get_write_ptr();
        for (uint32_t tq = 0; tq < kt; ++tq) {
            noc_async_read(zero_noc, w_l1 + tq * F32T, F32T);
        }
        cbx.reserve_back(kt * DT);
        const uint32_t x_l1 = cbx.get_write_ptr();
        const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
        const uint32_t kpairs = has_sum ? kp : kt;  // K tiles of pairs (or one zero tile)
#if RC_MRING
        // a70 s23 MoE ring: the hop's y rows are written by the expert cores of this program: wait until the gate has
        // seen every expert core's y of hop k (RC_YREADY_SEM counts hops)
        {
#if defined(RC_MLAST) && RC_MLAST  // step k combines the experts' hop k + 1 (the last step: hop 0)
            const uint32_t hop = (i / (2 * RC_C) + 1) % S;
#else
            const uint32_t hop = i / (2 * RC_C);
#endif
            if (ywaited < hop + 1) {
                volatile tt_l1_ptr uint32_t* yready =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_YREADY_SEM));
                do {
                    invalidate_l1_cache();
                } while (*yready < hop + 1);
                ywaited = hop + 1;
            }
        }
#endif
#if RC_RSPLIT
        // a70 s24: the odd K tiles' y rows are read by the writer RISC (its own NoC), the even ones here: the request
        // (mailbox in the scratch after the tile list, its address in semaphore RC_RS_MB) is sequence k + 1
        rs_mb[0] = x_l1;
        rs_mb[1] = x_lim;
        rs_mb[2] = x_size;
        rs_mb[3] = npairs;
        rs_mb[4] = kpairs;
        EX_STORE_FENCE();
        *rs_req = k + 1;
        constexpr uint32_t TQ_STEP = 2;
#else
        constexpr uint32_t TQ_STEP = 1;
#endif
        for (uint32_t tq = 0; tq < kpairs; tq += TQ_STEP) {
            uint32_t xs = x_l1 + tq * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            const uint32_t j0 = tq * 32;
            const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
            for (uint32_t j = j0; j < j1; ++j) {
                noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                               {.page_id = rowsv[j]}, {});  // fmt: skip
            }
            const uint32_t used = j1 > j0 ? j1 - j0 : 0;
            for (uint32_t rz = used; rz < 32; rz += ZERO_ROWS) {
                const uint32_t nr = 32 - rz < ZERO_ROWS ? 32 - rz : ZERO_ROWS;
                noc_async_read(zero_noc, xs + rz * ROW_BYTES, nr * ROW_BYTES);
            }
        }
        if (has_sum) {
#if RC_MRING
            // a70 s23: per direction, the gate counts the arrived parts in order (hop k part pp: (k - 1) RC + pp + 1)
            {
                const uint32_t p = i % (2 * RC_C), dir = p < RC_C ? 0 : 1, pp = p - dir * RC_C;
                const uint32_t need = (i / (2 * RC_C) - 1) * RC_C + pp + 1;
                if (awaited[dir] < need) {
                    volatile tt_l1_ptr uint32_t* ra =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM + dir));
                    do {
                        invalidate_l1_cache();
                    } while (*ra < need);
                    awaited[dir] = need;
                }
            }
#else
            const uint32_t need = i - 2 * RC_C + 1;  // items of steps >= 1 up to this one (the gate's count)
            if (waited < need) {
                do {
                    invalidate_l1_cache();
                } while (*ready < need);
                waited = need;
            }
#endif
            uint32_t xs = x_l1 + kp * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            noc.async_read(buf_acc, CoreLocalMem<uint32_t>(xs), TROW_BYTES, {.page_id = tt}, {});
        }
        noc.async_read_barrier();
        for (uint32_t j = 0; j < npairs; ++j) {
            const uint32_t ti = tokv[j], col = j & 31;
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * F32T);
            wt[((ti >> 4) * 2 + (col >> 4)) * 256 + (ti & 15) * 16 + (col & 15)] = wbv[j];
        }
        if (has_sum) {  // identity W for the sum's K tile: token ti takes row ti of the sum
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + kp * F32T);
            for (uint32_t ti = 0; ti < 32; ++ti) {
                wt[((ti >> 4) * 2 + (ti >> 4)) * 256 + (ti & 15) * 16 + (ti & 15)] = 0x3F800000u;
            }
        }
#if RC_RSPLIT
        do {  // the writer's half landed (and it no longer reads this tile's row list)
            invalidate_l1_cache();
        } while (*rs_done < k + 1);
#endif
        for (uint32_t tq = 0; tq < kt; ++tq) {
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();
        cbw.push_back(KTMAX);
    }
}
