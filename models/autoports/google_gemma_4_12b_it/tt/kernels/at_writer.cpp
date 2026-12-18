// SPDX-License-Identifier: Apache-2.0
// Fused decode attention (P2) writer (BRISC): the reduce scaler tile, the column masks of the masked chunks, the
// cross-worker partial exchange of the split reduction (send to the block 2^l below at the round of this block's
// lowest set bit; receive from the block 2^l above at the rounds before, into inbox slot l), and at the root the
// scatter of the group's q-head rows into the concat-heads layout: output core n = q head n, tile row u = user u.
//
// With AT_V_WRITER it also reads the V chunks (on its NoC, beside the reader's K reads).
//
// Compile-time args: cb_scale, cb_mask, cb_wscr, cb_io, cb_im, cb_il, cb_so, cb_sm, cb_sl, cb_fin, cb_v,
//                    B, G, S, DHt, BT, NKV, WIN, CK, ipw, R, rounds, nlev, HPG, TH, ktb, MAXE, RB,
//                    then TensorAccessor args: pos, v, page_table
// Runtime args: w, pos_addr, out_addr, v_addr, pt_addr, pt_page_bytes, vnew_addr, 8 output cores (x, y),
//               W worker cores (x, y), B user cores (x, y)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/debug/kernel_profiler.hpp"
#include "at_geom.hpp"
#include "at_bfp.hpp"

constexpr uint32_t cb_scale = get_compile_time_arg_val(0);
constexpr uint32_t cb_mask = get_compile_time_arg_val(1);
constexpr uint32_t cb_wscr = get_compile_time_arg_val(2);
constexpr uint32_t cb_io = get_compile_time_arg_val(3);
constexpr uint32_t cb_im = get_compile_time_arg_val(4);
constexpr uint32_t cb_il = get_compile_time_arg_val(5);
constexpr uint32_t cb_so = get_compile_time_arg_val(6);
constexpr uint32_t cb_sm = get_compile_time_arg_val(7);
constexpr uint32_t cb_sl = get_compile_time_arg_val(8);
constexpr uint32_t cb_fin = get_compile_time_arg_val(9);
constexpr uint32_t cb_v = get_compile_time_arg_val(10);
constexpr uint32_t B = get_compile_time_arg_val(11);
constexpr uint32_t G = get_compile_time_arg_val(12);
constexpr uint32_t S = get_compile_time_arg_val(13);
constexpr uint32_t DHt = get_compile_time_arg_val(14);
constexpr uint32_t BT = get_compile_time_arg_val(15);
constexpr uint32_t NKV = get_compile_time_arg_val(16);
constexpr uint32_t WIN = get_compile_time_arg_val(17);
constexpr uint32_t CK = get_compile_time_arg_val(18);
constexpr uint32_t ipw = get_compile_time_arg_val(19);
constexpr uint32_t rounds = get_compile_time_arg_val(21);
constexpr uint32_t HPG = get_compile_time_arg_val(23);
constexpr uint32_t TH = get_compile_time_arg_val(24);
constexpr uint32_t ktb = get_compile_time_arg_val(25);
constexpr uint32_t MAXE = get_compile_time_arg_val(26);
constexpr uint32_t RB = get_compile_time_arg_val(27);
constexpr uint32_t TA0 = 28;
constexpr uint32_t TILE = TH * 64;  // q-row tile bytes ([TH, 32] bf16: face 0 then face 1, TH rows of 16 each)
constexpr uint32_t NEG_INF = 0xFF80u;

// mask tile ([TH, 32]): column c of key tile `tile` is 0 when the key is in [lo, p] and in the split, else -inf;
// all rows alike
inline void fill_mask(uint32_t l1, uint32_t tile, uint32_t end, uint32_t lo, uint32_t p) {
    volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t half = 0; half < 2; ++half) {
        uint32_t wv[8];
        for (uint32_t c2 = 0; c2 < 8; ++c2) {
            uint32_t v2 = 0;
            for (uint32_t e = 0; e < 2; ++e) {
                const uint32_t kp = tile * 32 + half * 16 + c2 * 2 + e;
                const bool ok = tile < end && kp >= lo && kp <= p;
                v2 |= (ok ? 0u : NEG_INF) << (16 * e);
            }
            wv[c2] = v2;
        }
        volatile tt_l1_ptr uint32_t* f = tp + half * TH * 8;
        for (uint32_t r = 0; r < TH; ++r) {
            for (uint32_t c2 = 0; c2 < 8; ++c2) {
                f[r * 8 + c2] = wv[c2];
            }
        }
    }
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w = get_arg_val<uint32_t>(a++);
    if (w == 0xFFFFFFFFu) {
        return;  // not a worker (the program spans the grid so its binaries go out by multicast)
    }
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt_page = get_arg_val<uint32_t>(a++);
    const uint32_t vnew_addr = get_arg_val<uint32_t>(a++);
    const uint32_t oc0 = a;
    const uint32_t wc0 = oc0 + 16;
    const uint32_t uc0 = wc0 + 2 * (B * G * S / ipw);

    constexpr auto pos_args = TensorAccessorArgs<TA0>();
    const auto pos_t = TensorAccessor(pos_args, pos_addr, B * 4);
    constexpr auto v_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    const auto vc = TensorAccessor(v_args, v_addr, ktb);
    const auto pt = TensorAccessor(pt_args, pt_addr, pt_page);
#ifdef AT_KV_UPDATE
    constexpr auto v8_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    const auto v8 = TensorAccessor(v8_args, vnew_addr, 544);
#endif

    const uint32_t item0 = w * ipw;
    const uint32_t u = item0 / (G * S);
    const uint32_t g = (item0 / S) % G;
    const uint32_t j0 = item0 % S;
    const uint32_t b = j0 / ipw;  // block index inside the reduction

    // inbox slot bases (CB base addresses, the same on every worker core)
    const uint32_t io_base = get_write_ptr(cb_io);
    const uint32_t im_base = get_write_ptr(cb_im);
    const uint32_t il_base = get_write_ptr(cb_il);

    // reduce scaler ([TH, 32]: 1.0 in row 0 of each face, zeros elsewhere; the kernel-lib helper wants 16-row faces)
    cb_reserve_back(cb_scale, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scale));
        for (uint32_t i = 0; i < TILE / 4; ++i) {
            sp[i] = 0;
        }
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t c2 = 0; c2 < 8; ++c2) {
                sp[f * TH * 8 + c2] = 0x3F803F80u;
            }
        }
    }
    cb_push_back(cb_scale, 1);

    const uint32_t scr = get_write_ptr(cb_wscr);
    noc_async_read(pos_t.get_noc_addr(0), scr, 64);
    noc_async_read_barrier();
    const int32_t pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr)[u];
    const AtGeom gm = at_geom(pos, WIN, S, CK);
#ifdef AT_KV_UPDATE
    // only the worker of the split holding the current position updates: it fetches the step's new tiles of its kv
    // head (P1's bfp8 copies, row u = this user, 576 B apart) now, under its first reads (the chunk barrier covers
    // them)
    if (pos >= 0 && gm.nne - 1 >= j0 && gm.nne - 1 < j0 + ipw) {
        for (uint32_t d = 0; d < DHt; ++d) {
            noc_async_read(v8.get_noc_addr(((item0 / S) % G) * DHt + d), scr + MAXE * 4 + d * 576, 544);
        }
    }
#endif

    // masks (and with AT_V_WRITER the V chunks), in the order compute consumes them
    volatile tt_l1_ptr int32_t* ent = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
    uint32_t nrd = 0;
    for (uint32_t i = 0; i < ipw; ++i) {
        const uint32_t j = j0 + i;
        if (j >= gm.nne) {
            break;
        }
        const uint32_t start = at_split_start(gm, j);
        const uint32_t end = at_split_end(gm, j);
        const uint32_t nch = (end - start + CK - 1) / CK;
#ifdef AT_V_WRITER
        const uint32_t g0 = (item0 / S) % G;
        const uint32_t b0 = start / BT;
        const uint32_t a0 = (b0 * 4) & ~63u;
        const uint32_t nb = ((((end - 1) / BT) * 4 + 4 - a0) + 63) & ~63u;
        noc_async_read(pt.get_noc_addr(u, a0), scr, nb);
        noc_async_read_barrier();
        const uint32_t e0 = a0 / 4;
#endif
        for (uint32_t k = 0; k < nch; ++k) {
            if (at_masked(gm, j, k, nch)) {
                cb_reserve_back(cb_mask, CK);
                const uint32_t mw = get_write_ptr(cb_mask);
                for (uint32_t t = 0; t < CK; ++t) {
                    fill_mask(mw + t * TILE, start + k * CK + t, end, gm.lo, gm.p);
                }
                cb_push_back(cb_mask, CK);
            }
#ifdef AT_V_WRITER
            cb_reserve_back(cb_v, CK * DHt);
            const uint32_t vw = get_write_ptr(cb_v);
            for (uint32_t t = 0; t < CK; ++t) {
                uint32_t tile = start + k * CK + t;
                if (tile >= end) {
                    tile = end - 1;
                }
                // inactive slot (pos -1): block 0, whatever its page-table row holds
                const int32_t pe = pos < 0 ? 0 : ent[tile / BT - e0];
                const uint32_t phys = pe < 0 ? 0u : (uint32_t)pe;
                const uint32_t id0 = ((phys * NKV + g0) * BT + tile % BT) * DHt;
                for (uint32_t d = 0; d < DHt; ++d) {
                    noc_async_read(vc.get_noc_addr(id0 + d), vw + (t * DHt + d) * ktb, ktb);
                    if (++nrd == RB) {
                        noc_async_read_barrier();
                        nrd = 0;
                    }
                }
            }
            noc_async_read_barrier();
#ifdef AT_KV_UPDATE
            if (pos >= 0 && j == gm.nne - 1 && k == nch - 1) {
                const uint32_t th = gm.t_hi;
                const uint32_t t = th - start - k * CK;
                const int32_t pe = ent[th / BT - e0];
                const uint32_t phys = pe < 0 ? 0u : (uint32_t)pe;
                const uint32_t id0 = ((phys * NKV + g0) * BT + th % BT) * DHt;
                for (uint32_t d = 0; d < DHt; ++d) {
                    const uint32_t slot = vw + (t * DHt + d) * ktb;
                    bfp8_copy_row(slot, scr + MAXE * 4 + d * 576, u, gm.p & 31);
                    noc_async_write(slot, vc.get_noc_addr(id0 + d), ktb);
                }
            }
#endif
            cb_push_back(cb_v, CK * DHt);
#endif
        }
    }

    // cross-worker rounds
    bool root = true;
    for (uint32_t l = 0; l < rounds; ++l) {
        if ((b >> l) & 1) {
            root = false;
            if (b * ipw < gm.nne) {
                DeviceZoneScopedN("AT-SEND");
                const uint32_t dw = w - (1u << l);
                const uint32_t dx = get_arg_val<uint32_t>(wc0 + 2 * dw);
                const uint32_t dy = get_arg_val<uint32_t>(wc0 + 2 * dw + 1);
                cb_wait_front(cb_so, DHt);
                cb_wait_front(cb_sm, 1);
                cb_wait_front(cb_sl, 1);
                noc_async_write(get_read_ptr(cb_so), get_noc_addr(dx, dy, io_base + l * DHt * TILE), DHt * TILE);
                noc_async_write(get_read_ptr(cb_sm), get_noc_addr(dx, dy, im_base + l * TILE), TILE);
                noc_async_write(get_read_ptr(cb_sl), get_noc_addr(dx, dy, il_base + l * TILE), TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(dx, dy, get_semaphore(l)), 1);
                noc_async_atomic_barrier();
                cb_pop_front(cb_so, DHt);
                cb_pop_front(cb_sm, 1);
                cb_pop_front(cb_sl, 1);
            }
            break;
        }
        if ((b + (1u << l)) * ipw < gm.nne) {
            DeviceZoneScopedN("AT-RECV");
            cb_reserve_back(cb_io, DHt);
            cb_reserve_back(cb_im, 1);
            cb_reserve_back(cb_il, 1);
            volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(l));
            noc_semaphore_wait_min(sem, 1);
            noc_semaphore_set(sem, 0);
            cb_push_back(cb_io, DHt);
            cb_push_back(cb_im, 1);
            cb_push_back(cb_il, 1);
        }
    }

    if (root) {
        DeviceZoneScopedN("AT-OUT");
        cb_wait_front(cb_fin, DHt);
        const uint32_t src0 = get_read_ptr(cb_fin);
        const uint32_t drow = (u >> 4) * 1024 + (u & 15) * 32;
        for (uint32_t r = 0; r < HPG; ++r) {
            const uint32_t h = g * HPG + r;
            const uint32_t ox = get_arg_val<uint32_t>(oc0 + 2 * h);
            const uint32_t oy = get_arg_val<uint32_t>(oc0 + 2 * h + 1);
            for (uint32_t d = 0; d < DHt; ++d) {
                const uint32_t s = src0 + d * TILE + h * 32;  // row h of face 0; face 1 is TH rows on
                const uint64_t dst = get_noc_addr(ox, oy, out_addr + d * 2048 + drow);
                noc_async_write(s, dst, 32);
                noc_async_write(s + TH * 32, dst + 512, 32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_fin, DHt);
    }
}
