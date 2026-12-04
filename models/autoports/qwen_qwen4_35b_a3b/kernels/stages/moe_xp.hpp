// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk MoE: the routed-experts NCRISC mover (stages/experts.hpp xp_io) extended for the MoE block (tt/mk/moe_stage.py):
//   SHARED    the shared expert rides the routed-expert machinery as expert id 256 (its per-chip slice has the routed
//             experts' shapes: gate / up [2048, 128], down [128, 2048]): always in the union (last, after the routed
//             ids ascending), streamed from SH_ADDR (runtime arg, bank-local), routing weight per row = the shared gate
//             sg[b] = sigmoid(x . w_sg) at word 512 + b of the top-k buffer. The D accumulators then hold
//             routed + sg * shared of this chip's TP slice: the chip's partial of the MoE output.
//   OUT_MODE 2  the output tiles go as packed bf16 rows straight into the all-reduce lanes' CB_OWN (as
//             stages/far_mv.hpp far_mv_io: address from ADDR_SEM, lane / offset from LANES, S, QT, V, BROWS), then
//             every reader increments DEST_SEM (the lanes' OWN_SEM) on every lane once.
// Needs stages/experts.hpp (qmkx helpers) inlined before it. Keep in step with xp_io (only the marked parts differ).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
// C: as xp_io + SHARED, and for OUT_MODE 2: LANES, BROWS, V, S, QT, ADDR_SEM. runtime args at RT: as xp_io, then the
// shared expert's bank-local address (RT + 22), then the out args (OUT_MODE 2: LANES x (lane noc x, y)).
template <class C>
FORCE_INLINE void xpm_io() {
    const uint32_t grp = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t topk = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t tab_addr = get_arg_val<uint32_t>(C::RT + 3);
    constexpr uint32_t MEM = C::RT + 4;  // 8 x (x, y)
    const uint32_t g0x = get_arg_val<uint32_t>(C::RT + 20), g0y = get_arg_val<uint32_t>(C::RT + 21);
    const uint32_t sh_addr = get_arg_val<uint32_t>(C::RT + 22);  // the shared expert's bank-local address
    constexpr uint32_t D0 = C::RT + 23;
    const bool owner = bank < 4;
    auto mx = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i); };
    auto my = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i + 1); };

    // 0. the expert address table (independent of the router)
    cb_reserve_back(C::CB_TAB, 1);
    const uint32_t tab = get_write_ptr(C::CB_TAB);
    {
        constexpr auto targs = TensorAccessorArgs<C::CT>();
        const auto t = TensorAccessor(targs, tab_addr, 1024);
        noc_async_read_page(0, t, tab);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    if constexpr (C::X_WAIT) {  // first stage of the x epoch: hand x to the compute
        qmk::sem_wait_ge(C::X_SEM, C::X_EPOCH);
        cb_reserve_back(C::CB_X, C::XCAP);
        cb_push_back(C::CB_X, C::XCAP);
    }
    // 1. the router's top-k (ids uint32 [B][TOPK] at word 0, weights fp32 [B][TOPK] at word 256)
    qmk::sem_wait_ge(C::S_TOPK, C::TOPK_EPOCH);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(topk);
    volatile tt_l1_ptr uint32_t* wts = ids + 256;
    volatile tt_l1_ptr uint32_t* sgw = ids + 512;  // the shared expert's weight per row (SHARED)
    uint32_t bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < C::BATCH * C::TOPK; ++i) {
        const uint32_t e = ids[i] & 255;
        bits[e >> 5] |= 1u << (e & 31);
    }
    // 2. this group's experts: union positions p with p % RPB == grp (ascending id), and the groups with experts
    cb_reserve_back(C::CB_WL, 1);
    volatile tt_l1_ptr uint32_t* wl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_WL));
    uint32_t n = 0, m = 0;
    for (uint32_t w = 0; w < 8; ++w) {
        uint32_t v = bits[w];
        while (v) {
            const uint32_t b = __builtin_ctz(v);
            v &= v - 1;
            const uint32_t e = (w << 5) | b;
            if (n % C::RPB == grp) {
                wl[1 + m] = table[e];
                wl[1 + 256 + m] = e;  // the ids (routing weights below)
                ++m;
            }
            ++n;
        }
    }
    if constexpr (C::SHARED) {  // the shared expert: id 256, last in the union, routing weight sg per row
        if (n % C::RPB == grp) {
            wl[1 + m] = sh_addr;
            wl[1 + 256 + m] = 256;
            ++m;
        }
        ++n;
    }
    wl[0] = m;
    const uint32_t groups = n < C::RPB ? n : C::RPB;
    cb_push_back(C::CB_WL, 1);  // -> the weight streamer
    cb_reserve_back(C::CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_META));
    meta[0] = m;
    meta[1] = groups;
    cb_push_back(C::CB_META, 1);  // -> the compute

    const uint32_t hp_base = get_local_cb_interface(C::CB_HP).fifo_limit - get_local_cb_interface(C::CB_HP).fifo_size;
    const uint32_t ao_base = get_local_cb_interface(C::CB_AO).fifo_limit - get_local_cb_interface(C::CB_AO).fifo_size;
    uint32_t hp_front = 0, hp_popped = 0;  // hp slots pushed by the compute and not yet popped
    uint32_t ao_front = 0, ao_popped = 0;
    for (uint32_t s = 0; s < m + C::L2; ++s) {
        // (a) GU(s) partials ready -> the 4 owners
        if (s < m) {
            cb_wait_front(C::CB_HP, 8 * (hp_front + 1));
            ++hp_front;
            for (uint32_t j = 0; j < 4; ++j) {
                qmk::sem_inc(mx(j), my(j), C::S_HPR);
            }
            // free the oldest hp slot once every owner pulled it
            if (s + 1 >= C::DH) {
                const uint32_t old = s + 1 - C::DH;
                qmk::sem_wait_ge(C::S_HPD, 4 * (old + 1));
                cb_pop_front(C::CB_HP, 8);
                --hp_front;
                ++hp_popped;
            }
        }
        // (b) owners: RED(i), i = s - L1
        if (owner && s >= C::L1 && s - C::L1 < m) {
            const uint32_t i = s - C::L1;
            // routing weight column (fp32 [TR, 32], column 0) of expert i for the compute
            cb_reserve_back(C::CB_WT, 1);
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_WT));
            const uint32_t e = wl[1 + 256 + i];
            for (uint32_t r = 0; r < C::TR; ++r) {
                uint32_t v = 0;
                if (r < C::BATCH && e == 256) {
                    v = sgw[r];
                } else if (r < C::BATCH) {
                    for (uint32_t k = 0; k < C::TOPK; ++k) {
                        if ((ids[r * C::TOPK + k] & 255) == e) {
                            v = wts[r * C::TOPK + k];
                        }
                    }
                }
                // column 0 of both column faces: the column broadcast reads it whichever DST face layout the
                // unpacker uses for a tiny tile
                wt[qmkx::fp32_offset(r, 0, C::TR)] = v;
                wt[qmkx::fp32_offset(r, 16, C::TR)] = v;
            }
            cb_push_back(C::CB_WT, 1);
            // the group's gate-j / up-j partials of expert i (j = bank)
            qmk::sem_wait_ge(C::S_HPR, 8 * (i + 1));
            cb_reserve_back(C::CB_IN, 16);
            const uint32_t dst = get_write_ptr(C::CB_IN);
            const uint32_t slot = hp_base + (i % C::DH) * 8 * C::PTB;
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                noc_async_read(get_noc_addr(mx(r), my(r), slot + bank * C::PTB), dst + r * C::PTB, C::PTB);
                noc_async_read(get_noc_addr(mx(r), my(r), slot + (4 + bank) * C::PTB), dst + (8 + r) * C::PTB, C::PTB);
            }
            noc_async_read_barrier();
            cb_push_back(C::CB_IN, 16);
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                qmk::sem_inc(mx(r), my(r), C::S_HPD);
            }
            // the act tile from the compute -> ready for the group
            cb_wait_front(C::CB_AO, ao_front + 1);
            ++ao_front;
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                qmk::sem_inc(mx(r), my(r), C::S_ACR);
            }
            if (i + 1 >= C::DA) {  // free the oldest act slot once every group reader pulled it
                const uint32_t old = i + 1 - C::DA;
                qmk::sem_wait_ge(C::S_ACD, 8 * (old + 1));
                cb_pop_front(C::CB_AO, 1);
                --ao_front;
                ++ao_popped;
            }
        }
        // (c) D(i), i = s - L2: pull the 4 act tiles of expert i from the owners
        if (s >= C::L2) {
            const uint32_t i = s - C::L2;
            qmk::sem_wait_ge(C::S_ACR, 4 * (i + 1));
            cb_reserve_back(C::CB_ACT, 4);
            const uint32_t dst = get_write_ptr(C::CB_ACT);
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_read(get_noc_addr(mx(j), my(j), ao_base + (i % C::DA) * C::ATB), dst + j * C::ATB, C::ATB);
            }
            noc_async_read_barrier();
            cb_push_back(C::CB_ACT, 4);
            for (uint32_t j = 0; j < 4; ++j) {
                qmk::sem_inc(mx(j), my(j), C::S_ACD);
            }
        }
    }
    if (owner) {  // the remaining act slots: every group reader pulled them before our own last D
        if (ao_front > 0) {
            qmk::sem_wait_ge(C::S_ACD, 8 * m);
            cb_pop_front(C::CB_AO, ao_front);
        }
    }
    if (hp_front > 0) {
        qmk::sem_wait_ge(C::S_HPD, 4 * m);
        cb_pop_front(C::CB_HP, 8 * hp_front);
    }
    // group reduction -> output (groups >= `groups` got no expert: nothing to send)
    if (grp >= groups) {
    } else if (grp > 0) {
        cb_wait_front(C::CB_Y, 8);
        const uint32_t yg = get_local_cb_interface(C::CB_YG).fifo_limit - get_local_cb_interface(C::CB_YG).fifo_size;
        noc_async_write(get_read_ptr(C::CB_Y), get_noc_addr(g0x, g0y, yg + (grp - 1) * 8 * C::PTB), 8 * C::PTB);
        noc_async_write_barrier();
        qmk::sem_inc(g0x, g0y, C::S_YG);
        cb_pop_front(C::CB_Y, 8);
    } else {
        if (groups > 1) {
            qmk::sem_wait_ge(C::S_YG, groups - 1);
            cb_reserve_back(C::CB_YG, 8 * (groups - 1));
            cb_push_back(C::CB_YG, 8 * (groups - 1));
        }
        cb_wait_front(C::CB_OUT, 8);
        const uint32_t src = get_read_ptr(C::CB_OUT);
        if constexpr (C::OUT_MODE == 2) {  // packed rows into the all-reduce lanes (as far_mv_io)
            uint32_t own;
            volatile tt_l1_ptr uint32_t* s = qmk::sem_ptr(C::ADDR_SEM);
            while ((own = *s) == 0) {
                invalidate_l1_cache();
            }
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t n = 8 * bank + c;
                const uint32_t r = n % C::S;
                const uint32_t h = r / C::QT;
                const uint32_t off = ((n / C::S) * C::QT + r % C::QT) * C::V;
                const uint64_t dst =
                    get_noc_addr(get_arg_val<uint32_t>(D0 + 2 * h), get_arg_val<uint32_t>(D0 + 2 * h + 1), own + off);
                const uint32_t t = src + c * C::OUT_TB;
                if constexpr (C::BROWS >= 32) {
                    noc_async_write(t, dst, C::OUT_TB);
                } else {
                    noc_async_write(t, dst, 32 * C::BROWS);
                    noc_async_write(t + 512, dst + 32 * C::BROWS, 32 * C::BROWS);
                }
            }
        } else if constexpr (C::OUT_MODE == 0) {
            constexpr auto targs = TensorAccessorArgs<C::CT>();
            constexpr auto oargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
            const auto out = TensorAccessor(oargs, get_arg_val<uint32_t>(D0), C::OUT_TB);
            for (uint32_t c = 0; c < 8; ++c) {
                noc_async_write_page(8 * bank + c, out, src + c * C::OUT_TB);
            }
        } else {
            for (uint32_t d = 0; d < C::NDEST; ++d) {
                const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                const uint32_t a = get_arg_val<uint32_t>(D0 + 5 * d + 2);
                const uint32_t n0 = get_arg_val<uint32_t>(D0 + 5 * d + 3), n1 = get_arg_val<uint32_t>(D0 + 5 * d + 4);
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t col = 8 * bank + c;
                    if (col >= n0 && col < n1) {
                        noc_async_write(src + c * C::OUT_TB, get_noc_addr(x, y, a + (col - n0) * C::OUT_TB), C::OUT_TB);
                    }
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(C::CB_OUT, 8);
    }
    if constexpr (C::OUT_MODE == 1) {  // every reader signals every destination once
        noc_async_write_barrier();
        for (uint32_t d = 0; d < C::NDEST; ++d) {
            qmk::sem_inc(get_arg_val<uint32_t>(D0 + 5 * d), get_arg_val<uint32_t>(D0 + 5 * d + 1), C::DEST_SEM);
        }
    } else if constexpr (C::OUT_MODE == 2) {  // every reader signals every lane once
        noc_async_write_barrier();
        for (uint32_t h = 0; h < C::LANES; ++h) {
            qmk::sem_inc(get_arg_val<uint32_t>(D0 + 2 * h), get_arg_val<uint32_t>(D0 + 2 * h + 1), C::DEST_SEM);
        }
    }
    cb_pop_front(C::CB_TAB, 1);
    qmk::mark(C::MARK);
}
#endif
