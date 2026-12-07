// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk stage glue for the fabric all-reduce (stages/fabric_ar.hpp, builder mode; host side tt/mk/fabric_ar.py):
//   far_mv_io  (reader NCRISC) the matvec's activation / output mover (stages/matvec.hpp mv_io) with the all-reduce
//              as its destination: the producer hand-off is folded into the matvec's own output write. Each output
//              tile n (bf16 [TR, 32]) goes as its packed valid rows (B <= 16: face-0 rows then face-1 rows, V = 64 B
//              bytes; else the whole tile) straight into the owning lane's CB_OWN (address published by the lane into
//              ADDR_SEM), then every reader increments OWN_SEM on every lane once.
//   far_sink   (any data-movement RISC) a test consumer: waits for its result semaphore, marks the time.
// Keep far_mv_io in step with mv_io (only the destination differs).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
// C: as mv_io (X_WAIT, X_SEM, X_EPOCH, CB_X, XCAP, CB_PART, CB_OUT, CB_INBOX, RED_SEM, PART_TB, OUT_TB, NC, KT,
// DEST_SEM = the lanes' OWN_SEM) + LANES, BROWS (valid rows, 32 = whole tiles), V (packed bytes per tile), S (tiles
// per segment), QT (tiles per lane per segment), ADDR_SEM, FACE1 (byte offset of face 1 in a tile: 32 TR; 512 for a
// 16-row tile, 32 TR for a tiny [TR, 32] tile). runtime args at RT: u0, u1, contributor (owner noc x, y,
// slot), owner (inbox target, partials), then LANES x (lane noc x, lane noc y)
template <class C>
FORCE_INLINE void far_mv_io() {
    const uint32_t u0 = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t u1 = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t cx = get_arg_val<uint32_t>(C::RT + 2), cy = get_arg_val<uint32_t>(C::RT + 3);
    const uint32_t cslot = get_arg_val<uint32_t>(C::RT + 4);
    const uint32_t red_target = get_arg_val<uint32_t>(C::RT + 5);
    const uint32_t nred = get_arg_val<uint32_t>(C::RT + 6);
    constexpr uint32_t D0 = C::RT + 7;

    if constexpr (C::X_WAIT) {
        qmk::sem_wait_ge(C::X_SEM, C::X_EPOCH);
        cb_reserve_back(C::CB_X, C::XCAP);
        cb_push_back(C::CB_X, C::XCAP);
    }
    uint32_t own = 0;  // the lanes' CB_OWN (published once per launch)
    uint32_t u = u0;
    while (u < u1) {
        const uint32_t g = u / C::KT, k0 = u % C::KT;
        const uint32_t gend = (g + 1) * C::KT;
        const uint32_t e = u1 < gend ? u1 : gend;  // segment [u, e)
        const bool complete = (k0 == 0) && (e == gend);
        const bool owner = (k0 == 0) && !complete;
        if (!complete && !owner) {  // contributor: the fp32 partial to the owner's inbox
            cb_wait_front(C::CB_PART, C::NC);
            const uint32_t inbox = get_local_cb_interface(C::CB_INBOX).fifo_limit -
                                   get_local_cb_interface(C::CB_INBOX).fifo_size + cslot * C::PART_TB;
            noc_async_write(get_read_ptr(C::CB_PART), get_noc_addr(cx, cy, inbox), C::NC * C::PART_TB);
            noc_async_write_barrier();
            qmk::sem_inc(cx, cy, C::RED_SEM);
            cb_pop_front(C::CB_PART, C::NC);
        } else {
            if (owner) {
                qmk::sem_wait_ge(C::RED_SEM, red_target);
                cb_reserve_back(C::CB_INBOX, nred);
                cb_push_back(C::CB_INBOX, nred);
            }
            cb_wait_front(C::CB_OUT, C::NC);
            if (own == 0) {
                volatile tt_l1_ptr uint32_t* s = qmk::sem_ptr(C::ADDR_SEM);
                while ((own = *s) == 0) {
                    invalidate_l1_cache();
                }
            }
            const uint32_t src = get_read_ptr(C::CB_OUT);
            for (uint32_t c = 0; c < C::NC; ++c) {
                const uint32_t n = g * C::NC + c;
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
                    noc_async_write(t + C::FACE1, dst + 32 * C::BROWS, 32 * C::BROWS);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(C::CB_OUT, C::NC);
        }
        u = e;
    }
    if constexpr (C::OUT_ALIGN) {  // as mv_io: CB_OUT left at a multiple of 4 pages
        const uint32_t pad = ((4 - (((u1 + C::KT - 1) / C::KT - (u0 + C::KT - 1) / C::KT) * C::NC & 3)) & 3);
        if (pad) {
            cb_wait_front(C::CB_OUT, pad);
            cb_pop_front(C::CB_OUT, pad);
        }
    }
    noc_async_write_barrier();
    for (uint32_t h = 0; h < C::LANES; ++h) {  // every reader signals every lane once per stage
        qmk::sem_inc(get_arg_val<uint32_t>(D0 + 2 * h), get_arg_val<uint32_t>(D0 + 2 * h + 1), C::DEST_SEM);
    }
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
// C: SEM, TARGET
template <class C>
FORCE_INLINE void far_sink() {
    qmk::sem_wait_ge(C::SEM, C::TARGET);
    qmk::mark(C::MARK);
}
#endif
