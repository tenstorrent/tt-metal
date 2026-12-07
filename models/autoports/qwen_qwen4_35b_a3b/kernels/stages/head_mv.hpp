// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage "head", LM-head output mover (tt/mk/head_stage.py HeadMatvec; contract: doc/MK_DESIGN.md "Decode head").
// A fork of matvec.hpp's mv_io (reader NCRISC) with a different OUT_MODE 1: output tile n goes to top-k core
// d = n % NDEST at slot n / NDEST (address a + slot * OUT_TB), and after it has landed (write barrier) a ready flag
// 0x00010001 (one halfword per top-k RISC) to the core's flag word f + slot * 16. The top-k cores scan tiles while the
// LM head is still streaming (they clear their halfword once done). No end-of-stage semaphore. Everything else
// (x hand-off, stream-K partial send / owner reduction) is mv_io's, unchanged.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
// C: as mv_io (OUT_MODE must be 1). runtime args at RT: as mv_io, then per destination (noc x, noc y, tile address,
// flag address, 0)
template <class C>
FORCE_INLINE void hd_mv_io() {
    static_assert(C::OUT_MODE == 1, "hd_mv_io: L1 destinations only");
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
            const uint32_t src = get_read_ptr(C::CB_OUT);
            const uint32_t n_first = g * C::NC;
            for (uint32_t c = 0; c < C::NC; ++c) {
                const uint32_t n = n_first + c, d = n % C::NDEST, slot = n / C::NDEST;
                const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                noc_async_write(
                    src + c * C::OUT_TB,
                    get_noc_addr(x, y, get_arg_val<uint32_t>(D0 + 5 * d + 2) + slot * C::OUT_TB),
                    C::OUT_TB);
            }
            noc_async_write_barrier();  // the tiles landed: now their flags
            for (uint32_t c = 0; c < C::NC; ++c) {
                const uint32_t n = n_first + c, d = n % C::NDEST, slot = n / C::NDEST;
                const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                noc_inline_dw_write(get_noc_addr(x, y, get_arg_val<uint32_t>(D0 + 5 * d + 3) + slot * 16), 0x00010001u);
            }
            cb_pop_front(C::CB_OUT, C::NC);
        }
        u = e;
    }
    noc_async_write_barrier();
    qmk::mark(C::MARK);
}
#endif
