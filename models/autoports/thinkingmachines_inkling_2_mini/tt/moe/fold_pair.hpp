// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"
#ifdef INK_MOE_FOLD_MATES
#include "api/semaphore.h"
#endif

namespace ink::moe {
#if defined(INK_MOE_FOLD_KEEP) || defined(INK_MOE_FOLD_MATES)
#if !defined(INK_MOE_FOLD_ACT) || !defined(INK_MOE_ROWSEND) || !defined(INK_MOE_SINGLE) || !defined(INK_MOE_BLOCK) || \
    !defined(INK_MOE_GROUP) || !defined(INK_MOE_OUTER) || !defined(INK_MOE_EARLY) || !defined(INK_MOE_TRIM) ||        \
    defined(INK_MOE_FOLD_BOTH) || defined(INK_MOE_FOLD_BURST) || defined(INK_MOE_PUSH) || defined(INK_MOE_FORWARD) || \
    defined(INK_MOE_W2)
#error "Repeated experts require ordered folded pairs with dedicated down and activation streams"
#endif
// In each 8-slot wave bit i keeps this W2 stripe for the next
// slot, including across the wave boundary. Bit 8+i pairs slots
// i and i+1 for W13. Only nonoverlapping pairs in one wave qualify.
inline unsigned reuse_plan(const volatile tt_l1_ptr uint32_t* slots, unsigned left) {
    unsigned keep = 0;
    unsigned starts = 0;
    for (unsigned i = 0; i < 8 && i + 1 < left; ++i) {
        if (slots[i] == slots[i + 1]) {
            const unsigned bit = 1u << i;
            keep |= bit;
#ifdef INK_MOE_FOLD_MATES
            if (i < 7 && !(starts & (bit >> 1))) {
                starts |= bit;
            }
#endif
        }
    }
    return keep | (starts << 8);
}
#endif
#ifdef INK_MOE_FOLD_MATES
// A pair is strictly internal to the active rows of this wave.
// Its two producers send only to the same column one row away.
inline unsigned pair_role(unsigned plan, unsigned row) {
    const unsigned starts = plan >> 8;
    return ((starts >> row) & 1) | ((((starts << 1) >> row) & 1) << 1);
}
inline unsigned peer_y(unsigned role) { return role == 1 ? my_y[0] + 1 : my_y[0] - 1; }
template <unsigned W, typename Tensor>
inline void share_pair(const Tensor& pair, unsigned base, unsigned role, unsigned& expected) {
    DataflowBuffer own(W), incoming(56);
    const Noc noc;
    Semaphore<> credits(5);
    // The receiver reserves CB47 before sending 16 credits. Even if
    // all nine completions race ahead of that notification, none can
    // be mistaken for permission to write. Every publication barrier
    // retires all credits before the next wave can issue any.
    expected += 16;
    credits.wait_min(expected);
    for (unsigned k = (role - 1) * 4; k < 72; k += 8) {
        own.reserve_back(8);
        incoming.reserve_back(8);
        for (unsigned col = 0; col < 2; ++col) {
            for (unsigned j = 0; j < 4; ++j) {
                noc.async_read(
                    pair, own, 2048, {.page_id = base + col * 72 + k + j}, {.offset_bytes = (2 * j + col) * 2048});
            }
        }
        noc.async_read_barrier();
        // Both incoming rings are exactly 72 pages and use one full
        // rotation per paired wave. Their offsets therefore agree.
        noc.async_write(
            UnicastEndpoint{},
            UnicastEndpoint{},
            8 * 2048,
            {.addr = own.get_write_ptr()},
            {.noc_x = my_x[0], .noc_y = peer_y(role), .addr = incoming.get_write_ptr()});
        noc.async_write_barrier();
        own.push_back(8);
        credits.up(noc, my_x[0], peer_y(role), 1);
        credits.wait_min(++expected);
        incoming.push_back(8);
    }
}
#endif
#ifdef INK_MOE_FOLD_BOTH
#if !defined(INK_MOE_EARLY) || !defined(INK_MOE_FOLD) || !defined(INK_MOE_TRIM) || defined(INK_MOE_FOLD_BURST)
#error "Paired local readers require four-tile folded bursts"
#endif
// Each producer owns alternate groups of four consecutive K tiles
// in both columns. Different workers stagger the first source, so
// every DRAM bank can supply both NoCs on the first burst.
#ifdef INK_MOE_FOLD_BLEND
inline bool paired_fetch(unsigned worker) { return worker >= 9 * INK_MOE_WRITER_ROWS; }
#else
inline bool paired_fetch(unsigned) { return true; }
#endif
#endif
// Two output columns share the same expanded activation. The source
// layout stays gate-then-up and the local FIFO interleaves them.
template <unsigned W, typename Tensor>
inline void stream_pair(const Tensor& pair, unsigned base, [[maybe_unused]] unsigned worker) {
#ifdef INK_MOE_FOLD_BOTH
    constexpr unsigned step = 4;
    // The 72 NCRISC pages make exactly one rotation of CB48. Its
    // following down projection still starts on the normal boundary.
    DataflowBuffer dst(W == 1 ? 48 : 51);
#elif defined(INK_MOE_FOLD_BURST)
    // A gate/up stripe begins every 144 pages. Each consecutive
    // eight-page burst covers the complete interleave for both.
    constexpr unsigned step = 8;
    DataflowBuffer dst(W == 1 ? 56 : 57);
#else
    constexpr unsigned step = 4;
    DataflowBuffer dst(W);
#endif
    const Noc noc;
#ifdef INK_MOE_FOLD_BOTH
    const bool shared = paired_fetch(worker);
    const unsigned first = shared ? step * ((worker ^ (W == 1)) & 1) : 0;
    const unsigned period = shared ? step * 2 : step;
#else
    constexpr unsigned first = 0, period = step;
#endif
    for (unsigned k = first; k < 72; k += period) {
        dst.reserve_back(step * 2);
        for (unsigned col = 0; col < 2; ++col) {
            for (unsigned j = 0; j < step; ++j) {
#ifdef INK_MOE_FOLD_ROLL
                const unsigned tile = (j + worker) % step;
#else
                const unsigned tile = j;
#endif
                noc.async_read(
                    pair,
                    dst,
                    2048,
                    {.page_id = base + 72 * col + k + tile},
                    {.offset_bytes = (tile * 2 + col) * 2048});
            }
        }
        noc.async_read_barrier();
        dst.push_back(step * 2);
    }
}
}  // namespace ink::moe
