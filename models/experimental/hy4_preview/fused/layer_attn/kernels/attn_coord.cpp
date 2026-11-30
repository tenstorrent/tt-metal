// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The X4 coordinator of a chip in program P2 of the attention half (fused/layer_attn/program.py; PLAN.md section
// 5), on the sender core's second data-movement processor. It feeds the sender's column ops and its row op.
//
// Column stage: the partials of head group g (8 users x [max / sum tile | 16 O tiles], 8,704 B each) go to the chip
// of mesh row g in this chip's column. Every attention core keeps its final partial at one fixed L1 address and
// counts C_GROUP[g] on this core when it is packed. For the groups in the order the program gives (runtime
// arguments; program.py col_sequence: the order decides which chip of the column gets its 7 payloads when, and how
// many payloads cross a fabric link at a time): wait (bounded) for the 8 counts; if
// the group has a destination, pull the 8 partials into a staging slot and add the op's ready bit. There are two
// slots, used in turn: a slot is written again only after the sender has reported the op that last used it as
// served (its served word, collective_sender.cpp), so the staging is 2 groups instead of 7.
// Row stage: the merge cores write their column results into the row staging themselves and count C_ROW; at 8 the
// row op's ready bit is added.
// The served word is zeroed at the start: it holds the bits of the launch before, and nothing of this launch can
// be served before this kernel has made it ready.
// A wait that runs out leaves its code in this core's status word and the kernel carries on, so the program ends.
//
// Runtime args: own group, partial address on an attention core, partial bytes, staging address, slot bytes, ready
// word address, row op (0xFFFF: none), then per group 0..7 its op (0xFFFF: none), then per S-block 0..7 the NoC
// x | y << 16 of its attention core of group 0 (group g is at x + g % 4, y + g / 4), then the 7 other groups in
// the order they are served.
//
// HY4A_LIVE (program.py AttnLayer(live=True); attn_live.hpp): the L1 address of the pass's live mask. A column
// payload then holds the partials of the rows sent only, in row order, and so does the row payload (the merge cores
// write their column results at their rows' places): every op is handed over with count x partial bytes through
// the sender's hand-over words (collective_sender.cpp HY4_COLLECTIVE_HANDOVERS; one more runtime argument behind
// the order: the table's address). The counts waited for are the 8 they were: every attention core packs its
// partial and every merge core counts C_ROW, sent row or not.
// The column staging (two slots of 8 partials) is then cut into as many slots of count partials as fit (2 with 8
// rows sent, 4 with 4, 8 with 2 or 1), used in turn: with few rows sent the column ops are handed to the sender
// without waiting for one another's served bit (measured before this, 2 rows of 8 in use: the bytes alone took 9
// us off the slowest chip's column stage; the two slots' turn-taking kept the other 40). Every column op's own
// staging address is the staging's start; a hand-over says its slot's offset.
// HY4A_LIVE with the second sender core (program.py link2; this kernel on that core too):
//   HY4A_TWO_SLOTS   the second sender core's two staging slots are not adjacent (`slot bytes` is their distance):
//                    they are used whole and in turn, as without HY4A_LIVE, with the bytes of the rows sent
//   HY4A_ROW_HALF    0 | 1 (link2 >= 2: the row op is two ops of 4 users, one a sender core): this core's row op is
//                    handed over with the partials of the sent rows of its half, one at the least (attn_live.hpp)
//
// Stamps (a timing build with HY4A_COORD_STAMPS: program.py HY4_ATTN_COORD_STAMPS=1, a measurement of P2 alone or of
// the half; this core's transport stamp words, which nothing else of P2 uses in this form): 0 start, 1 the first
// column op's 8 counts seen, 2 that op handed over (its partials pulled), 3 the last column op handed over, 4 the
// row op handed over.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"
#ifdef HY4A_LIVE
#include "attn_live.hpp"
#endif

namespace {
FORCE_INLINE void coord_stamp([[maybe_unused]] uint32_t n) {
#ifdef HY4A_COORD_STAMPS
    hy4l::stamp(n);
#endif
}
}  // namespace

void kernel_main() {
    constexpr uint32_t NONE = 0xFFFF, GROUPS = 8, USERS = 8;
    const uint32_t own = get_arg_val<uint32_t>(0);
    const uint32_t partial = get_arg_val<uint32_t>(1);
    const uint32_t part_bytes = get_arg_val<uint32_t>(2);
    const uint32_t staging = get_arg_val<uint32_t>(3);
    const uint32_t slot_bytes = get_arg_val<uint32_t>(4);
    const uint32_t ready = get_arg_val<uint32_t>(5);
    const uint32_t row_op = get_arg_val<uint32_t>(6);
    constexpr uint32_t OPS = 7, BLOCKS = 15, ORDER = 23;
#ifdef HY4A_LIVE
    constexpr uint32_t TABLE = ORDER + 7;
    const uint32_t table = get_arg_val<uint32_t>(TABLE);
    invalidate_l1_cache();
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4A_LIVE);
    const uint32_t live_bytes = hy4v::count(live) * part_bytes;
    // This hand-over of the op: its bytes; the op's own landing slot; its staging at `staging_offset` from its own.
    auto hand_over = [&](uint32_t op, uint32_t staging_offset, uint32_t bytes) {
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table + 16 * op);
        words[1] = 0;
        words[2] = staging_offset;
        words[0] = (1u << 31) | bytes;
    };
    constexpr uint32_t SLOTS = 2 * USERS;  // (one partial a slot at the least)
#ifdef HY4A_TWO_SLOTS
    const uint32_t slots = 2;
    const uint32_t slot_size = slot_bytes;
#else
    const uint32_t slots = (2 * slot_bytes) / live_bytes;  // 2 .. 16 slots of the rows sent in the two slots of 8
    const uint32_t slot_size = live_bytes;
#endif
#endif

    volatile tt_l1_ptr uint32_t* served = hy4a::word(hy4a::A_SERVED);
    served[0] = 0;
    coord_stamp(0);

#ifdef HY4A_LIVE
    uint32_t last[SLOTS];  // the op that last used each staging slot
    for (uint32_t i = 0; i < SLOTS; ++i) {
        last[i] = NONE;
    }
#else
    uint32_t last[2] = {NONE, NONE};  // the op that last used each staging slot
#endif
    uint32_t sent = 0;
    for (uint32_t i = 0; i + 1 < GROUPS; ++i) {
        const uint32_t g = get_arg_val<uint32_t>(ORDER + i) & 7u;
        if (g == own) {
            continue;
        }
        if (hy4a::wait_word(hy4a::C_GROUP + g, USERS, hy4a::ST_GROUP)) {
            hy4a::take_word(hy4a::C_GROUP + g, USERS);
        }
        const uint32_t op = get_arg_val<uint32_t>(OPS + g);
        if (op == NONE) {
            continue;
        }
        if (sent == 0) {
            coord_stamp(1);
        }
#ifdef HY4A_LIVE
        const uint32_t slot = sent % slots;
#else
        const uint32_t slot = sent & 1u;
#endif
        if (last[slot] != NONE) {
            uint32_t seen = 0;
            for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT; ++polls) {
                invalidate_l1_cache();
                seen = served[0];
                if ((seen >> last[slot]) & 1u) {
                    break;
                }
            }
            if (((seen >> last[slot]) & 1u) == 0) {
                hy4a::fail(hy4a::ST_SERVED, seen);
            }
        }
#ifdef HY4A_LIVE
        const uint32_t dst = staging + slot * slot_size;
        hy4v::for_each_sent(live, [&](uint32_t u, uint32_t k) {
            const uint32_t a0 = get_arg_val<uint32_t>(BLOCKS + u);
            noc_async_read(
                get_noc_addr((a0 & 0xFFFF) + g % 4, (a0 >> 16) + g / 4, partial), dst + k * part_bytes, part_bytes);
        });
        noc_async_read_barrier();
        hand_over(op, slot * slot_size, live_bytes);
#else
        const uint32_t dst = staging + slot * slot_bytes;
        for (uint32_t u = 0; u < USERS; ++u) {
            const uint32_t a0 = get_arg_val<uint32_t>(BLOCKS + u);
            noc_async_read(
                get_noc_addr((a0 & 0xFFFF) + g % 4, (a0 >> 16) + g / 4, partial), dst + u * part_bytes, part_bytes);
        }
        noc_async_read_barrier();
#endif
        noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * op));
        noc_async_atomic_barrier();
        coord_stamp(sent == 0 ? 2 : 3);
        last[slot] = op;
        ++sent;
    }
#ifndef HY4A_ROW_USERS
#define HY4A_ROW_USERS \
    USERS  // (program.py link2 >= 2: this sender core's row op carries the column results of 4 users)
#endif
    if (row_op != NONE) {
        if (hy4a::wait_word(hy4a::C_ROW, HY4A_ROW_USERS, hy4a::ST_ROW)) {
            hy4a::take_word(hy4a::C_ROW, HY4A_ROW_USERS);
        }
#ifdef HY4A_LIVE
#ifdef HY4A_ROW_HALF
        hand_over(row_op, 0, hy4v::half_count(live, HY4A_ROW_HALF) * part_bytes);
#else
        hand_over(row_op, 0, live_bytes);
#endif
#endif
        noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * row_op));
        noc_async_atomic_barrier();
        coord_stamp(4);
    }
}
