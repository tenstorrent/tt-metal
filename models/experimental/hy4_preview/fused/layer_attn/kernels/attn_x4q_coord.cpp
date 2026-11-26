// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The coordinator of X4 in its four-link form (AttnLayer(x4="quad"); goal50/attn/NOTES.md, round two), on the sender
// core's second data-movement processor. It does not open a fabric connection: it hands ops over to the collective's
// sender in its "hand-over words" form (fused/collective/kernels/collective_sender.cpp, HY4_COLLECTIVE_HANDOVERS).
//
// A PIECE is the partials of one head group and one head pair (the two heads one chip of the group's mesh row owns)
// of the 8 users: two partials of [max / sum tile | 16 O tiles] whose 8 tile rows are (user of a quad, head of the
// pair), 17,408 B. The chip in mesh row r, column c sends
//   stage 1   to its east neighbour the 8 groups' pieces of pair c + 1, to its west neighbour those of pair c - 1 (a
//             piece per hand-over of the E op / the W op, landing at group * piece bytes), and to the chip of mesh
//             row g of its column the piece of group g, pair c + 2 (the first hand-over of column op g);
//   stage 2   to the chip of mesh row g of its column the piece of group g, pair c, merged over this chip and its two
//             row neighbours (the second hand-over of column op g, landing one piece behind the first), and to the
//             chip two columns away the piece of its own group and that chip's pair, merged over this chip's column
//             (the one hand-over of the "opposite" op).
// So all four links of a chip carry about the same bytes at the same time (139 KB east, 139 KB west, 122 + 122 KB
// north / south) where the column-then-row form put 557 KB on a column link and then 139 KB on a row link.
//
// Stage 1's pieces lie on the 8 group cores (three per core: east, west, column) once the group's count word here
// has reached `need1`; the coordinator pulls each into one of `slots` staging slots that it uses in turn (a slot is
// free again when the sender has reported the hand-over that used it as served) and hands it over. Stage 2's pieces
// are written by their merge cores straight into fixed staging slots (slot g: group g; slot `own`: the opposite
// piece) and counted in the stage-2 word of that slot; a column op's second hand-over is made when its first has
// been served. One op has one hand-over open at a time (the sender's rule); different ops are open side by side,
// which is what lets the sender feed the four links in turn.
//
// Every wait is bounded: X4Q_WAIT_LIMIT passes of the loop without progress leave 0xE3 << 24 | hand-overs made
// << 8 | hand-overs closed in the status word and the kernel ends (the sender then runs into its own bounded wait).
//
// Stamps (wall clock, low 32 bits; four words): start, first hand-over, last hand-over made, every hand-over served.
//
// Runtime args: ready word address, served word address, hand-over table address, status word address, stamp words
// address, stage-1 count words address (8 words, one per group), need1, stage-2 count words address (8 words, one
// per stage-2 slot), piece bytes, staging slots address, number of slots, stage-2 staging address, own group, the
// east / west / column piece's address on a group core, E op, W op, opposite op (0xFFFF: none), per group its column
// op (0xFFFF: none), per stage-2 slot the count it needs, per group its core (NoC x | y << 16), then the 8 groups in
// the order their stage-1 pieces are handed over.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifndef X4Q_WAIT_LIMIT
#define X4Q_WAIT_LIMIT 2000000u
#endif

namespace {
constexpr uint32_t NONE = 0xFFFF, GROUPS = 8, MAX_OPS = 16;
FORCE_INLINE volatile tt_l1_ptr uint32_t* at(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
}
}  // namespace

void kernel_main() {
    const uint32_t ready = get_arg_val<uint32_t>(0);
    const uint32_t served_address = get_arg_val<uint32_t>(1);
    const uint32_t table = get_arg_val<uint32_t>(2);
    volatile tt_l1_ptr uint32_t* status = at(get_arg_val<uint32_t>(3));
    volatile tt_l1_ptr uint32_t* stamps = at(get_arg_val<uint32_t>(4));
    const uint32_t count1 = get_arg_val<uint32_t>(5);
    const uint32_t need1 = get_arg_val<uint32_t>(6);
    const uint32_t count2 = get_arg_val<uint32_t>(7);
    const uint32_t piece = get_arg_val<uint32_t>(8);
    const uint32_t slots = get_arg_val<uint32_t>(9);
    const uint32_t num_slots = get_arg_val<uint32_t>(10);
    const uint32_t stage2 = get_arg_val<uint32_t>(11);
    const uint32_t own = get_arg_val<uint32_t>(12);
    constexpr uint32_t SRC = 13, E_OP = 16, W_OP = 17, OPP_OP = 18, COL_OPS = 19, NEED2 = 27, CORES = 35, ORDER = 43;
    const uint32_t lane_op[2] = {get_arg_val<uint32_t>(E_OP), get_arg_val<uint32_t>(W_OP)};
    const uint32_t opp_op = get_arg_val<uint32_t>(OPP_OP);

    stamps[0] = get_timestamp_32b();
    volatile tt_l1_ptr uint32_t* served = at(served_address);
    served[0] = 0;

    uint32_t total = (lane_op[0] != NONE ? GROUPS : 0) + (lane_op[1] != NONE ? GROUPS : 0) + (opp_op != NONE ? 1 : 0);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        total += get_arg_val<uint32_t>(COL_OPS + g) != NONE && g != own ? 2 : 0;
    }

    bool open[MAX_OPS] = {false};  // handed over, its served bit not yet seen and taken off
    uint32_t slot_of[MAX_OPS];     // the staging slot the op's open hand-over uses (NONE: a stage-2 slot)
    for (uint32_t k = 0; k < MAX_OPS; ++k) {
        slot_of[k] = NONE;
    }
    uint32_t free_slots = num_slots >= 32 ? 0xFFFFFFFFu : ((1u << num_slots) - 1u);
    uint32_t ready1 = 0;          // groups whose stage-1 pieces are on their core
    uint32_t lane_next[2] = {0};  // the E / W op's next piece, as an index of the order
    uint32_t col_next = 0;        // the next group of the order whose column piece is to go
    uint32_t sent1 = 0, sent2 = 0;
    uint32_t made = 0, closed = 0;

    auto hand_over = [&](uint32_t op, uint32_t landing_offset, uint32_t staging_offset, uint32_t slot) {
        volatile tt_l1_ptr uint32_t* words = at(table + 16 * op);
        words[1] = landing_offset;
        words[2] = staging_offset;
        words[0] = (1u << 31) | piece;
        noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * op));
        noc_async_atomic_barrier();
        open[op] = true;
        slot_of[op] = slot;
        if (made == 0) {
            stamps[1] = get_timestamp_32b();
        }
        if (++made == total) {
            stamps[2] = get_timestamp_32b();
        }
    };
    auto pull = [&](uint32_t g, uint32_t kind, uint32_t slot) {
        const uint32_t core = get_arg_val<uint32_t>(CORES + g);
        noc_async_read(
            get_noc_addr(core & 0xFFFF, core >> 16, get_arg_val<uint32_t>(SRC + kind)), slots + slot * piece, piece);
    };

    uint32_t polls = 0;
    // (the groups' counts are all taken, whether a piece of theirs goes anywhere or not: the words are at rest after)
    while (closed < total || ready1 != 0xFFu) {
        bool progress = false;
        invalidate_l1_cache();
        // hand-overs the sender has served: their ops may be handed over again, their slots written again
        {
            const uint32_t seen = served[0];
            uint32_t took = 0;
            for (uint32_t op = 0; op < MAX_OPS; ++op) {
                if (open[op] && ((seen >> op) & 1u) != 0) {
                    took |= 1u << op;
                    open[op] = false;
                    if (slot_of[op] != NONE) {
                        free_slots |= 1u << slot_of[op];
                        slot_of[op] = NONE;
                    }
                    ++closed;
                }
            }
            if (took != 0) {
                noc_semaphore_inc(get_noc_addr(served_address), 0u - took);
                noc_async_atomic_barrier();
                progress = true;
            }
        }
        // groups whose stage-1 pieces have become complete on their core
        for (uint32_t g = 0; g < GROUPS; ++g) {
            if (((ready1 >> g) & 1u) == 0 && at(count1 + 4 * g)[0] >= need1) {
                if (need1 != 0) {
                    noc_semaphore_inc(get_noc_addr(count1 + 4 * g), 0u - need1);
                    noc_async_atomic_barrier();
                }
                ready1 |= 1u << g;
                progress = true;
            }
        }
        // stage 1: at most one piece per lane (east, west, column) a pass, pulled side by side
        struct {
            uint32_t op, landing, slot;
        } pulled[3];
        uint32_t n = 0;
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t op = lane_op[lane];
            if (op == NONE || open[op] || lane_next[lane] >= GROUPS || free_slots == 0) {
                continue;
            }
            const uint32_t g = get_arg_val<uint32_t>(ORDER + lane_next[lane]) & 7u;
            if (((ready1 >> g) & 1u) == 0) {
                continue;
            }
            const uint32_t slot = __builtin_ctz(free_slots);
            free_slots &= ~(1u << slot);
            pull(g, lane, slot);
            pulled[n++] = {op, g * piece, slot};
            ++lane_next[lane];
        }
        while (col_next < GROUPS) {
            const uint32_t g = get_arg_val<uint32_t>(ORDER + col_next) & 7u;
            const uint32_t op = get_arg_val<uint32_t>(COL_OPS + g);
            if (op == NONE || g == own) {
                ++col_next;
                continue;
            }
            if (((ready1 >> g) & 1u) != 0 && free_slots != 0) {
                const uint32_t slot = __builtin_ctz(free_slots);
                free_slots &= ~(1u << slot);
                pull(g, 2, slot);
                pulled[n++] = {op, 0, slot};
                sent1 |= 1u << g;
                ++col_next;
            }
            break;
        }
        if (n != 0) {
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) {
                hand_over(pulled[i].op, pulled[i].landing, pulled[i].slot * piece, pulled[i].slot);
            }
            progress = true;
        }
        // stage 2: the pieces their merge cores have written into the fixed slots
        for (uint32_t g = 0; g < GROUPS; ++g) {
            if (((sent2 >> g) & 1u) != 0) {
                continue;
            }
            const uint32_t op = g == own ? opp_op : get_arg_val<uint32_t>(COL_OPS + g);
            if (op == NONE) {
                sent2 |= 1u << g;
                continue;
            }
            const uint32_t need = get_arg_val<uint32_t>(NEED2 + g);
            if (at(count2 + 4 * g)[0] < need || open[op] || (g != own && ((sent1 >> g) & 1u) == 0)) {
                continue;
            }
            if (need != 0) {
                noc_semaphore_inc(get_noc_addr(count2 + 4 * g), 0u - need);
                noc_async_atomic_barrier();
            }
            hand_over(op, g == own ? 0 : piece, stage2 + g * piece - slots, NONE);
            sent2 |= 1u << g;
            progress = true;
        }
        if (progress) {
            polls = 0;
        } else if (++polls >= X4Q_WAIT_LIMIT) {
            status[0] = (0xE3u << 24) | ((made & 0xFFu) << 8) | (closed & 0xFFu);
            return;
        }
    }
    stamps[3] = get_timestamp_32b();
}
