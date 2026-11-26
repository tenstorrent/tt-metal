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
// free again when the sender has reported the hand-over that used it as served) and hands it over. It pulls AHEAD:
// up to two pieces of the E op and of the W op lie ready in slots while the one before them is on the link, so a
// hand-over follows the served bit at once (the first form pulled after the served bit: 17.3 us for a row's 2 x 139
// KB, log g50a_x4q_send_row4, one piece every 2.1 us on a link that takes 1.4); the pulls are not waited for (the
// loop goes on while they land). Stage 2's pieces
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
// the order their stage-1 pieces are handed over; then: the slots of the first region, the offset of the second
// region from the first (the slots are two runs of the sender core's arena: X5's staging, which nothing writes
// before ctx, and the run in front of the stage-2 slots), a core to tell when every stage-1 hand-over has been
// served (NoC x | y << 16; 0xFFFFFFFF: none) and the address of its word (+ 1: the post hub, which may then let the
// reduce's partial into X5's staging); the hand-overs a piece is made in (1, 2 or 4).
//
// A piece goes in `parts` hand-overs of piece bytes / parts each, one after the other on its op. With one fabric
// packet a hand-over the sender, which serves a hand-over to its end, never has two packets for the same link in a
// row: as whole pieces (two packets) it waited for the link to take the first before it could queue the second,
// about 1 us a piece whatever the number of links (logs g50a_x4q3_send_*: 31 pieces of a chip served in 33 us, 17
// of a row's chip in 18.4, 14 of a column's in 16.3).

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
    constexpr uint32_t REGION = 51, TELL = 53, PARTS = 55;
    constexpr uint32_t LANES = 3, COLUMN = 2, AHEAD = 2, QUEUE = 4, BATCH = 4;
    const uint32_t lane_op[2] = {get_arg_val<uint32_t>(E_OP), get_arg_val<uint32_t>(W_OP)};
    const uint32_t opp_op = get_arg_val<uint32_t>(OPP_OP);
    const uint32_t first_slots = get_arg_val<uint32_t>(REGION);
    const uint32_t second_offset = get_arg_val<uint32_t>(REGION + 1);
    const uint32_t parts = get_arg_val<uint32_t>(PARTS);
    const uint32_t part_bytes = piece / parts;

    stamps[0] = get_timestamp_32b();
    volatile tt_l1_ptr uint32_t* served = at(served_address);
    served[0] = 0;

    uint32_t stage1_total = (lane_op[0] != NONE ? GROUPS : 0) + (lane_op[1] != NONE ? GROUPS : 0);
    uint32_t total = opp_op != NONE ? 1 : 0;
    for (uint32_t g = 0; g < GROUPS; ++g) {
        const bool has = get_arg_val<uint32_t>(COL_OPS + g) != NONE && g != own;
        stage1_total += has ? 1 : 0;
        total += has ? 1 : 0;
    }
    total += stage1_total;

    // the slot's offset from the ops' staging address
    auto slot_offset = [&](uint32_t slot) {
        return slot < first_slots ? slot * piece : second_offset + (slot - first_slots) * piece;
    };
    struct Piece {
        uint32_t op, landing, slot;
    };
    Piece queue[2][QUEUE];  // the E / W op's pieces that are pulled and wait for the op (in the order they go)
    uint32_t queued[2] = {0, 0};
    Piece flying[BATCH];  // their pulls are on the NoC
    uint32_t flying_lane[BATCH];
    uint32_t in_flight = 0;
    uint32_t ahead[LANES] = {0, 0, 0};  // pulled or being pulled, not yet the op's piece; per lane

    // the piece an op is sending: `left` hand-overs still to make, `next` the one to make; slot NONE: a stage-2 slot
    struct Job {
        bool active;
        uint32_t landing, staging, slot, left, next;
    };
    Job job[MAX_OPS];
    bool open[MAX_OPS];  // a hand-over is with the sender: its served bit not yet seen and taken off
    for (uint32_t k = 0; k < MAX_OPS; ++k) {
        job[k].active = false;
        open[k] = false;
    }
    uint32_t free_slots = num_slots >= 32 ? 0xFFFFFFFFu : ((1u << num_slots) - 1u);
    uint32_t ready1 = 0;          // groups whose stage-1 pieces are on their core
    uint32_t lane_next[2] = {0};  // the E / W op's next piece to pull, as an index of the order
    uint32_t col_next = 0;        // the next group of the order whose column piece is to be pulled
    uint32_t sent1 = 0, sent2 = 0;
    uint32_t made = 0, closed = 0, closed1 = 0;
    bool told = false;

    auto start = [&](uint32_t op, uint32_t landing, uint32_t staging, uint32_t slot) {
        job[op] = {true, landing, staging, slot, parts, 0};
        if (made == 0) {
            stamps[1] = get_timestamp_32b();
        }
        if (++made == total) {
            stamps[2] = get_timestamp_32b();
        }
    };
    auto pull = [&](uint32_t lane, uint32_t g, uint32_t op, uint32_t landing) {
        const uint32_t slot = __builtin_ctz(free_slots);
        free_slots &= ~(1u << slot);
        const uint32_t core = get_arg_val<uint32_t>(CORES + g);
        noc_async_read(
            get_noc_addr(core & 0xFFFF, core >> 16, get_arg_val<uint32_t>(SRC + lane)),
            slots + slot_offset(slot),
            piece);
        flying[in_flight] = {op, landing, slot};
        flying_lane[in_flight] = lane;
        ++in_flight;
        ++ahead[lane];
    };

    uint32_t polls = 0;
    // (the groups' counts are all taken, whether a piece of theirs goes anywhere or not: the words are at rest after)
    while (closed < total || ready1 != 0xFFu) {
        bool progress = false;
        invalidate_l1_cache();
        // hand-overs the sender has served: the op's next one may be made; a piece whose last one it was is closed
        // and its slot may be written again
        {
            const uint32_t seen = served[0];
            uint32_t took = 0;
            for (uint32_t op = 0; op < MAX_OPS; ++op) {
                if (open[op] && ((seen >> op) & 1u) != 0) {
                    took |= 1u << op;
                    open[op] = false;
                    if (job[op].left == 0) {
                        job[op].active = false;
                        if (job[op].slot != NONE) {
                            free_slots |= 1u << job[op].slot;
                            ++closed1;
                        }
                        ++closed;
                    }
                }
            }
            if (took != 0) {
                noc_semaphore_inc(get_noc_addr(served_address), 0u - took);
                noc_async_atomic_barrier();
                progress = true;
            }
        }
        if (!told && closed1 == stage1_total) {
            // nothing of stage 1 is in a slot any more: X5's staging may be written
            const uint32_t core = get_arg_val<uint32_t>(TELL);
            if (core != 0xFFFFFFFFu) {
                noc_semaphore_inc(get_noc_addr(core & 0xFFFF, core >> 16, get_arg_val<uint32_t>(TELL + 1)), 1);
                noc_async_atomic_barrier();
            }
            told = true;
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
        // the pulls that have landed: a column piece is its op's piece at once (the op has had none), an E / W piece
        // waits its turn on the op
        if (in_flight != 0 && ncrisc_noc_reads_flushed(noc_index)) {
            for (uint32_t i = 0; i < in_flight; ++i) {
                const uint32_t lane = flying_lane[i];
                if (lane == COLUMN) {
                    --ahead[COLUMN];
                    start(flying[i].op, flying[i].landing, slot_offset(flying[i].slot), flying[i].slot);
                } else {
                    queue[lane][queued[lane]++] = flying[i];
                }
            }
            in_flight = 0;
            progress = true;
        }
        for (uint32_t lane = 0; lane < 2; ++lane) {
            if (queued[lane] != 0 && !job[lane_op[lane]].active) {
                const Piece p = queue[lane][0];
                for (uint32_t i = 1; i < queued[lane]; ++i) {
                    queue[lane][i - 1] = queue[lane][i];
                }
                --queued[lane];
                --ahead[lane];
                start(p.op, p.landing, slot_offset(p.slot), p.slot);
                progress = true;
            }
        }
        // stage 2: the pieces their merge cores have written into the fixed slots; a column op's when its stage-1
        // piece has been pulled and has gone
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
            bool pulling = false;
            for (uint32_t i = 0; i < in_flight; ++i) {
                pulling = pulling || flying[i].op == op;
            }
            if (at(count2 + 4 * g)[0] < need || job[op].active || pulling || (g != own && ((sent1 >> g) & 1u) == 0)) {
                continue;
            }
            if (need != 0) {
                noc_semaphore_inc(get_noc_addr(count2 + 4 * g), 0u - need);
                noc_async_atomic_barrier();
            }
            start(op, g == own ? 0 : piece, stage2 + g * piece - slots, NONE);
            sent2 |= 1u << g;
            progress = true;
        }
        // every op that has a piece and no hand-over with the sender: its next hand-over
        for (uint32_t op = 0; op < MAX_OPS; ++op) {
            if (job[op].active && !open[op] && job[op].left != 0) {
                volatile tt_l1_ptr uint32_t* words = at(table + 16 * op);
                words[1] = job[op].landing + job[op].next * part_bytes;
                words[2] = job[op].staging + job[op].next * part_bytes;
                words[0] = (1u << 31) | part_bytes;
                noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * op));
                open[op] = true;
                --job[op].left;
                ++job[op].next;
                progress = true;
            }
        }
        noc_async_atomic_barrier();
        // the next pulls, when none is on the NoC: up to AHEAD pieces a lane lie pulled or are being pulled
        if (in_flight == 0) {
            for (uint32_t round = 0; round < AHEAD; ++round) {
                for (uint32_t lane = 0; lane < 2; ++lane) {
                    const uint32_t op = lane_op[lane];
                    if (op == NONE || lane_next[lane] >= GROUPS || ahead[lane] > round || free_slots == 0 ||
                        in_flight == BATCH) {
                        continue;
                    }
                    const uint32_t g = get_arg_val<uint32_t>(ORDER + lane_next[lane]) & 7u;
                    if (((ready1 >> g) & 1u) == 0) {
                        continue;
                    }
                    pull(lane, g, op, g * piece);
                    ++lane_next[lane];
                }
                while (col_next < GROUPS) {
                    const uint32_t g = get_arg_val<uint32_t>(ORDER + col_next) & 7u;
                    const uint32_t op = get_arg_val<uint32_t>(COL_OPS + g);
                    if (op == NONE || g == own) {
                        ++col_next;
                        continue;
                    }
                    if (((ready1 >> g) & 1u) != 0 && ahead[COLUMN] <= round && free_slots != 0 && in_flight < BATCH) {
                        pull(COLUMN, g, op, 0);
                        sent1 |= 1u << g;
                        ++col_next;
                    }
                    break;
                }
            }
            if (in_flight != 0) {
                progress = true;
            }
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
