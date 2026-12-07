// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The X4 coordinator of a chip in program P2 of the attention half, column stage on TWO fabric connections side by
// side (fused/layer_attn/program.py AttnLayer(x4="col2"); attn_coord.cpp is the form it replaces, and says what the
// column stage and the row stage are). Nothing else of X4 changes: the same payloads (the 8 users' partials of head
// group g to the chip of mesh row g of the column), the same landings, the same merge kernels.
//
// Why: the collective's sender serves an op to its end, and a column op is 69,632 B for ONE connection, which takes
// a worker's packets at about 12.5 KB/us: the 7 ops went out one after the other in 37 us while the connection to
// the other side of the column stood still (goal50/attn/NOTES.md, the transport probe: with small hand-overs to
// different connections in turn the sender is not held by a connection; a hand-over costs it 0.55 us plus its bytes
// at 38 KB/us). Here the column ops are handed over in parts of `users` partials (the sender's hand-over words:
// collective_sender.cpp HY4_COLLECTIVE_HANDOVERS), and the groups that leave by the one connection and those that
// leave by the other are two lanes that go on at the same time: each lane has one group in a staging slot (three
// slots used in turn: the two column slots and X5's staging, which the post hub writes only after this kernel has
// told it that the column stage has left the slots), pulls its next group ahead when a slot is free, and gets its
// next hand-over as soon as the sender has served the one before.
// Row stage: as attn_coord.cpp (the merge cores write their column results into the row staging and count C_ROW; at
// 8 the row op's ready bit is added).
// Every wait is bounded: COORD2_WAIT_LIMIT passes of the loop without progress leave ST_SERVED | groups closed << 8 |
// hand-overs open in this core's status word and the kernel ends.
//
// Runtime args: own group, partial address on an attention core, partial bytes, staging address (the ops' own),
// ready word address, hand-over table address, row op (0xFFFF: none), partials a hand-over, the three slots' offsets
// from the staging address, the core to tell (NoC x | y << 16; 0xFFFFFFFF: none) and its word's address, then per
// group 0..7 its op (0xFFFF: none), per group its lane (0 / 1), per S-block 0..7 the NoC x | y << 16 of its
// attention core of group 0 (group g is at x + g % 4, y + g / 4), then the 7 other groups in the order they go,
// then (COORD2_PUSH) the address of the attention cores' grant word.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"

#ifndef COORD2_WAIT_LIMIT
#define COORD2_WAIT_LIMIT 2000000u
#endif

void kernel_main() {
    constexpr uint32_t NONE = 0xFFFF, GROUPS = 8, USERS = 8, MAX_OPS = 16, SLOTS = 3, LANES = 2;
    const uint32_t own = get_arg_val<uint32_t>(0);
    const uint32_t partial = get_arg_val<uint32_t>(1);
    const uint32_t part_bytes = get_arg_val<uint32_t>(2);
    const uint32_t staging = get_arg_val<uint32_t>(3);
    const uint32_t ready = get_arg_val<uint32_t>(4);
    const uint32_t table = get_arg_val<uint32_t>(5);
    const uint32_t row_op = get_arg_val<uint32_t>(6);
    const uint32_t users = get_arg_val<uint32_t>(7);  // partials a hand-over: 1, 2, 4 or 8
    constexpr uint32_t SLOT = 8, TELL = 11, OPS = 13, LANE = 21, BLOCKS = 29, ORDER = 37;
    const uint32_t parts = USERS / users;

    volatile tt_l1_ptr uint32_t* served = hy4a::word(hy4a::A_SERVED);
    served[0] = 0;

    // a lane's groups in the order they go
    uint32_t lane_groups[LANES][GROUPS];
    uint32_t lane_count[LANES] = {0, 0}, lane_next[LANES] = {0, 0};
    uint32_t total = 0;
    for (uint32_t i = 0; i + 1 < GROUPS; ++i) {
        const uint32_t g = get_arg_val<uint32_t>(ORDER + i) & 7u;
        if (g == own || get_arg_val<uint32_t>(OPS + g) == NONE) {
            continue;
        }
        const uint32_t lane = get_arg_val<uint32_t>(LANE + g) & 1u;
        lane_groups[lane][lane_count[lane]++] = g;
        ++total;
    }

    struct Group {
        uint32_t op, slot;
    };
    constexpr uint32_t IDLE = 0xFFFFFFFFu;
    Group sending[LANES] = {{IDLE, 0}, {IDLE, 0}};  // the group whose hand-overs are being made
    uint32_t left[LANES] = {0, 0}, next[LANES] = {0, 0};
    bool open[LANES] = {false, false};             // a hand-over of the lane is with the sender
    Group pulled[LANES] = {{IDLE, 0}, {IDLE, 0}};  // pulled ahead, waits for the lane
    Group flying[LANES] = {{IDLE, 0}, {IDLE, 0}};  // its pull is on the NoC
    [[maybe_unused]] uint32_t flying_group[LANES] = {0, 0};
    [[maybe_unused]] uint32_t nowhere = 0;  // groups without a destination whose attention cores have been told
    // the grant: `value` into the grant word of the 8 attention cores of group g
    [[maybe_unused]] auto grant = [&](uint32_t g, uint32_t value) {
        const uint32_t word = get_arg_val<uint32_t>(ORDER + GROUPS - 1);
        for (uint32_t u = 0; u < USERS; ++u) {
            const uint32_t a0 = get_arg_val<uint32_t>(BLOCKS + u);
            noc_semaphore_inc(get_noc_addr((a0 & 0xFFFF) + g % 4, (a0 >> 16) + g / 4, word), value);
        }
        noc_async_atomic_barrier();
    };
    uint32_t free_slots = (1u << SLOTS) - 1u;
    uint32_t taken = 1u << own;  // groups whose count has been taken (the own group's is not this core's)
    uint32_t closed = 0;
    bool told = false, row_done = row_op == NONE;

    uint32_t polls = 0;
    while (closed < total || !row_done || taken != 0xFFu || !told) {
        bool progress = false;
        invalidate_l1_cache();
        // hand-overs the sender has served
        {
            const uint32_t seen = served[0];
            uint32_t took = 0;
            for (uint32_t lane = 0; lane < LANES; ++lane) {
                if (open[lane] && ((seen >> sending[lane].op) & 1u) != 0) {
                    took |= 1u << sending[lane].op;
                    open[lane] = false;
                    if (left[lane] == 0) {  // the group has gone: its slot may be written again
                        free_slots |= 1u << sending[lane].slot;
                        sending[lane].op = IDLE;
                        ++closed;
                    }
                }
            }
            if (took != 0) {
                noc_semaphore_inc(get_noc_addr(hy4a::word_addr(hy4a::A_SERVED)), 0u - took);
                noc_async_atomic_barrier();
                progress = true;
            }
        }
        if (!told && closed == total) {
            // the column stage has left the slots: X5's staging may be written
            const uint32_t core = get_arg_val<uint32_t>(TELL);
            if (core != 0xFFFFFFFFu) {
                noc_semaphore_inc(get_noc_addr(core & 0xFFFF, core >> 16, get_arg_val<uint32_t>(TELL + 1)), 1);
                noc_async_atomic_barrier();
            }
            told = true;
            progress = true;
        }
#ifndef COORD2_PUSH
        // groups without a destination: their counts are taken as they come (the words are at rest afterwards)
        for (uint32_t g = 0; g < GROUPS; ++g) {
            if (((taken >> g) & 1u) == 0 && get_arg_val<uint32_t>(OPS + g) == NONE &&
                hy4a::word(hy4a::C_GROUP + g)[0] >= USERS) {
                hy4a::take_word(hy4a::C_GROUP + g, USERS);
                taken |= 1u << g;
                progress = true;
            }
        }
#endif
#ifdef COORD2_PUSH
        // COORD2_PUSH (AttnLayer(x4="push")): nothing is read here. A group whose 8 partials are packed (the low
        // byte of its count) and that has a free slot is GRANTED the slot: the slot's address goes into the grant
        // word of its 8 attention cores (the argument behind the order), each writes its partial into the slot and
        // counts 0x100; at 8 of those the group is in the slot. A group without a destination is granted "nowhere"
        // (1), so that its attention cores end.
        for (uint32_t g = 0; g < GROUPS; ++g) {
            if (((taken >> g) & 1u) != 0 || get_arg_val<uint32_t>(OPS + g) != NONE) {
                continue;
            }
            const uint32_t count = hy4a::word(hy4a::C_GROUP + g)[0];
            if (((nowhere >> g) & 1u) == 0 && (count & 0xFFu) >= USERS) {
                grant(g, 1u);
                nowhere |= 1u << g;
                progress = true;
            } else if ((count >> 8) >= USERS) {
                hy4a::take_word(hy4a::C_GROUP + g, USERS * 0x101u);
                taken |= 1u << g;
                progress = true;
            }
        }
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            if (flying[lane].op != IDLE && (hy4a::word(hy4a::C_GROUP + flying_group[lane])[0] >> 8) >= USERS) {
                hy4a::take_word(hy4a::C_GROUP + flying_group[lane], USERS * 0x101u);
                taken |= 1u << flying_group[lane];
                pulled[lane] = flying[lane];
                flying[lane].op = IDLE;
                progress = true;
            }
        }
#else
        // pulls that have landed
        if ((flying[0].op != IDLE || flying[1].op != IDLE) && ncrisc_noc_reads_flushed(noc_index)) {
            for (uint32_t lane = 0; lane < LANES; ++lane) {
                if (flying[lane].op != IDLE) {
                    pulled[lane] = flying[lane];
                    flying[lane].op = IDLE;
                }
            }
            progress = true;
        }
#endif
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            // the lane's pulled group becomes the one it sends
            if (sending[lane].op == IDLE && pulled[lane].op != IDLE) {
                sending[lane] = pulled[lane];
                pulled[lane].op = IDLE;
                left[lane] = parts;
                next[lane] = 0;
                progress = true;
            }
            // its next hand-over
            if (sending[lane].op != IDLE && !open[lane] && left[lane] != 0) {
                const uint32_t op = sending[lane].op;
                const uint32_t offset = next[lane] * users * part_bytes;
                volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table + 16 * op);
                words[1] = offset;
                words[2] = get_arg_val<uint32_t>(SLOT + sending[lane].slot) + offset;
                words[0] = (1u << 31) | (users * part_bytes);
                noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * op));
                noc_async_atomic_barrier();
                open[lane] = true;
                --left[lane];
                ++next[lane];
                progress = true;
            }
        }
        // the next pulls, when none is on the NoC: a lane's next group, once its partials are all packed, into a
        // free slot (a lane that has nothing to send goes first; the other pulls ahead)
#ifdef COORD2_PUSH
        {
#else
        if (flying[0].op == IDLE && flying[1].op == IDLE) {
#endif
            for (uint32_t turn = 0; turn < 2 * LANES; ++turn) {
                const uint32_t lane = turn % LANES;
                const bool idle = sending[lane].op == IDLE;
                if ((turn < LANES) != idle || flying[lane].op != IDLE || pulled[lane].op != IDLE ||
                    lane_next[lane] >= lane_count[lane] || free_slots == 0) {
                    continue;
                }
                const uint32_t g = lane_groups[lane][lane_next[lane]];
                if ((hy4a::word(hy4a::C_GROUP + g)[0] & 0xFFu) < USERS) {
                    continue;
                }
                const uint32_t slot = __builtin_ctz(free_slots);
                free_slots &= ~(1u << slot);
                const uint32_t dst = staging + get_arg_val<uint32_t>(SLOT + slot);
#ifdef COORD2_PUSH
                grant(g, dst);
                flying_group[lane] = g;
#else
                hy4a::take_word(hy4a::C_GROUP + g, USERS);
                taken |= 1u << g;
                for (uint32_t u = 0; u < USERS; ++u) {
                    const uint32_t a0 = get_arg_val<uint32_t>(BLOCKS + u);
                    noc_async_read(
                        get_noc_addr((a0 & 0xFFFF) + g % 4, (a0 >> 16) + g / 4, partial),
                        dst + u * part_bytes,
                        part_bytes);
                }
#endif
                flying[lane] = {get_arg_val<uint32_t>(OPS + g), slot};
                ++lane_next[lane];
                progress = true;
            }
        }
        // the row stage
        if (!row_done && hy4a::word(hy4a::C_ROW)[0] >= USERS) {
            hy4a::take_word(hy4a::C_ROW, USERS);
            noc_semaphore_inc(get_noc_addr(ready), 1u << (2 * row_op));
            noc_async_atomic_barrier();
            row_done = true;
            progress = true;
        }
        if (progress) {
            polls = 0;
        } else if (++polls >= COORD2_WAIT_LIMIT) {
            hy4a::fail(hy4a::ST_SERVED, (closed << 8) | (open[0] ? 1u : 0u) | (open[1] ? 2u : 0u));
            return;
        }
    }
}
