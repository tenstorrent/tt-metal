// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Copy choice of in-group expert copies inside the tilize cores (DeepSeek-V4.1-Flash DSV41_MOE_RC with
// DSV41_MOE_RC_CHOICE=tilize). An expert may have a copy on another chip of its dispatch group (a mesh column). The
// dispatch gives both chips the expert's tokens, and every chip of the group sees the same expert ids. Each chip
// records the tokens of an expert with a copy in both slots it may run (home and copy), and the drain core keeps one
// of the two lists after the scan. Every chip computes the same choice from the same ids, so exactly one chip of the
// group runs each expert, with the same tokens in the same order and the same k as a single slot would get. The copy
// holds the same weight bits, so the result is bit-exact.
//
// With MOE_COMPUTE_RC_CHOICE=1, a mapping tensor with one page more than the mesh has devices carries the choice
// table in that last page (u16):
//   [0]      experts with a copy in this layer, over the mesh (0: no choice, the stock scan runs)
//   [1]      EPC, home experts per chip; [2] NG, experts per dispatch group
//   [8 + g]  first expert id c0 of dispatch group g. The group's experts are c0 .. c0 + NG - 1, and group position p
//            holds c0 + p * EPC .. c0 + (p + 1) * EPC - 1 in its first EPC local slots (the sequential map).
//   [32 + e] the copy of expert e: 0xFFFF none, else (group position of the copy's chip << 8) | its local slot there.
// Choice (rc_choice.cpp's rule): load of a position = sum over its active experts of ceil(rows / tokens_per_chunk).
// The experts without a copy count at home; then the experts with a copy, in ascending id, each go whole to the less
// loaded of its two positions, and a tie stays home.

#pragma once

#include <stdint.h>

#include "internal/risc_attribs.h"

namespace moe_rc {

constexpr uint32_t kGroupMax = 64;   // experts of a dispatch group
constexpr uint32_t kHistWords = 32;  // a histogram travels as u16 pairs, kGroupMax / 2 words
constexpr uint32_t kTableHeader = 32;
constexpr uint32_t kNone = 0xFF;

struct Group {
    uint32_t c0 = 0;
    uint32_t ng = 0;
    uint32_t epc = 0;
    uint32_t nrep = 0;
    uint8_t slot[kGroupMax];      // local slot on this chip of group expert li (home or copy), kNone if neither
    uint8_t rep_li[kGroupMax];    // group experts with a copy, ascending
    uint8_t rep_pos[kGroupMax];   // group position of that copy
    uint8_t rep_slot[kGroupMax];  // local slot of that copy on its chip
};

// Reads the table page of this group. Returns false when the group has no copy in this layer (the stock scan runs).
inline bool setup(const uint16_t* table, uint32_t group, uint32_t pos, Group& g) {
    if (table[0] == 0) {
        return false;
    }
    g.epc = table[1];
    g.ng = table[2];
    g.c0 = table[8 + group];
    ASSERT(g.ng <= kGroupMax && (pos + 1) * g.epc <= g.ng);
    for (uint32_t li = 0; li < g.ng; ++li) {
        g.slot[li] = kNone;
    }
    for (uint32_t j = 0; j < g.epc; ++j) {
        g.slot[pos * g.epc + j] = j;
    }
    g.nrep = 0;
    const uint16_t* copies = table + kTableHeader + g.c0;
    for (uint32_t li = 0; li < g.ng; ++li) {
        const uint32_t v = copies[li];
        if (v == 0xFFFF) {
            continue;
        }
        g.rep_li[g.nrep] = li;
        g.rep_pos[g.nrep] = v >> 8;
        g.rep_slot[g.nrep] = v & 0xFF;
        if ((v >> 8) == pos) {
            g.slot[li] = v & 0xFF;
        }
        ++g.nrep;
    }
    return g.nrep != 0;
}

inline void pack_hist(volatile tt_l1_ptr uint32_t* dst, const uint32_t* hist) {
    for (uint32_t j = 0; j < kHistWords; ++j) {
        dst[j] = hist[2 * j] | (hist[2 * j + 1] << 16);
    }
}

inline void add_hist(uint32_t* hist, const volatile tt_l1_ptr uint32_t* src) {
    for (uint32_t j = 0; j < kHistWords; ++j) {
        const uint32_t v = src[j];
        hist[2 * j] += v & 0xFFFF;
        hist[2 * j + 1] += v >> 16;
    }
}

// Bit s set: local slot s of this chip (position pos) loses its expert this round; its token list is not run.
template <uint32_t Positions, uint32_t TokensPerChunk>
inline uint32_t choose(const Group& g, const uint32_t* hist, uint32_t pos) {
    uint8_t has_copy[kGroupMax];
    for (uint32_t li = 0; li < g.ng; ++li) {
        has_copy[li] = 0;
    }
    for (uint32_t i = 0; i < g.nrep; ++i) {
        has_copy[g.rep_li[i]] = 1;
    }
    uint32_t load[Positions];
    for (uint32_t p = 0; p < Positions; ++p) {
        load[p] = 0;
    }
    for (uint32_t li = 0; li < g.ng; ++li) {
        if (!has_copy[li]) {
            load[li / g.epc] += (hist[li] + TokensPerChunk - 1) / TokensPerChunk;
        }
    }
    uint32_t drop = 0;
    for (uint32_t i = 0; i < g.nrep; ++i) {
        const uint32_t li = g.rep_li[i];
        const uint32_t units = (hist[li] + TokensPerChunk - 1) / TokensPerChunk;
        if (units == 0) {
            continue;
        }
        const uint32_t home = li / g.epc, copy = g.rep_pos[i];
        if (load[copy] < load[home]) {
            load[copy] += units;
            if (home == pos) {
                drop |= 1u << (li - home * g.epc);
            }
        } else {
            load[home] += units;
            if (copy == pos) {
                drop |= 1u << g.rep_slot[i];
            }
        }
    }
    return drop;
}

}  // namespace moe_rc
