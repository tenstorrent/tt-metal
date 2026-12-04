// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring_x hop groups (EX_HOPG): a deal runs over the rows of several shards of an expert at once. Expert g's rows
// of shard s are the entries so[s] .. so[s + 1] of its list (so = soff + 16 g, token order); a group is a mask of
// shards, its local row i the i-th of the expert's entries in the group's shards (ascending shard). Shared by the
// reader (ids) and the writer (y rows), so both map a unit's rows the same way.

#pragma once

#include <cstdint>

namespace ring_seg {

// shard masks of the hop groups: hop k (shard hop_s[k]) starts a new group when bit k of hopg is set (k >= 1)
template <uint32_t S>
inline uint32_t groups(uint32_t r, uint32_t hopg, uint32_t* gmask, uint32_t* glast) {
    uint32_t hop_s[S];
    uint32_t k = 0;
    hop_s[k++] = r;
    for (uint32_t d = 1; k < S; ++d) {
        const uint32_t a = (r + S - d) % S, b = (r + d) % S;
        hop_s[k++] = a;
        if (k < S && b != a) {
            hop_s[k++] = b;
        }
    }
    uint32_t ng = 0;
    for (k = 0; k < S; ++k) {
        if (k == 0 || ((hopg >> k) & 1)) {
            gmask[ng++] = 0;
        }
        gmask[ng - 1] |= 1u << hop_s[k];
        glast[ng - 1] = k;
    }
    return ng;
}

// a70 s23 MoE ring (moe_ring.py): segments are half shards (segment 2 s: shard s's forward half, 2 s + 1 its
// backward half; so has 2 S + 1 boundaries). Hop k of ring position r: the forward half of shard r - k (it travels
// +1 per hop) and the backward half of shard r + k (-1 per hop). Use Cursor<2 S> / count<2 S> with these masks.
// hopg: bit k (k >= 1) = hop k starts a new deal (0xFE: a deal per hop); a deal takes its hops' segments at once (one
// weight read per expert and deal) and waits for the arrival of its last hop (glast)
template <uint32_t S>
inline uint32_t mring_groups(uint32_t r, uint32_t hopg, uint32_t* gmask, uint32_t* glast) {
    uint32_t ng = 0;
    for (uint32_t k = 0; k < S; ++k) {
        if (k == 0 || ((hopg >> k) & 1)) {
            gmask[ng++] = 0;
        }
        gmask[ng - 1] |= (1u << (2 * ((r + S - k) % S))) | (1u << (2 * ((r + k) % S) + 1));
        glast[ng - 1] = k;
    }
    return ng;
}

// rows of mask's shards
template <uint32_t S>
inline uint32_t count(const volatile tt_l1_ptr uint32_t* so, uint32_t mask) {
    uint32_t n = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if ((mask >> s) & 1) {
            n += so[s + 1] - so[s];
        }
    }
    return n;
}

// walks the list positions of local rows i, i + 1, ...
template <uint32_t S>
struct Cursor {
    const volatile tt_l1_ptr uint32_t* so;
    uint32_t mask, s, pos, end;
    // positioned at local row i (mask full: pos = i)
    inline void start(const volatile tt_l1_ptr uint32_t* so_, uint32_t mask_, uint32_t i) {
        so = so_;
        mask = mask_;
        for (s = 0; s < S; ++s) {
            if (!((mask >> s) & 1)) {
                continue;
            }
            const uint32_t len = so[s + 1] - so[s];
            if (i < len) {
                pos = so[s] + i;
                end = so[s + 1];
                return;
            }
            i -= len;
        }
        pos = end = 0xFFFFFFFFu;  // past the group's rows
    }
    // contiguous entries left in the current shard
    inline uint32_t run() const { return end - pos; }
    inline void advance(uint32_t n) {  // n <= run(); moves to the next shard of the mask when this one is used up
        pos += n;
        if (pos < end) {
            return;
        }
        for (++s; s < S; ++s) {
            if ((mask >> s) & 1 && so[s + 1] > so[s]) {
                pos = so[s];
                end = so[s + 1];
                return;
            }
        }
        pos = end = 0xFFFFFFFFu;
    }
};

}  // namespace ring_seg
