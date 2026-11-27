// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// X4 of an 8-row pass cut to the rows in use (program.py AttnLayer(live=True); the 16-row form's rule of
// attn_rows.hpp for ONE sub-pass, with the attention cores, the relays, the merge kernel and the post hub left as
// they are). ONE header for what the coordinator (attn_coord.cpp) and the merge cores (attn_merge_dm.cpp) must agree
// on; free of kernel-only dependencies: tests/host_live.cpp runs the two parties against each other for all 256
// masks.
//
// The pass's live mask is one host-written word, the same on every core of every chip (HY4A_LIVE: its L1 address):
// bit u = token row u is in use. The rows SENT are sent(mask): the live rows, or row 0 when no row is live (so that
// every payload of X4 has at least one partial and every arrival is counted as it always was).
//   - a payload of X4 (a chip's partials of one head group; the column results of a mesh row's chips) holds the
//     partials of the sent rows only, in row order: row u at place(mask, u) x the partial's bytes, count(mask)
//     partials in all. The coordinator hands the op over with that many bytes (the sender's hand-over words).
//   - every attention core still packs and counts its final partial and every merge core still runs its whole
//     chain and counts C_ROW and A_CTX: a row that is not sent takes, for every partner's partial, THIS chip's own
//     partial of the row in its place (the empty partial of a row with nothing selected, which is what every
//     partner's partial of an idle row is), so its merges and its ctx are what they were, and it writes nothing
//     into the row staging.

#pragma once

#include <cstdint>

namespace hy4v {

constexpr uint32_t USERS = 8;

constexpr uint32_t popcount(uint32_t v) {
    uint32_t n = 0;
    for (; v != 0; v &= v - 1) {
        ++n;
    }
    return n;
}

// The rows whose partials travel.
constexpr uint32_t sent(uint32_t mask) {
    const uint32_t live = mask & ((1u << USERS) - 1u);
    return live != 0 ? live : 1u;
}
constexpr bool is_sent(uint32_t mask, uint32_t u) { return ((sent(mask) >> u) & 1u) != 0; }
constexpr uint32_t count(uint32_t mask) { return popcount(sent(mask)); }
// The place of row u's partial in a payload (u a sent row).
constexpr uint32_t place(uint32_t mask, uint32_t u) { return popcount(sent(mask) & ((1u << u) - 1u)); }

// f(u, k) for the sent rows u in row order, k = place(mask, u): how the coordinator fills a payload.
template <typename F>
inline __attribute__((always_inline)) void for_each_sent(uint32_t mask, F&& f) {
    const uint32_t rows = sent(mask);
    uint32_t k = 0;
    for (uint32_t u = 0; u < USERS; ++u) {
        if ((rows >> u) & 1u) {
            f(u, k);
            ++k;
        }
    }
}

}  // namespace hy4v
