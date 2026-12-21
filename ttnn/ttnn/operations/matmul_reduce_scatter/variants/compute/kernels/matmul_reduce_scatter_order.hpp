// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — the window order of a call, shared by the matmul cores' reader, writer and compute.

#pragma once

#include <cstdint>

namespace mrs {

// The first `grp` entries are K-interleaved (Perf 1 of bucket compute, round 3,
// perf_experiments/first_pass_interleave): K-block b of the resident operand, landed once in the first pass, feeds
// K-block b of entries 0 .. grp-1 back to back, each with its own streamed window, so every first-pass window carries
// grp entries' compute and the first pass's reads hide under it. Window order: (e0,0) (e1,0) (e0,1) (e1,1) ...
// (e0,nkb-1) (e1,nkb-1), then entries grp.. one after the other as before (grp = 1: the plain order). Every K-block of
// an entry comes in increasing order, so each piece's K accumulation order is unchanged, and entry 0 is the first to
// use each K-block (the first pass's reads go with it).
struct Win {
    uint32_t e, blk;
};

inline __attribute__((always_inline)) Win window_of(uint32_t s, uint32_t nkb, uint32_t grp) {
    return s >= grp * nkb ? Win{s / nkb, s % nkb} : Win{s % grp, s / grp};
}

}  // namespace mrs
