// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a46: mixed row-tiles (rows of several modalities) built from row runs by NoC copies instead of word loops on the
// reader RISC. A row-tile's rows are split in maximal runs of one code, cut at row 16 (the face boundary): within a
// face half a run is one contiguous byte range per column face. Data movement only (bit-identical).
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct A46RowRuns {
    uint8_t start[32];
    uint8_t end[32];
    uint8_t code[32];
    uint32_t n;
};

inline void a46_make_runs(const uint8_t* code, A46RowRuns& rr) {
    rr.n = 0;
    uint32_t t = 0;
    while (t < 32) {
        const uint32_t lim = t < 16 ? 16 : 32;
        uint32_t e = t + 1;
        while (e < lim && code[e] == code[t]) {
            ++e;
        }
        rr.start[rr.n] = t;
        rr.end[rr.n] = e;
        rr.code[rr.n] = code[t];
        ++rr.n;
        t = e;
    }
}

// Rows [a, b) (one face half) of an L1 tile at src to the same rows of the L1 tile at dst, both column faces.
// RB: bytes of one face row (16 datums: 32 for bf16, 64 for fp32).
template <uint32_t RB>
inline void a46_copy_run(uint32_t src, uint32_t dst, uint32_t a, uint32_t b) {
    const uint32_t h = a >> 4;
    const uint32_t len = (b - a) * RB;
    for (uint32_t cf = 0; cf < 2; ++cf) {
        const uint32_t off = (h * 2 + cf) * 16 * RB + (a & 15) * RB;
        noc_async_read(get_noc_addr(src + off), dst + off, len);
    }
}
