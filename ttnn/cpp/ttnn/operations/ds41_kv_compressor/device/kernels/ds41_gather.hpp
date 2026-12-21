// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// p gather shared by the reader (NCRISC, NoC 0: p col tiles [0, p_wt - brisc_cols)) and the writer (BRISC,
// NoC 1: [p_wt - brisc_cols, p_wt)) — Perf 1, perf_experiments/gather_split_noc. A unit's chunk (col tile c,
// face half fh) lands in unit tile page_of(c), face c % 4, rows 8 fh .. 8 fh + 7; it belongs to part
// part_of(c) (the reader pushes a unit in two parts, perf_experiments/half_unit_overlap). Each RISC walks its
// columns starting at a unit-dependent column so concurrent cores spread over the DRAM banks (bank = page % 8).
#pragma once

#include <cstdint>

namespace ds41_gather {

constexpr uint32_t P_TILE = 4096;  // fp32 tile
constexpr uint32_t P_FACE = 1024;
constexpr uint32_t CHUNK = 512;  // 8 rows x 16 fp32

template <uint32_t ratio>
inline uint32_t page_of(uint32_t c) {
    if constexpr (ratio == 2) {
        // DEST slot order [K0, K1, G0, G1, K2, K3, G2, G3]: kv col tiles 0-15, gate 16-31.
        const uint32_t t4 = (c % 16) / 4;
        return (t4 / 2) * 4 + (c / 16) * 2 + (t4 % 2);
    } else {
        return c / 4;
    }
}

template <uint32_t ratio>
inline uint32_t part_of(uint32_t c) {
    return page_of<ratio>(c) / (ratio == 2 ? 4 : 2);  // half of the unit's tiles per part
}

// Issue this RISC's chunk reads of part k of unit u (columns [lo, lo + n), walk rotated by u).
template <uint32_t ratio, uint32_t p_wt, typename Accessor>
inline void issue_part(const Accessor& p_acc, uint32_t u, uint32_t k, uint32_t lo, uint32_t n, uint32_t unit_base) {
    const uint32_t band = u / 4;
    const uint32_t fv = (u % 4) / 2;  // top / bottom faces of the p tile
    const uint32_t rh = u % 2;        // rows 0-7 / 8-15 of the face
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t c = lo + (j + u) % n;
        if (part_of<ratio>(c) != k) {
            continue;
        }
        const uint32_t dst = unit_base + page_of<ratio>(c) * P_TILE + (c % 4) * P_FACE;
        for (uint32_t fh = 0; fh < 2; ++fh) {
            noc_async_read(
                p_acc.get_noc_addr(band * p_wt + c, (2 * fv + fh) * P_FACE + rh * CHUNK), dst + fh * CHUNK, CHUNK);
        }
    }
}

}  // namespace ds41_gather
