// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Record assembly shared by the writer (BRISC) and the reader (NCRISC): perf_experiments/tail_overlap.
// One 320-B record per output row, from the record-word tiles (per 16-value group: exponent word in col p,
// nibble words in cols 6 + p and 14 + p, p = the unit tile's parity in the record tile). Same code as the
// writer's former W-records loop, moved here so NCRISC can assemble a share of the rows after its gather.
#pragma once

#include <cstdint>

namespace ds41_records {

constexpr uint32_t WORD_TILE = 1024;  // uint32 words per tile

// Assemble row k of the unit (record words at wbase_r) into rw (record_bytes / 4 words).
template <uint32_t ratio>
inline void assemble_row(const uint32_t* wbase_r, uint32_t k, uint32_t* rw) {
    const uint32_t* wk = wbase_r + (ratio == 2 ? (4 * (k / 2) + (k % 2)) * 16 : k * 16);
#pragma GCC unroll 8
    for (uint32_t c4 = 0; c4 < 8; ++c4) {
        uint32_t e[4], n0[4], n1[4];
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t c = 2 * c4 + j / 2;
            const uint32_t half = j % 2;
            uint32_t base;
            if constexpr (ratio == 2) {
                base = ((c % 8) / 2) * 256 + (8 * half + 2 * (c % 2)) * 16 + c / 8;
            } else {
                const uint32_t i = c / 4;
                base = (i / 2) * WORD_TILE + (c % 4) * 256 + (8 * half) * 16 + (i % 2);
            }
            e[j] = wk[base];
            n0[j] = wk[base + 6];
            n1[j] = wk[base + 14];
        }
        const uint32_t ew = (e[0] & 0xFF) | ((e[1] & 0xFF) << 8) | ((e[2] & 0xFF) << 16) | (e[3] << 24);
        rw[c4] = ew;
        rw[8 + c4] = ew;
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            rw[16 + 8 * c4 + 2 * j] = n0[j];
            rw[16 + 8 * c4 + 2 * j + 1] = n1[j];
        }
    }
    asm volatile("" ::: "memory");
}

// Rows [k0, k1) of unit u: assemble (rows < valid) into rec_buf row k, else the zero record; one write each.
template <uint32_t ratio, uint32_t rows_per_unit, uint32_t record_bytes, typename Accessor>
inline void write_rows(
    const Accessor& rec_acc,
    const uint32_t* wbase_r,
    uint32_t u,
    uint32_t k0,
    uint32_t k1,
    uint32_t valid,
    uint32_t rec_buf,
    uint32_t zero_rec) {
    const uint32_t r0 = u * rows_per_unit;
    for (uint32_t k = k0; k < k1; ++k) {
        const uint32_t row = r0 + k;
        uint32_t src = zero_rec;
        if (row < valid) {
            src = rec_buf + k * record_bytes;
            assemble_row<ratio>(wbase_r, k, reinterpret_cast<uint32_t*>(src));
        }
        noc_async_write<NOC_MAX_BURST_SIZE>(src, rec_acc.get_noc_addr(row), record_bytes);
    }
}

}  // namespace ds41_records
