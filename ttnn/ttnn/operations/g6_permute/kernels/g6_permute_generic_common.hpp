// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// g6_permute generic regimes (page_copy, rm_block_transpose, tile_gather).
//
// A core walks a contiguous range of blocks. The block index is a mixed-radix number whose digits
// (outermost first) are described by the common runtime args after the buffer address:
//     crta[1]                      = number of digits
//     crta[2 + d * (1 + NACC)]     = extent of digit d
//     crta[3 + d * (1 + NACC) + k] = contribution of one step of digit d to accumulator k
// The accumulators are linear in the digits (input page base, output page base, element offsets,
// block starts); the host picks what each one means per regime. A core's runtime args are
//     rt[0] = first block, rt[1] = block count, rt[2 + d] = digit d of the first block,
// so no kernel ever divides a block index.
namespace g6_permute_generic {

constexpr uint32_t MAX_DIGITS = 12;
constexpr uint32_t NACC = 7;
constexpr uint32_t CRTA_TABLE = 1;  // crta[0] is the buffer address
constexpr uint32_t RT_DIGITS = 2;

struct Odometer {
    uint32_t num_digits;
    uint32_t extent[MAX_DIGITS];
    uint32_t step[MAX_DIGITS][NACC];
    uint32_t digit[MAX_DIGITS];
    uint32_t acc[NACC];

    void load() {
        num_digits = get_common_arg_val<uint32_t>(CRTA_TABLE);
        for (uint32_t k = 0; k < NACC; ++k) {
            acc[k] = 0;
        }
        for (uint32_t d = 0; d < num_digits; ++d) {
            const uint32_t base = CRTA_TABLE + 1 + d * (1 + NACC);
            extent[d] = get_common_arg_val<uint32_t>(base);
            digit[d] = get_arg_val<uint32_t>(RT_DIGITS + d);
            for (uint32_t k = 0; k < NACC; ++k) {
                step[d][k] = get_common_arg_val<uint32_t>(base + 1 + k);
                acc[k] += digit[d] * step[d][k];
            }
        }
    }

    void advance() {
        for (uint32_t d = num_digits; d-- > 0;) {
            for (uint32_t k = 0; k < NACC; ++k) {
                acc[k] += step[d][k];
            }
            if (++digit[d] < extent[d]) {
                return;
            }
            for (uint32_t k = 0; k < NACC; ++k) {
                acc[k] -= extent[d] * step[d][k];
            }
            digit[d] = 0;
        }
    }
};

// Blackhole DRAM reads need local and remote addresses equal mod 64: every staging area starts at
// a 64-B boundary (each CB page carries 64 B of slack for this).
FORCE_INLINE uint32_t align64(uint32_t addr) { return (addr + 63u) & ~63u; }

FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Element offset of (row, col) inside a 32x32 tile of four 16x16 faces; separable: R(row) + C(col).
FORCE_INLINE uint32_t tile_row_off(uint32_t r) { return ((r >> 4) << 9) | ((r & 15u) << 4); }
FORCE_INLINE uint32_t tile_col_off(uint32_t c) { return ((c >> 4) << 8) | (c & 15u); }

FORCE_INLINE void compiler_fence() { asm volatile("" ::: "memory"); }

}  // namespace g6_permute_generic
