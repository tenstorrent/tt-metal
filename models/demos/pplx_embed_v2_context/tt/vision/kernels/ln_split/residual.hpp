// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Where the tiles of the core-local residual live (tt/vision/ln_split.py): consecutive ranges, the first NA cores hold A tiles
// each, the others A + 4, all at the same L1 address. CTAs from I: GX, GY, NA, A, NOC x of the GX columns, y of the GY rows

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

template <uint32_t I>
struct Residual {
    static constexpr uint32_t GX = get_compile_time_arg_val(I), GY = get_compile_time_arg_val(I + 1);
    static constexpr uint32_t NA = get_compile_time_arg_val(I + 2), A = get_compile_time_arg_val(I + 3), B = A + 4;
    static uint64_t addr(uint32_t t, uint32_t base, uint32_t tile_bytes) {
        uint32_t k, s;
        if (t < NA * A) {
            k = t / A;
            s = t % A;
        } else {
            t -= NA * A;
            k = NA + t / B;
            s = t % B;
        }
        core = k;
        const uint32_t x = kernel_compile_time_args[I + 4 + k % GX], y = kernel_compile_time_args[I + 4 + GX + k / GX];
        return get_noc_addr(x, y, base + s * tile_bytes);
    }
    static inline uint32_t core;  // of the last addr()

    // Whether the way from the core at grid column x, row y to the core of the last addr() is shorter on NOC 0 (right and down, around the
    // 17 x 12 torus) than on NOC 1 (left and up). Ops that send their output on one NOC alone wait for it several times as long.
    static bool forward(uint32_t x, uint32_t y) {
        const int32_t dx = static_cast<int32_t>(core % GX) - x, dy = static_cast<int32_t>(core / GX) - y;
        const int32_t right = (dx < 0 ? dx + 17 : dx) + (dy < 0 ? dy + 12 : dy), left = (dx > 0 ? 17 - dx : -dx) + (dy > 0 ? 12 - dy : -dy);
        return right <= left;
    }

    // The tiles that the core at grid column x, row y holds at the end of mlp_ring, given as runs (pair of columns, first row, rows): where
    // they go and their index there. FORWARD: those for NOC 0, else those for NOC 1.
    template <bool FORWARD>
    static uint32_t final_tiles(
        uint32_t runs, uint32_t n_runs, uint32_t row0, uint32_t Kt, uint32_t x, uint32_t y, uint32_t base, uint32_t tile_bytes, uint64_t* home, uint16_t* from) {
        uint32_t n = 0, at = 0;
        for (uint32_t q = 0; q < n_runs; ++q) {
            const uint32_t pair = get_arg_val<uint32_t>(runs + 3 * q), r0 = get_arg_val<uint32_t>(runs + 3 * q + 1);
            const uint32_t cnt = 2 * get_arg_val<uint32_t>(runs + 3 * q + 2);
            for (uint32_t t = 0; t < cnt; ++t, ++at) {
                const uint64_t a = addr((row0 + r0 + t / 2) * Kt + 2 * pair + t % 2, base, tile_bytes);
                if (forward(x, y) == FORWARD) {
                    home[n] = a;
                    from[n++] = at;
                }
            }
        }
        return n;
    }
};
