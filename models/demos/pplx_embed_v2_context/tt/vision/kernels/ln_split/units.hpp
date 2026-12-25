// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Where the normalized tiles go if the next op wants them in the L1 of certain cores: Units for mlp_ring, GroupRows for attention_ring.

// Units (tt/vision/mlp_ring.py, Preload): grid row r of that op owns consecutive tile rows, which
// it takes in units of two; one core of the grid row holds a unit in its L1, [2][Wt + 1] tiles (the last column is for a tile
// of ones), and multicasts it. The core is about the one that normalizes the unit, so the tiles have a short way.
// CTAs from I: GX, GY, tile rows, Wt, NOC x of the GX columns, y of the GY rows

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// the column of the core that holds unit u of `units`
constexpr uint32_t unit_column(uint32_t u, uint32_t units, uint32_t gx) { return (2 * u + 1) * gx / (2 * units); }

template <uint32_t I>
struct Units {
    static constexpr uint32_t GX = get_compile_time_arg_val(I), GY = get_compile_time_arg_val(I + 1);
    static constexpr uint32_t ROWS = get_compile_time_arg_val(I + 2), Wt = get_compile_time_arg_val(I + 3);
    static constexpr uint32_t BASE = ROWS / GY, EXTRA = ROWS % GY;  // the first EXTRA grid rows own one row more
    static uint64_t addr(uint32_t t, uint32_t base, uint32_t tile_bytes) {
        const uint32_t row = t / Wt, k = t % Wt, big = EXTRA * (BASE + 1);
        const uint32_t r = row < big ? row / (BASE + 1) : EXTRA + (row - big) / BASE;
        const uint32_t i = row - (row < big ? r * (BASE + 1) : big + (r - EXTRA) * BASE);
        const uint32_t c = unit_column(i / 2, (BASE + (r < EXTRA) + 1) / 2, GX);
        const uint32_t x = kernel_compile_time_args[I + 4 + c], y = kernel_compile_time_args[I + 4 + GX + r];
        return get_noc_addr(x, y, base + (i % 2 * (Wt + 1) + k) * tile_bytes);
    }
};

// GroupRows (tt/vision/attention_ring.py, input_target): the M groups of H consecutive cores own consecutive tile rows, the last ones one row
// more; each core of a group holds one or two of its rows, [rows][Wt] tiles, the first ones one row more.
// CTAs from I: GX, GY, tile rows, Wt, NOC x of the GX columns, y of the GY rows, M, H
template <uint32_t I>
struct GroupRows {
    static constexpr uint32_t GX = get_compile_time_arg_val(I), GY = get_compile_time_arg_val(I + 1);
    static constexpr uint32_t ROWS = get_compile_time_arg_val(I + 2), Wt = get_compile_time_arg_val(I + 3);
    static constexpr uint32_t M = get_compile_time_arg_val(I + 4 + GX + GY), H = get_compile_time_arg_val(I + 5 + GX + GY);
    static constexpr uint32_t BASE = ROWS / M, SMALL = (M - ROWS % M) * BASE;  // SMALL: rows of the groups without one more
    static uint64_t addr(uint32_t t, uint32_t base, uint32_t tile_bytes) {
        const uint32_t row = t / Wt, k = t % Wt;
        const bool big = row >= SMALL;
        const uint32_t n = BASE + big, g = big ? M - ROWS % M + (row - SMALL) / n : row / n, i = (big ? row - SMALL : row) % n;
        const uint32_t q = n / H, more = n % H * (q + 1);  // the first n % H cores hold q + 1 rows
        const uint32_t h = i < more ? i / (q + 1) : n % H + (i - more) / q, at = i < more ? i % (q + 1) : (i - more) % q;
        const uint32_t core = g * H + (h + g * 3 / 8) % H;  // see _core() there
        const uint32_t x = kernel_compile_time_args[I + 4 + core % GX], y = kernel_compile_time_args[I + 4 + GX + core / GX];
        return get_noc_addr(x, y, base + (at * Wt + k) * tile_bytes);
    }
};
