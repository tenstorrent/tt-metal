// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The residual write of a slab from the devices' partial sums, on the four-device line.  Every device sends each peer
// that peer's slice of its own partial unchanged; the owner adds the four parts once and writes the branches' residual
// rows.
//
// Everything goes by units: up to UNIT_TILES tiles of the slice (its pages: [tile row][SLICE]) that lie side by side in
// one DRAM bank, so a unit is one packet, one read or write of a branch's residual in DRAM, and a few reads of the
// partial.  Unit u = run u / BANKS of bank u % BANKS belongs to writing core u % WRITERS as its unit u / WRITERS.
// Packets land in that core's cb_parts, which holds [own part | the peers' in rank order] of all its units.  A hub core
// per link and direction sends the units of every other bank; WRITERS is a multiple of LINKS, so a core's packets from
// one device come over one link, in order.
#pragma once
#include <cstdint>

constexpr uint32_t DEVICES = get_named_compile_time_arg_val("devices"), SLICE = get_named_compile_time_arg_val("slice"),
                   TILE_ROWS = get_named_compile_time_arg_val("tile_rows"),
                   LINKS = get_named_compile_time_arg_val("links"), BANKS = get_named_compile_time_arg_val("banks"),
                   BRANCHES = get_named_compile_time_arg_val("branches"),
                   UNIT_TILES = get_named_compile_time_arg_val("unit_tiles"),
                   WRITERS = get_named_compile_time_arg_val("writers");
constexpr uint32_t PAGES = TILE_ROWS * SLICE, BANK_PAGES = PAGES / BANKS,
                   UNITS = (BANK_PAGES + UNIT_TILES - 1) / UNIT_TILES * BANKS;
constexpr uint32_t COEF_ROWS = (SLICE - 1 + (UNIT_TILES - 1) * BANKS) / SLICE + 1;  // row tiles a unit may touch
constexpr uint32_t cb_packets = 0, cb_parts = 1, cb_residual = 2, cb_coef = 3, cb_sum = 4, cb_out = 16;
static_assert(PAGES % BANKS == 0 && BANKS % LINKS == 0 && WRITERS % LINKS == 0);

constexpr uint32_t unit_page(uint32_t unit) {
    return unit / BANKS * UNIT_TILES * BANKS + unit % BANKS;
}  // its first; the next + BANKS
constexpr uint32_t unit_tiles(uint32_t unit) {
    const uint32_t left = BANK_PAGES - unit / BANKS * UNIT_TILES;
    return left < UNIT_TILES ? left : UNIT_TILES;
}
