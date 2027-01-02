// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Shared by the reader and writer kernels of the register-based (NC) argmax of a ROW_MAJOR input.

/**
 * Which elements of one slab make up one compute tile.
 *
 * The reduction is element-wise across the slabs of the reduced dim, so the compute kernel does not
 * care which element of the tensor sits where in a tile, only that the reader fills every slab's
 * tile the same way and the writer reads the result tile back the same way. A slab is `inner_rows`
 * rows (pages) of `width` elements. It is cut along page boundaries: a tile holds `rows_per_tile`
 * whole rows when a row fits in a tile, otherwise one of the `segments_per_row` pieces of a row.
 * Row r of a tile starts at tile element r * row_stride_elems (the factory picks the stride so that
 * every row starts on a NOC-aligned address); the elements in between are unused.
 */
struct ArgmaxNcRowMajorTile {
    uint32_t first_row;      // first row of the slab held by this tile
    uint32_t num_rows;       // rows held by this tile
    uint32_t offset_in_row;  // first element taken from each of those rows
    uint32_t elems_per_row;  // elements taken from each of those rows
};

inline constexpr uint32_t ARGMAX_NC_ELEMS_PER_TILE = 1024;

inline ArgmaxNcRowMajorTile argmax_nc_row_major_tile(
    uint32_t tile_in_slab, uint32_t width, uint32_t inner_rows, uint32_t rows_per_tile, uint32_t segments_per_row) {
    // Either rows_per_tile or segments_per_row is 1.
    const uint32_t first_row = (tile_in_slab / segments_per_row) * rows_per_tile;
    const uint32_t offset_in_row = (tile_in_slab % segments_per_row) * ARGMAX_NC_ELEMS_PER_TILE;
    const uint32_t rows_left = inner_rows - first_row;
    const uint32_t elems_left = width - offset_in_row;
    return {
        .first_row = first_row,
        .num_rows = rows_left < rows_per_tile ? rows_left : rows_per_tile,
        .offset_in_row = offset_in_row,
        .elems_per_row = elems_left < ARGMAX_NC_ELEMS_PER_TILE ? elems_left : ARGMAX_NC_ELEMS_PER_TILE,
    };
}
