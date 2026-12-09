// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm: where the tile-rows of the work split lie in a ROW_MAJOR tensor. Shared by the reader
// (sticks -> cb_input_sticks) and the writer (cb_output_sticks -> sticks) so both walk the same pages.
//
// A ROW_MAJOR tensor has one page per row (a stick of W values) and no tile padding of H, while the split
// counts tile-rows with per-image padding (tensor_tile_rows = images x ceil(H / 32)). Tile-row t therefore
// covers the sticks image * H + [32 * r, min(32 * r + 32, H)) with image = t / ceil(H / 32),
// r = t % ceil(H / 32); the last tile-row of an image may be short. Consecutive tile-rows of one image are one
// contiguous run of sticks, which is the unit the kernel-lib stick helpers take.

#pragma once

#include <cstdint>

#include "aten_layer_norm_args.hpp"

namespace gen_layer_norm {

constexpr uint32_t cb_input_sticks = ::aten_layer_norm::cb::INPUT_STICKS;
constexpr uint32_t cb_output_sticks = ::aten_layer_norm::cb::OUTPUT_STICKS;
constexpr uint32_t sticks_per_tile_row = 32;

// Calls run(first_stick, num_sticks) once per image the tile-rows [first_tile_row, first_tile_row + tile_rows)
// touch, in order. Every run starts on a tile-row boundary of its image; only its last tile-row may be short.
template <typename Run>
FORCE_INLINE void for_each_stick_run(uint32_t image_height, uint32_t first_tile_row, uint32_t tile_rows, Run&& run) {
    const uint32_t image_tile_rows = (image_height + sticks_per_tile_row - 1) / sticks_per_tile_row;
    uint32_t image = first_tile_row / image_tile_rows;
    uint32_t row_in_image = first_tile_row % image_tile_rows;
    while (tile_rows != 0) {
        const uint32_t rows_to_image_end = image_tile_rows - row_in_image;
        const uint32_t run_tile_rows = tile_rows < rows_to_image_end ? tile_rows : rows_to_image_end;
        const uint32_t first_stick_in_image = row_in_image * sticks_per_tile_row;
        const uint32_t sticks_to_image_end = image_height - first_stick_in_image;
        const uint32_t run_sticks = run_tile_rows * sticks_per_tile_row < sticks_to_image_end
                                        ? run_tile_rows * sticks_per_tile_row
                                        : sticks_to_image_end;
        run(image * image_height + first_stick_in_image, run_sticks);
        tile_rows -= run_tile_rows;
        ++image;
        row_in_image = 0;
    }
}

}  // namespace gen_layer_norm
