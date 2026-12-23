// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "all_to_all_tilize_common.hpp"
#include "experimental/kernel_args.h"

// Row-major input: tilizes each tile row the reader fetched (32 input rows, tiles_per_row tiles wide) into the packet
// buffer the writer sends from, one page per tile.
//
// After each destination range it pads the buffer (range_pad_tiles, all_to_all_tilize_common.hpp).
//
// Runtime args: the number of ranges this core converts (num_ranges) and each range's tile rows (range_tile_rows).
void kernel_main() {
    constexpr uint32_t tiles_per_row = get_arg(args::tiles_per_row);
    constexpr uint32_t range_align_tiles = get_arg(args::range_align_tiles);
    const uint32_t num_ranges = get_arg(args::num_ranges);
    const auto range_tile_rows = get_arg(args::range_tile_rows);
    if (num_ranges == 0) {
        return;
    }
    DataflowBuffer dfb_rows(dfb::rows);
    DataflowBuffer dfb_packet(dfb::packet);
    compute_kernel_hw_startup(dfb::rows, dfb::packet);
    for (uint32_t range = 0; range < num_ranges; ++range) {
        const uint32_t tile_rows = range_tile_rows[range];
        compute_kernel_lib::tilize<
            tiles_per_row,
            dfb::rows,
            dfb::packet,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure,
            compute_kernel_lib::tilize_config::Fp32Mode::Fast>(dfb_rows, dfb_packet, tile_rows);
        const uint32_t pad_tiles = range_pad_tiles(tile_rows * tiles_per_row, range_align_tiles);
        if (pad_tiles > 0) {
            dfb_packet.reserve_back(pad_tiles);
            dfb_packet.push_back(pad_tiles);
        }
    }
}
