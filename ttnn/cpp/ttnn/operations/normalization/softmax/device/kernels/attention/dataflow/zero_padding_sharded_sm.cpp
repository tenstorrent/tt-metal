// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "mask_padded_tile.hpp"

// Hands the input shard to the compute one row at a time, after zeroing the padding columns of the row's last tile
// (see zero_padded_columns). Used only in place, so the shard is also the output, whose padding the compute
// overwrites anyway.
void kernel_main() {
    constexpr std::uint32_t block_h = get_arg(args::block_h);
    constexpr std::uint32_t block_w = get_arg(args::block_w);
    constexpr std::uint32_t num_datum_padded = get_arg(args::num_datum_padded);
    constexpr std::uint32_t tile_hw = get_arg(args::tile_hw);

    DataflowBuffer dfb_in0_obj(dfb::in0);
    const std::uint32_t tile_bytes = dfb_in0_obj.get_entry_size();
    for (std::uint32_t h = 0; h < block_h; ++h) {
        dfb_in0_obj.reserve_back(block_w);
        zero_padded_columns<num_datum_padded, tile_hw, get_dataformat(dfb::in0)>(
            dfb_in0_obj.get_write_ptr() + (block_w - 1) * tile_bytes);
        dfb_in0_obj.push_back(block_w);
    }
}
