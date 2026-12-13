// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"

// The seven-tile layouts use this grid mapping on every SP rank.
// For smaller inputs use the shifted rectangle. The two-block plan folds
// the top row down the right edge and into the gap between the ports.
constexpr uint32_t input_pairs = 2;
constexpr bool launch_input =
    moe_block_args::kEnabled && use_weight_flags(get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask));

template <bool Writer>
FORCE_INLINE void start_input() {
    constexpr uint32_t mask = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask);
    const uint32_t x = get_absolute_logical_x();
    const uint32_t y = get_absolute_logical_y();
    const uint32_t row = finish_workers && x == 11 ? 0 : y;
    const uint32_t pair = row % num_pairs;
    if (pair >= input_pairs) {
        return;
    }
    const bool lower = row >= num_pairs;
    const uint32_t col = finish_workers ? (x == 11 ? y - 1 : (y == 0 ? x + 5 : x)) : x - lower;
    if (!(mask & (1u << col))) {
        return;
    }
    // Active columns are 1..4,6..8,10 or 0,1,3..6,9,10.
    const uint32_t owner = finish_workers ? col - (col > 2) - (col > 7) - (col > 8) : col - 1 - (col > 5) - (col > 9);
    constexpr uint32_t width = 7;
    const uint32_t first = owner * width;
    if (!split_input && writer_reads_input(first, pair) != Writer) {
        return;
    }
    constexpr uint32_t line = moe_block_tiles::kBf16TileBytes / tt::constants::TILE_HEIGHT;
    // Source 0 in sources_of is y_own. Its address is refreshed on a cache hit.
    const uint32_t input = get_common_arg_val<uint32_t>(moe_block_args::kCommonIndex + 6);
    const auto rows = TensorAccessor(TensorAccessorArgs<0>(), input, latent_tiles * line);
    // The reader owns CB_OWN_ROWS. The first slot is empty at launch.
    const uint32_t dest = get_write_ptr(CB_OWN_ROWS);
    const uint32_t offset = (first + (lower ? k_half_tiles : 0)) * line;
    const uint32_t begin = split_input && Writer ? input_reader_rows(first) : 0;
    const uint32_t end = split_input && !Writer ? input_reader_rows(first) : tt::constants::TILE_HEIGHT;
    for (uint32_t j = begin; j < end; ++j) {
        const uint32_t i = split_input ? input_row(j, pair, first) : (j + (Writer ? col : x + pair)) % 32;
        noc_async_read(rows.get_noc_addr(32 * pair + i, offset), dest + i * width * line, width * line);
    }
}

// Issue first-row reads before accessing table-backed runtime arguments.
// The existing local read barriers and the startup gate still precede
// publication. Pair zero retains IDs 1 and 2 for the two input rows.
template <bool Writer>
FORCE_INLINE void load_engine_args() {
    if constexpr (!launch_input) {
        moe_block_args::load();
    } else {
        moe_block_args::load_with_work<3>([]() {
            noc_async_read_set_trid(1);
            start_input<Writer>();
        });
    }
}
