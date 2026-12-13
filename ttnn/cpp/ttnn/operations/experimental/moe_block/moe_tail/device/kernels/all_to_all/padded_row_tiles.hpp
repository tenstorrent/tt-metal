// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Workers and ports use the same live tile mask. Workers zero skipped output tiles locally.
// The first five padding arguments match moe_head's padded_rows.hpp. The last two give
// the worker's first row within the SP shard and its stride between row blocks.
#pragma once

#include <cstdint>
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/config.hpp"

// CB_PADDING_SCRATCH has separate metadata slots for reader and writer. Workers also
// keep a zero tile here. CB_LIVE_ROW_TILES carries the mask to compute independently.
constexpr uint32_t PADDING_SCRATCH_WRITER_OFFSET = 256;
constexpr uint32_t PADDING_SCRATCH_ZERO_TILE_OFFSET = 512;

template <bool skip_padding>
FORCE_INLINE bool row_tile_is_live(uint64_t live_mask, uint32_t row_tile) {
    if constexpr (skip_padding) {
        return (live_mask >> row_tile) & 1;
    } else {
        return true;
    }
}

#ifndef COMPILE_FOR_TRISC
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

FORCE_INLINE PaddedRows read_padded_rows(uint32_t padding_args, uint32_t l1_address) {
    return fetch_padded_rows(
        read_padded_forward_args(moe_block_args::arg_pointer(padding_args)), padded_metadata_slot(l1_address));
}

FORCE_INLINE uint32_t first_owned_row(uint32_t padding_args, uint32_t block) {
    return moe_block_args::arg(padding_args + 5) + block * moe_block_args::arg(padding_args + 6);
}

// The host limits each mask to 64 tile rows. A partially live tile counts as live.
FORCE_INLINE uint64_t live_row_tile_mask(const PaddedRows& rows, uint32_t first_row, uint32_t row_tiles) {
    uint64_t mask = 0;
    for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
        if (padded_tile_real(rows, first_row, row_tile)) {
            mask |= uint64_t(1) << row_tile;
        }
    }
    return mask;
}
#endif
