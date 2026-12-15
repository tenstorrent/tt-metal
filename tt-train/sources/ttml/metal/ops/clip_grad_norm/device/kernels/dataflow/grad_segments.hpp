// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/clip_grad_norm_layout.hpp"

namespace clip_layout = ttml::metal::ops::clip_grad_norm;

// Device side of the gradient split (see ../../clip_grad_norm_common.hpp): one gradient's tiles in this core's range.
struct SegmentArgs {
    uint32_t address;
    uint32_t first_tile;
    uint32_t num_tiles;
    uint32_t tiles_per_row;
    uint32_t rows_per_slice;
    uint32_t valid_rows;  // rows of data in the last tile row of each 2D slice (32: no padding)
    uint32_t valid_cols;  // columns of data in the last tile column
};

// Reads the segment whose words start at runtime arg `arg`, and moves `arg` past it.
inline SegmentArgs read_segment_args(uint32_t& arg) {
    SegmentArgs segment{};
    segment.address = get_arg_val<uint32_t>(arg + clip_layout::kSegAddress);
    segment.first_tile = get_arg_val<uint32_t>(arg + clip_layout::kSegFirstTile);
    segment.num_tiles = get_arg_val<uint32_t>(arg + clip_layout::kSegNumTiles);
    segment.tiles_per_row = get_arg_val<uint32_t>(arg + clip_layout::kSegTilesPerRow);
    segment.rows_per_slice = get_arg_val<uint32_t>(arg + clip_layout::kSegRowsPerSlice);
    const uint32_t valid = get_arg_val<uint32_t>(arg + clip_layout::kSegValidRowsCols);
    segment.valid_rows = clip_layout::valid_rows_of(valid);
    segment.valid_cols = clip_layout::valid_cols_of(valid);
    arg += clip_layout::kSegmentWords;
    return segment;
}

// Where a walk over a segment's tiles is inside its gradient, so the tiles in the last tile row or column of a 2D
// slice can be told apart: they are the only ones that can hold padding.
class TilePosition {
public:
    explicit TilePosition(const SegmentArgs& segment) :
        segment_(segment),
        col_(segment.first_tile % segment.tiles_per_row),
        row_((segment.first_tile / segment.tiles_per_row) % segment.rows_per_slice) {
    }

    uint32_t rows() const {
        return row_ + 1U == segment_.rows_per_slice ? segment_.valid_rows : tt::constants::TILE_HEIGHT;
    }
    uint32_t cols() const {
        return col_ + 1U == segment_.tiles_per_row ? segment_.valid_cols : tt::constants::TILE_WIDTH;
    }
    bool padded() const {
        return rows() < tt::constants::TILE_HEIGHT || cols() < tt::constants::TILE_WIDTH;
    }

    void advance() {
        if (++col_ == segment_.tiles_per_row) {
            col_ = 0U;
            if (++row_ == segment_.rows_per_slice) {
                row_ = 0U;
            }
        }
    }

private:
    const SegmentArgs& segment_;
    uint32_t col_;
    uint32_t row_;
};

// Calls fn(accessor, tile, position) for every tile of the segments whose count is runtime arg `arg`, in order, with
// `accessor` addressing the tile's gradient. Moves `arg` past the segments.
template <typename AccessorArgs, typename Fn>
inline void for_each_segment_tile(uint32_t& arg, const AccessorArgs& accessor_args, uint32_t tile_bytes, Fn&& fn) {
    const uint32_t num_segments = get_arg_val<uint32_t>(arg++);
    for (uint32_t s = 0; s < num_segments; ++s) {
        const SegmentArgs segment = read_segment_args(arg);
        const auto accessor = TensorAccessor(accessor_args, segment.address, tile_bytes);
        TilePosition position(segment);
        const uint32_t end = segment.first_tile + segment.num_tiles;
        for (uint32_t tile = segment.first_tile; tile < end; ++tile, position.advance()) {
            fn(accessor, tile, position);
        }
    }
}

// Streams this core's gradient tiles (the segments at runtime arg `arg`) into cb, kBlockTiles per NoC barrier, and
// pushes them a block at a time; only the last block may be short. Blocks run across gradients. With ZeroPadding, the
// padding of partial tiles is zeroed in L1 before their block is pushed, so compute sees only valid elements.
template <bool ZeroPadding, typename AccessorArgs>
inline void read_grad_blocks(uint32_t& arg, uint32_t cb, const AccessorArgs& accessor_args) {
    struct PaddedTile {
        uint32_t slot;
        uint32_t rows;
        uint32_t cols;
    };
    const Noc noc;
    PaddedTile padded[clip_layout::kBlockTiles];
    uint32_t num_padded = 0U;
    uint32_t slot = 0U;
    const uint32_t tile_bytes = get_tile_size(cb);
    cb_reserve_back(cb, clip_layout::kBlockTiles);
    uint32_t block_addr = get_write_ptr(cb);

    auto push_block = [&]() {
        noc_async_read_barrier();
        if constexpr (ZeroPadding) {
            if (num_padded > 0U) {
                for (uint32_t i = 0; i < num_padded; ++i) {
                    zero_tile_padding(noc, cb, padded[i].slot, padded[i].rows, padded[i].cols);
                }
                noc.write_zeros_l1_barrier();
                num_padded = 0U;
            }
        }
        cb_push_back(cb, slot);
        slot = 0U;
    };

    for_each_segment_tile(
        arg, accessor_args, tile_bytes, [&](const auto& grad, uint32_t tile, const TilePosition& pos) {
            noc_async_read_page(tile, grad, block_addr + slot * tile_bytes);
            if constexpr (ZeroPadding) {
                if (pos.padded()) {
                    padded[num_padded++] = {slot, pos.rows(), pos.cols()};
                }
            }
            if (++slot == clip_layout::kBlockTiles) {
                push_block();
                cb_reserve_back(cb, clip_layout::kBlockTiles);
                block_addr = get_write_ptr(cb);
            }
        });
    if (slot > 0U) {
        push_block();
    }
}

// Waits for clip_grads' compute to publish the clip coefficient in cb_coef, and tells whether it is exactly 1, in
// which case nothing is scaled and the reader and writer skip the scale pass with it.
inline bool coefficient_is_one(uint32_t cb_coef) {
    cb_wait_front(cb_coef, onetile);
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_coef)) == clip_layout::kNoClipCoefBits;
}
