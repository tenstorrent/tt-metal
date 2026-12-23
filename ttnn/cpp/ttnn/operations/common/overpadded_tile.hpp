// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::device_operation::detail {

// A TILE tensor is normally stored in the logical shape with its two innermost dimensions rounded up to whole tiles.
// Some interleaved tensors carry a whole extra tile of padding (for example logical height 32 padded to 64). An op that
// sizes its output from the logical shape but counts its work from the padded shape then returns wrong values or writes
// past its output, so each such op rejects the input instead. Sharded tensors are exempt: shard alignment pads rows
// legitimately.
inline void validate_no_overpadded_tile_input(const Tensor& input_tensor, std::string_view operation_name) {
    if (input_tensor.layout() != Layout::TILE || input_tensor.is_sharded()) {
        return;
    }
    const auto logical_shape = input_tensor.logical_shape();
    const auto padded_shape = input_tensor.padded_shape();
    const int padded_rank = static_cast<int>(padded_shape.rank());
    const auto tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
    for (int offset = 1; offset <= padded_rank; ++offset) {
        const int logical_dim = static_cast<int>(logical_shape.rank()) - offset;
        const int dim = padded_rank - offset;
        const auto logical_extent = logical_dim >= 0 ? logical_shape[logical_dim] : 1U;
        const auto required_extent =
            offset <= 2 ? tt::round_up(logical_extent, tile_shape[2 - offset]) : logical_extent;
        TT_FATAL(
            padded_shape[dim] <= required_extent,
            "Input tensor to {} has logical dimension {} of {} padded to {}, past the {} needed for whole tiles. "
            "Ops that size their output from the logical shape must not be given extra tile padding.",
            operation_name,
            dim,
            logical_extent,
            padded_shape[dim],
            required_extent);
    }
}

}  // namespace ttnn::device_operation::detail
