// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reshape_common.hpp"

#include <string>
#include <algorithm>

#include <tt_stl/assert.hpp>
#include <tt-metalium/utils/math.hpp>
#include "tt_stl/small_vector.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::data_movement::detail {

tt::tt_metal::Shape infer_dims_for_reshape(const ttnn::Tensor& tensor, ttsl::Span<const int32_t> shape) {
    int64_t old_volume = tensor.logical_volume();
    int64_t new_volume = 1;
    int64_t index_of_negative_1 = -1;
    bool has_zero = false;
    bool volume_overflows = false;
    for (auto index = 0; index < shape.size(); ++index) {
        if (shape[index] == -1) {
            if (index_of_negative_1 != -1) {
                std::string error_msg = "Shape cannot have more than 1 elements that is set to -1! Shape used: (";
                for (const auto& s : shape) {
                    error_msg += std::to_string(s) + ",";
                }
                error_msg += ")";
                TT_THROW("{}", error_msg);
            }
            index_of_negative_1 = index;
        } else {
            if (shape[index] == 0) {
                has_zero = true;
            }
            if (!volume_overflows && __builtin_mul_overflow(new_volume, shape[index], &new_volume)) {
                volume_overflows = true;
            }
        }
    }
    if (has_zero) {
        new_volume = 0;
    }
    TT_FATAL(
        has_zero || !volume_overflows, "Invalid arguments to reshape: the volume of the new shape overflows int64");
    if (has_zero && index_of_negative_1 != -1) {
        std::string error_msg = "cannot reshape tensor of 0 elements into shape (";
        for (const auto& s : shape) {
            error_msg += std::to_string(s) + ",";
        }
        error_msg += ") because the unspecified dimension size -1 can be any value and is ambiguous";
        TT_THROW("{}", error_msg);
    }

    ttsl::SmallVector<uint32_t> new_shape(shape.size());
    std::copy(shape.begin(), shape.end(), new_shape.begin());
    if (index_of_negative_1 == -1) {
        TT_FATAL(new_volume == old_volume, "Invalid arguments to reshape");
    } else {
        TT_FATAL(old_volume % new_volume == 0, "Invalid arguments to reshape");
        new_shape[index_of_negative_1] = old_volume / new_volume;
    }

    return tt::tt_metal::Shape(std::move(new_shape));
}

bool is_padded_past_next_tile(const ttnn::Tensor& tensor) {
    const auto& logical_shape = tensor.logical_shape();
    if (tensor.layout() != ttnn::TILE_LAYOUT || logical_shape.rank() < 2) {
        return false;
    }
    const auto& padded_shape = tensor.padded_shape();
    const auto& tile = tensor.tensor_spec().tile();
    return padded_shape[-2] != tt::round_up(logical_shape[-2], tile.get_height()) ||
           padded_shape[-1] != tt::round_up(logical_shape[-1], tile.get_width());
}

}  // namespace ttnn::operations::data_movement::detail
