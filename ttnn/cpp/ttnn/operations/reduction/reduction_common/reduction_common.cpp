// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduction_common.hpp"

#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"

namespace reduction_common {

ttnn::Tensor perform_transpose(
    const ttnn::Tensor& input_tensor, const bool is_dim_last_idx, const int8_t dim1, const int8_t dim2) {
    return is_dim_last_idx ? input_tensor : ttnn::transpose(input_tensor, dim1, dim2, input_tensor.memory_config());
}

ttnn::Tensor transform_to_4d_tensor(const ttnn::Tensor& input_tensor, const bool is_rank_le_4d) {
    return is_rank_le_4d ? ttnn::operations::core::unsqueeze_to_4D(input_tensor)
                         : ttnn::operations::data_movement::squeeze_from_ND_to_4D(input_tensor);
}

ttsl::SmallVector<int> generate_reduce_dim(
    const ttnn::Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg) {
    const auto& input_shape = input_tensor_arg.logical_shape();
    auto rank = input_shape.rank();
    ttsl::SmallVector<int> dim{};
    if (dim_arg.has_value()) {
        if (std::holds_alternative<int>(dim_arg.value())) {
            auto dim_as_int = std::get<int>(dim_arg.value());
            dim = ttsl::SmallVector<int>({dim_as_int});
        } else if (std::holds_alternative<int64_t>(dim_arg.value())) {
            auto dim_as_int64 = std::get<int64_t>(dim_arg.value());
            TT_FATAL(
                dim_as_int64 >= std::numeric_limits<int>::lowest() && dim_as_int64 <= std::numeric_limits<int>::max(),
                "Dimension must be in the range [{}, {}]",
                std::numeric_limits<int>::lowest(),
                std::numeric_limits<int>::max());
            dim = ttsl::SmallVector<int>({static_cast<int>(dim_as_int64)});
        } else {
            dim = std::get<ttsl::SmallVector<int>>(dim_arg.value());
        }
    }
    if (dim.empty()) {
        dim = ttsl::SmallVector<int>(rank);
        for (int i = 0; i < rank; i++) {
            dim[i] = i;
        }
        // It's already sorted and all are non-negative.
        return dim;
    }

    for (int i = 0; i < dim.size(); i++) {
        int& dim_i = dim[i];
        if (dim_i < 0) {
            dim_i += rank;
            if (rank == 0 && dim_i == -1) {
                // Special case for rank 0 tensor (scalar) with dim=-1.
                // While scalar technically has no dimensions, set dim to 0 because
                // that's the cleanest way to make ttnn compatible with PyTorch.
                dim_i = 0;
            }
        }
        TT_FATAL(
            (dim_i >= 0 && dim_i < rank) || (rank == 0 && dim_i == 0),
            "Unsupported dim {} at index {}. After possible adjustment, needs to be at least 0 and less than rank {}, "
            "or exactly 0 for a rank 0 tensor.",
            dim_i,
            i,
            rank);
    }

    std::sort(dim.begin(), dim.end());
    for (size_t i = 1; i < dim.size(); i++) {
        TT_FATAL(
            dim[i] != dim[i - 1],
            "reduce dim list contains a duplicate axis after sorting (indices {} and {}, value {})",
            i - 1,
            i,
            dim[i]);
    }
    return dim;
}

namespace {

// Whether the data of an N/C reduction's `output` goes past the input's in H or W and takes up the input's padding
// there, which then counts as data. Padding in the output's outer dims makes no difference.
bool output_data_covers_hw_padding(const ttnn::Tensor& output, const ttnn::Tensor& input) {
    const auto& padded = input.padded_shape();
    const auto& logical = input.logical_shape();
    const auto& output_padded = output.padded_shape();
    const auto& output_logical = output.logical_shape();
    if (logical.rank() < 2 || output_logical.rank() < 2) {
        return false;
    }
    const auto& tile = input.tensor_spec().tile();
    return (output_logical[-1] > logical[-1] || output_logical[-2] > logical[-2]) && output_padded[-1] == padded[-1] &&
           output_padded[-2] == padded[-2] && output_padded[-1] - output_logical[-1] < tile.get_width() &&
           output_padded[-2] - output_logical[-2] < tile.get_height();
}

}  // namespace

std::optional<ttnn::Tensor> rebuild_nc_reduction_input(
    const ttnn::Tensor& input,
    const ttnn::Tensor* output,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    namespace dm = ttnn::operations::data_movement;
    if (!dm::has_non_default_tile_padding(input)) {
        return std::nullopt;
    }
    if (output == nullptr || !output_data_covers_hw_padding(*output, input)) {
        return dm::with_default_tile_padding(input, sub_core_grids);
    }
    // The output's own data covers the padded H and W, so the input's does too: view the padding as data, or a fill of
    // the last tile's padding would use the logical shape's tile grid. Padding in an outer dim is still not data.
    const auto& padded = input.padded_shape();
    ttnn::Shape target = input.logical_shape();
    target[-1] = padded[-1];
    target[-2] = padded[-2];
    // The view comes first, so that removing the outer padding keeps the values of the H and W padding.
    return dm::with_default_tile_padding(ttnn::experimental::view(input, target, padded), sub_core_grids);
}

}  // namespace reduction_common
