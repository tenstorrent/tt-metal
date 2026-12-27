// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduction_common.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"

#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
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

// Whether `output` of an N/C reduction is shaped like the whole padding tiles of `input` in H or W.
bool spans_padded_hw(const ttnn::Tensor& output, const ttnn::Tensor& input) {
    const auto& padded = input.padded_shape();
    const auto& logical = input.logical_shape();
    const auto& output_padded = output.padded_shape();
    if (logical.rank() < 2 || output_padded.rank() < 2) {
        return false;
    }
    const auto& tile = input.tensor_spec().tile();
    const bool has_padding_tiles =
        padded[-1] - logical[-1] >= tile.get_width() || padded[-2] - logical[-2] >= tile.get_height();
    return has_padding_tiles && output_padded[-1] == padded[-1] && output_padded[-2] == padded[-2];
}

// Appends whole zero tiles to a TILE tensor with the default padding until its padded shape is `padded_shape`. Tiles
// are copied as they are, so every value keeps its bits in every dtype.
ttnn::Tensor with_whole_padding_tiles(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& padded_shape,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    const auto& current = tensor.padded_shape();
    if (current == padded_shape) {
        return tensor;
    }
    TT_FATAL(
        current.rank() == padded_shape.rank(), "Cannot pad shape {} to {}: the ranks differ", current, padded_shape);
    ttsl::SmallVector<std::array<uint32_t, 2>> padding;
    for (size_t i = 0; i < current.rank(); ++i) {
        TT_FATAL(padded_shape[i] >= current[i], "Cannot pad shape {} to the smaller {}", current, padded_shape);
        padding.push_back({0, padded_shape[i] - current[i]});
    }
    // Viewed with its padding as data, the tensor is tile aligned and pad only moves tiles.
    const auto padded = ttnn::pad(
        ttnn::experimental::view(tensor, current, current),
        padding,
        0.0f,
        /*use_multicore=*/true,
        /*memory_config_arg=*/std::nullopt,
        sub_core_grids);
    return ttnn::experimental::view(padded, tensor.logical_shape(), padded_shape);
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
    // An output that has the padding tiles as padding too takes the result through a temporary instead.
    if (output == nullptr || dm::has_non_default_tile_padding(*output) || !spans_padded_hw(*output, input)) {
        return dm::with_default_tile_padding(input, sub_core_grids);
    }
    // The output's own data covers the padded H and W, so the input's does too: view the padding as data, or a fill of
    // the last tile's padding would use the logical shape's tile grid. Padding in an outer dim is still not data.
    const auto& padded = input.padded_shape();
    ttnn::Shape target = input.logical_shape();
    target[-1] = padded[-1];
    target[-2] = padded[-2];
    const auto planes =
        target == padded
            ? input
            : with_whole_padding_tiles(dm::with_default_tile_padding(input, sub_core_grids), target, sub_core_grids);
    return ttnn::experimental::view(planes, target, target);
}

ttnn::Tensor allocate_with_default_padding(const ttnn::Tensor& output) {
    return ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            output.logical_shape(),
            tt::tt_metal::TensorLayout(output.dtype(), output.tensor_spec().page_config(), output.memory_config())),
        output.device(),
        output.tensor_topology());
}

void copy_into_padded_output(const ttnn::Tensor& result, const ttnn::Tensor& output) {
    ttnn::copy(with_whole_padding_tiles(result, output.padded_shape(), std::nullopt), output);
}

}  // namespace reduction_common
