// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "squeeze.hpp"
#include <tt_stl/small_vector.hpp>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

ttnn::Tensor squeeze(const ttnn::Tensor& input_tensor, const ttsl::SmallVector<int>& dim) {
    const auto& original_logical_shape = input_tensor.logical_shape();
    const auto& padded_shape = input_tensor.padded_shape();
    auto input_tensor_rank = original_logical_shape.rank();

    ttsl::SmallVector<uint32_t> new_logical_shape(original_logical_shape.cbegin(), original_logical_shape.cend());
    ttsl::SmallVector<uint32_t> new_padded_shape(padded_shape.cbegin(), padded_shape.cend());

    // Explicitly copy dim to avoid modifying the input
    auto dims = dim;

    // handle negative dimensions
    for (int& dim : dims) {
        if (dim < 0) {
            dim += input_tensor_rank;
        }
    }
    // Sort the dimensions in descending order to avoid issues with modifying new_shape in loop
    std::sort(dims.rbegin(), dims.rend());

    bool removes_last_two_dim = false;

    // Special ugly case for 0-ranked input
    if (input_tensor_rank == 0) [[unlikely]] {
        if (dims.empty() || (dims.size() == 1 && (dims[0] == 0 || dims[0] == -1))) {
            return input_tensor;
        }
        TT_THROW("Dimension out of range (expected to be of [-1, 0], but got {})", dims[0]);
    }

    for (size_t i = 0; i < dims.size(); ++i) {
        const auto dim = dims[i];
        // Check duplicate dimensions
        if (i > 0) {
            TT_FATAL(dim != dims[i - 1], "dim {} appears multiple times in the list of dims", dim);
        }
        TT_FATAL(
            (dim >= 0) && (dim < input_tensor_rank),
            "Dimension out of range (expected to be in range of [{},{}], but got {})",
            -static_cast<std::ptrdiff_t>(input_tensor_rank),
            input_tensor_rank - 1,
            dim);

        // If original dimension was not of size 1, include all dimensions
        if (original_logical_shape[dim] != 1) {
            continue;
        }

        removes_last_two_dim |= dim + 2 >= static_cast<int>(input_tensor_rank);
        new_logical_shape.erase(new_logical_shape.begin() + dim);
        new_padded_shape.erase(new_padded_shape.begin() + dim);
    }

    // Note: don't have to check padded too
    if (new_logical_shape == original_logical_shape) {
        return input_tensor;
    }

    // A host TILE buffer is stored in tile order, so removing one of the last two dims can move values to other tiles.
    // Passing a padded shape always views the buffer; without one, reshape re-tiles when a view would reorder values.
    if (removes_last_two_dim && input_tensor.layout() == ttnn::TILE_LAYOUT && !is_device_tensor(input_tensor)) {
        return ttnn::reshape(input_tensor, ttnn::Shape(std::move(new_logical_shape)));
    }

    return ttnn::reshape(
        input_tensor, ttnn::Shape(std::move(new_logical_shape)), ttnn::Shape(std::move(new_padded_shape)));
}

ttnn::Tensor squeeze(const ttnn::Tensor& input_tensor, int dim) {
    ttsl::SmallVector<int> dims{dim};
    return squeeze(input_tensor, dims);
}

ttnn::Tensor squeeze(const ttnn::Tensor& input_tensor) {
    auto input_tensor_rank = input_tensor.logical_shape().rank();
    ttsl::SmallVector<int> dims(input_tensor_rank);
    std::iota(dims.begin(), dims.end(), 0);
    return squeeze(input_tensor, dims);
}

}  // namespace ttnn
