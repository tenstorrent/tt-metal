// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "whole_padding_tiles.hpp"

#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::operations::normalization::detail {

Tensor on_default_tile_grid(const Tensor& tensor) {
    // An unallocated tensor goes to the caller's validation unchanged, which rejects it.
    if (tensor.layout() != tt::tt_metal::Layout::TILE || tensor.storage_type() != StorageType::DEVICE ||
        tensor.is_sharded() || !tensor.is_allocated()) {
        return tensor;
    }
    const auto default_padded_shape =
        tt::tt_metal::TensorSpec(
            tensor.logical_shape(),
            tt::tt_metal::TensorLayout(
                tensor.dtype(), tensor.tensor_spec().page_config(), tt::tt_metal::MemoryConfig{}))
            .padded_shape();
    if (tensor.padded_shape() == default_padded_shape) {
        return tensor;
    }
    return ttnn::reshape(tensor, tensor.logical_shape());
}

Tensor operand_on_input_grid(const Tensor& operand, const Tensor& input_arg, const Tensor& input) {
    if (input.padded_shape() == input_arg.padded_shape() || operand.storage_type() != StorageType::DEVICE ||
        operand.logical_shape().rank() < 2) {
        return operand;
    }
    const auto& shape = operand.logical_shape();
    const auto width = static_cast<int32_t>(input.padded_shape()[-1]);
    ttsl::SmallVector<int32_t> begins(shape.rank(), 0), ends(shape.cbegin(), shape.cend()), steps(shape.rank(), 1);
    Tensor trimmed = operand;
    if (operand.layout() == tt::tt_metal::Layout::TILE && static_cast<int32_t>(shape[-1]) > width) {
        ends.back() = width;
        trimmed = ttnn::slice(operand, begins, ends, steps);
    } else if (
        operand.layout() == tt::tt_metal::Layout::ROW_MAJOR && shape[-1] == tt::constants::TILE_WIDTH &&
        static_cast<int32_t>(shape[-2] * tt::constants::TILE_WIDTH) > width) {
        ends[ends.size() - 2] = width / static_cast<int32_t>(tt::constants::TILE_WIDTH);
        trimmed = ttnn::slice(operand, begins, ends, steps);
    }
    return on_default_tile_grid(trimmed);
}

Tensor same_shape_operand_on_input_grid(const Tensor& operand, const Tensor& input_arg, const Tensor& input) {
    if (input.padded_shape() == input_arg.padded_shape()) {
        return operand;
    }
    return on_default_tile_grid(operand);
}

Tensor mask_on_input_grid(const Tensor& mask, const Tensor& input_arg, const Tensor& input) {
    if (input.padded_shape() == input_arg.padded_shape() || mask.layout() != tt::tt_metal::Layout::TILE ||
        mask.storage_type() != StorageType::DEVICE || mask.is_sharded() || mask.logical_shape().rank() < 2) {
        return mask;
    }
    // The columns past the mask's logical width still mask the input's columns, so they are exposed (a view, no copy)
    // and keep their values; only the columns past the input's new padded width are dropped.
    auto exposed_shape = mask.logical_shape();
    exposed_shape[-1] = mask.padded_shape()[-1];
    Tensor exposed = mask.reshape(exposed_shape, mask.padded_shape());
    const auto width = static_cast<int32_t>(input.padded_shape()[-1]);
    if (static_cast<int32_t>(exposed_shape[-1]) > width) {
        ttsl::SmallVector<int32_t> begins(exposed_shape.rank(), 0), ends(exposed_shape.cbegin(), exposed_shape.cend()),
            steps(exposed_shape.rank(), 1);
        ends.back() = width;
        exposed = ttnn::slice(exposed, begins, ends, steps);
    }
    return on_default_tile_grid(exposed);
}

}  // namespace ttnn::operations::normalization::detail
