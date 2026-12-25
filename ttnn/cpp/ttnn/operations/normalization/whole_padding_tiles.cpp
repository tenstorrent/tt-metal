// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "whole_padding_tiles.hpp"

#include <algorithm>
#include <limits>
#include <optional>

#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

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
    const auto& shape = operand.logical_shape();
    // An unallocated operand goes to the caller's validation unchanged, which rejects it.
    if (input.padded_shape() == input_arg.padded_shape() || operand.storage_type() != StorageType::DEVICE ||
        !operand.is_allocated() || shape.rank() < 1) {
        return operand;
    }
    const auto width = static_cast<int32_t>(input.padded_shape()[-1]);
    if (operand.layout() == tt::tt_metal::Layout::TILE) {
        if (shape.rank() == 1) {
            const Tensor row =
                operand_on_input_grid(ttnn::reshape(operand, ttnn::Shape({1, shape[0]})), input_arg, input);
            return ttnn::reshape(row, ttnn::Shape({row.logical_shape()[-1]}));
        }
        Tensor trimmed = operand;
        if (static_cast<int32_t>(shape[-1]) > width) {
            ttsl::SmallVector<int32_t> begins(shape.rank(), 0), ends(shape.cbegin(), shape.cend()),
                steps(shape.rank(), 1);
            ends.back() = width;
            trimmed = ttnn::slice(operand, begins, ends, steps);
        }
        return on_default_tile_grid(trimmed);
    }
    // A row-major operand is read as a sequence of 32-wide pages, one per 32 input columns, whatever its leading
    // dims; the pages past the input's new padded width are dropped and the rank is kept.
    if (operand.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
        operand.padded_shape()[-1] == tt::constants::TILE_WIDTH) {
        const auto pages = static_cast<int32_t>(operand.physical_volume() / tt::constants::TILE_WIDTH);
        const int32_t kept = width / static_cast<int32_t>(tt::constants::TILE_WIDTH);
        if (pages > kept) {
            // A view of the physical pages: a row padded past its logical width still fills its 32-wide page.
            const ttnn::Shape page_shape({static_cast<uint32_t>(pages), tt::constants::TILE_WIDTH});
            const auto page_rows = operand.reshape(page_shape, page_shape);
            const auto trimmed = ttnn::slice(
                page_rows,
                ttsl::SmallVector<int32_t>{0, 0},
                ttsl::SmallVector<int32_t>{kept, static_cast<int32_t>(tt::constants::TILE_WIDTH)},
                ttsl::SmallVector<int32_t>{1, 1});
            ttsl::SmallVector<uint32_t> dims(std::max<size_t>(shape.rank(), 2), 1);
            dims[dims.size() - 2] = static_cast<uint32_t>(kept);
            dims.back() = tt::constants::TILE_WIDTH;
            return ttnn::reshape(trimmed, ttnn::Shape(dims));
        }
    }
    return operand;
}

Tensor same_shape_operand_on_input_grid(const Tensor& operand, const Tensor& input_arg, const Tensor& input) {
    if (input.padded_shape() == input_arg.padded_shape()) {
        return operand;
    }
    return on_default_tile_grid(operand);
}

Tensor mask_on_input_grid(const Tensor& mask, const Tensor& input_arg, const Tensor& input) {
    if (input.padded_shape() == input_arg.padded_shape() || mask.storage_type() != StorageType::DEVICE ||
        !mask.is_allocated() || mask.is_sharded() || mask.logical_shape().rank() < 2) {
        return mask;
    }
    const auto width = static_cast<int32_t>(input.padded_shape()[-1]);
    const auto& input_padded = input.padded_shape();
    // The rebuilt input's padded extent of a mask's leading dim i, aligned from the last dim; none past its rank.
    const auto input_extent = [&](size_t i, size_t mask_rank) -> std::optional<uint32_t> {
        if (i + input_padded.rank() < mask_rank) {
            return std::nullopt;
        }
        return input_padded[i + input_padded.rank() - mask_rank];
    };
    if (mask.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        const auto& shape = mask.logical_shape();
        ttsl::SmallVector<int32_t> begins(shape.rank(), 0), ends(shape.cbegin(), shape.cend()), steps(shape.rank(), 1);
        ends.back() = std::min(ends.back(), width);
        for (size_t i = 0; i + 2 < shape.rank(); ++i) {
            if (const auto extent = input_extent(i, shape.rank())) {
                ends[i] = std::min(ends[i], static_cast<int32_t>(*extent));
            }
        }
        Tensor trimmed =
            std::equal(ends.begin(), ends.end(), shape.cbegin()) ? mask : ttnn::slice(mask, begins, ends, steps);
        // Padded batches past the rebuilt input's batch extent are dropped with a view of the first pages.
        if (const auto extent = input_extent(0, shape.rank()); shape.rank() > 2 && extent &&
                                                               trimmed.padded_shape()[0] > *extent &&
                                                               trimmed.logical_shape()[0] <= *extent) {
            auto capped = trimmed.padded_shape();
            capped[0] = *extent;
            trimmed = trimmed.reshape(trimmed.logical_shape(), capped);
        }
        // Softmax tilizes a row-major mask to its padded width with -inf past its logical width. A mask padded past
        // its logical width is tilized here to the rebuilt input's width instead, with the same fill. The slice above
        // drops the padding, so it is read from the mask as given.
        const auto& trimmed_logical = trimmed.logical_shape();
        const auto& trimmed_padded = trimmed.padded_shape();
        if (mask.padded_shape()[-1] != shape[-1] && static_cast<int32_t>(trimmed_padded[-1]) != width &&
            static_cast<int32_t>(trimmed_logical[-1]) <= width) {
            auto target = trimmed_padded;
            target[-1] = width;
            target[-2] = tt::round_up(trimmed_padded[-2], trimmed.tensor_spec().tile().get_height());
            return ttnn::tilize_with_val_padding(
                trimmed, target, -std::numeric_limits<float>::infinity(), trimmed.memory_config());
        }
        return trimmed;
    }
    if (mask.layout() != tt::tt_metal::Layout::TILE) {
        return mask;
    }
    // The mask's padding still masks the input: its padded columns apply to the input's columns, the padded rows of
    // its last tile row to the input's rows (a causal mask uses every row), and its padded leading dims to the input's
    // batches. They are exposed (a view, no copy) and keep their values; only what lies past the rebuilt input's padded
    // shape is dropped, logical batches included.
    const auto& mask_padded = mask.padded_shape();
    const size_t rank = mask_padded.rank();
    auto exposed_shape = mask.logical_shape();
    exposed_shape[-1] = mask_padded[-1];
    exposed_shape[-2] =
        std::min(mask_padded[-2], tt::round_up(exposed_shape[-2], mask.tensor_spec().tile().get_height()));
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (const auto extent = input_extent(i, rank)) {
            exposed_shape[i] = std::min(mask_padded[i], *extent);
        }
    }
    Tensor exposed = mask.reshape(exposed_shape, mask_padded);
    if (static_cast<int32_t>(exposed_shape[-1]) > width) {
        ttsl::SmallVector<int32_t> begins(rank, 0), ends(exposed_shape.cbegin(), exposed_shape.cend()), steps(rank, 1);
        ends.back() = width;
        exposed = ttnn::slice(exposed, begins, ends, steps);
    }
    return on_default_tile_grid(exposed);
}

}  // namespace ttnn::operations::normalization::detail
