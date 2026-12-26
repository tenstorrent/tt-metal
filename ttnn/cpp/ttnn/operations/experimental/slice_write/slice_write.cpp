// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write.hpp"
#include "device/slice_write_device_operation.hpp"
#include <tt_stl/assert.hpp>
#include "tt-metalium/data_formats/tile_constants.hpp"
#include <tt-logger/tt-logger.hpp>
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/unsqueeze/unsqueeze.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::experimental {

ttnn::Tensor slice_write(
    const ttnn::Tensor& input_tensor,
    ttnn::Tensor& output_tensor,
    const ttsl::SmallVector<uint32_t>& begins,
    const ttsl::SmallVector<uint32_t>& ends,
    const ttsl::SmallVector<uint32_t>& step) {
    const auto& logical_input_shape = input_tensor.logical_shape();
    const auto& padded_input_shape = input_tensor.padded_shape();
    const auto& padded_output_shape = output_tensor.padded_shape();

    bool no_step = std::all_of(step.begin(), step.end(), [](uint32_t s) { return s == 1; });

    const bool can_use_tiled_interleaved = [&]() {
        if (!no_step || input_tensor.is_sharded() || output_tensor.is_sharded()) {
            return false;
        }
        if (input_tensor.layout() != Layout::TILE || output_tensor.layout() != Layout::TILE) {
            return false;
        }
        const auto& input_tile = input_tensor.tensor_spec().tile();
        const auto& output_tile = output_tensor.tensor_spec().tile();
        if (input_tensor.dtype() != output_tensor.dtype() || input_tile != output_tile ||
            input_tile.get_transpose_within_face() != output_tile.get_transpose_within_face() ||
            input_tile.get_transpose_of_faces() != output_tile.get_transpose_of_faces()) {
            return false;
        }
        const size_t rank = begins.size();
        const auto& out_logical = output_tensor.logical_shape();
        if (rank < 2 || rank > ttnn::MAX_NUM_DIMENSIONS || ends.size() != rank || out_logical.rank() != rank ||
            padded_input_shape.rank() != rank) {
            return false;
        }
        const uint32_t tile_h = output_tile.get_height();
        const uint32_t tile_w = output_tile.get_width();
        if (begins[rank - 2] % tile_h != 0 || begins[rank - 1] % tile_w != 0) {
            return false;
        }
        // Only copy full tiles when trailing partial tiles cannot overwrite live elements past `ends`.
        const bool end_h_ok = (ends[rank - 2] % tile_h == 0) || (ends[rank - 2] == out_logical[rank - 2]);
        const bool end_w_ok = (ends[rank - 1] % tile_w == 0) || (ends[rank - 1] == out_logical[rank - 1]);
        if (!end_h_ok || !end_w_ok) {
            return false;
        }
        // Require input's padded shape to match the tiled slice extent so extra manual padding cannot
        // underflow tile strides or overwrite tiles past `ends`.
        for (size_t dim = 0; dim < rank; ++dim) {
            if (ends[dim] < begins[dim] || ends[dim] > out_logical[dim]) {
                return false;
            }
            const uint32_t slice_extent = ends[dim] - begins[dim];
            if (slice_extent == 0) {
                continue;
            }
            uint32_t expected_padded_extent = slice_extent;
            if (dim == rank - 2) {
                expected_padded_extent = tt::round_up(slice_extent, tile_h);
            } else if (dim == rank - 1) {
                expected_padded_extent = tt::round_up(slice_extent, tile_w);
            }
            if (padded_input_shape[dim] != expected_padded_extent) {
                return false;
            }
        }
        return true;
    }();

    bool rm_only_not_sharded = (input_tensor.layout() == Layout::TILE || output_tensor.layout() == Layout::TILE) &&
                               !can_use_tiled_interleaved &&
                               !(input_tensor.is_sharded() || (output_tensor.is_sharded() && !no_step));
    // Check the arguments before the layout fallback, so a rejected call never runs on the device.
    TT_FATAL(!output_tensor.is_sharded(), "Slice Write currently doesn't support sharded output tensors.");
    const auto& output_logical_shape = output_tensor.logical_shape();
    for (size_t i = 0; i < ends.size(); ++i) {
        TT_FATAL(ends[i] >= begins[i], "End {} must be greater than or equal to start {}", ends[i], begins[i]);
        TT_FATAL(step[i] > 0, "Step must be greater than 0, got {} in dim {}", step[i], i);
        if (!input_tensor.is_sharded() && !output_tensor.is_sharded() && i < output_logical_shape.rank()) {
            TT_FATAL(
                ends[i] <= output_logical_shape[i],
                "End {} must be less than or equal to output logical shape {} at dim {}",
                ends[i],
                output_logical_shape[i],
                i);
        }
    }

    ttnn::Tensor input = input_tensor;
    if (rm_only_not_sharded) {
        input = ttnn::to_layout(input_tensor, Layout::ROW_MAJOR);
    }

    const bool tiled = input.layout() == Layout::TILE;
    bool on_device = input.storage_type() == StorageType::DEVICE;

    ttsl::SmallVector<uint32_t> padded_ends = ends;
    if (tiled && ends.size() >= 2) {
        // Only pad the last two dimensions for tiled layout
        size_t rank = ends.size();
        const auto& tile = output_tensor.tensor_spec().tile();
        const uint32_t tile_h = tile.get_height();
        const uint32_t tile_w = tile.get_width();
        padded_ends[rank - 2] = std::max(tt::round_up(ends[rank - 2], tile_h), tile_h);
        padded_ends[rank - 1] = std::max(tt::round_up(ends[rank - 1], tile_w), tile_w);
    }
    ttsl::SmallVector<uint32_t> actual_shape_vec;
    ttsl::SmallVector<uint32_t> padded_shape_vec;
    actual_shape_vec.reserve(ends.size());
    padded_shape_vec.reserve(ends.size());

    bool empty = false;
    for (size_t i = 0; i < ends.size(); ++i) {
        uint32_t offset = step[i] - begins[i] - 1;
        uint32_t dim_size = (ends[i] + offset) / step[i];
        empty |= dim_size == 0;
        actual_shape_vec.push_back(dim_size);
        padded_shape_vec.push_back(std::max((padded_ends[i] + offset) / step[i], 1u));
    }
    ttnn::Shape actual_shape(actual_shape_vec);
    ttnn::Shape padded_shape(padded_shape_vec);

    if (empty) {
        log_debug(tt::LogOp, "Empty tensor slice, returning unchanged output tensor");
        return output_tensor;
    }

    // Sharding is only 2D.
    if (input.is_sharded() && logical_input_shape[0] == 1 && logical_input_shape[1] == 1) {
        auto shard_spec = input_tensor.shard_spec().value();

        auto input_cores = shard_spec.grid;

    } else {
        for (int i = 0; i < input.logical_shape().rank(); i++) {
            TT_FATAL(
                actual_shape[i] == input.logical_shape()[i],
                "Size of the slice being written {} should match the size of the input tensor {} at dim {}. Got {}, "
                "expected {} , {}",
                actual_shape[i],
                input.logical_shape()[i],
                i,
                actual_shape,
                input.logical_shape(),
                padded_shape);
        }
    }

    if (on_device) {
        const auto& memory_config = output_tensor.memory_config();

        // Check for in-place unpad optimization
        if (input.is_sharded() && input.memory_config() == memory_config && padded_input_shape.rank() > 1) {
            TT_FATAL(no_step, "Sharded tensor slice implementation does not support striding");
            bool in_place_unpad = true;
            for (int i = 0; i < 2; ++i) {
                in_place_unpad &= begins[i] == 0 && ends[i] == 1 && padded_output_shape[i] == 1;
            }
            in_place_unpad &=
                begins[2] == 0 && tt::div_up(ends[2], input.shard_spec().value().shape[0]) ==
                                      tt::div_up(padded_output_shape[2], input.shard_spec().value().shape[0]);
            in_place_unpad &= begins[3] == 0 && ends[3] == padded_output_shape[3];
            if (in_place_unpad) {
                log_debug(tt::LogOp, "In-place unpad optimization via copy");
                ttnn::copy(input_tensor, output_tensor);
                return output_tensor;
            }
        }
        log_debug(tt::LogOp, "Invoking SliceWriteDeviceOperation");

        // If the operation has stride and output is tiled, convert output to RM
        auto original_output_layout = output_tensor.layout();
        if (rm_only_not_sharded) {
            output_tensor = ttnn::to_layout(output_tensor, Layout::ROW_MAJOR);
        }
        (void)ttnn::prim::slice_write(
            input, output_tensor, ttnn::Shape(begins), ttnn::Shape(padded_ends), ttnn::Shape(step));
        if (rm_only_not_sharded) {
            output_tensor = ttnn::to_layout(output_tensor, original_output_layout);
        }
        return output_tensor;
    }

    TT_THROW("Expects Input on Device");
    return output_tensor;
}

}  // namespace ttnn::experimental
