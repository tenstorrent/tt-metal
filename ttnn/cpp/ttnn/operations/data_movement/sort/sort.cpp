// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sort.hpp"
#include "device/sort_device_operation.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/reduction/reduction_common/reduction_common.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"

#include <bit>
#include <limits>
#include <numeric>

namespace ttnn::operations::data_movement {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

uint32_t next_power_of_two(uint32_t n) {
    if (n <= 1) {
        return 1;
    }

    // If n is already a power of two, return it
    if ((n & (n - 1)) == 0) {
        return n;
    }

    // Otherwise, compute the next power of two
    uint32_t power = 1;
    while (power < n) {
        power <<= 1;
    }
    return power;
}

// Pad sentinel outranks every real value; FLOAT32 uses a max-magnitude NaN, UINT16 uses 0/65535, else ±inf.
// A real value equal to it (uint16 0/65535, fp32 0x7FFFFFFF/0xFFFFFFFF) can still tie and leak on unstable SingleCore.
float sort_pad_value(DataType dtype, bool descending) {
    switch (dtype) {
        case DataType::UINT16: return descending ? 0.0f : 65535.0f;
        case DataType::FLOAT32:
            return descending ? std::bit_cast<float>(0xFFFFFFFFU) : std::bit_cast<float>(0x7FFFFFFFU);
        default: return descending ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }
}

// pre_sort_transform_tensor
//
// Prepares the input tensor for the sort device op:
//   1. Transpose so the sort dimension becomes the last dimension.
//   2. Reshape to 4D.
//   3. For TILE layout: fill implicit tile-row padding with the sort sentinel.
//      For ROW_MAJOR layout: pad the H dimension so that
//      combined_h (shape[0]*shape[1]*shape[2]) is a multiple of TILE_HEIGHT.
//   4. Pad the last dimension to the next power-of-two ≥ 2×TILE_WIDTH so the
//      bitonic-sort kernel receives a valid Wt.
Tensor pre_sort_transform_tensor(
    const Tensor& input_tensor,
    const int8_t dim,
    const bool is_dim_last_idx,
    const bool is_rank_le_4d,
    const bool descending) {
    if (input_tensor.logical_shape() == ttnn::Shape{1}) {
        return input_tensor;
    }

    const Tensor transposed_tensor = reduction_common::perform_transpose(input_tensor, is_dim_last_idx, dim, -1);
    const Tensor transformed_tensor = reduction_common::transform_to_4d_tensor(transposed_tensor, is_rank_le_4d);

    Tensor padded_tensor = transformed_tensor;
    const bool is_row_major = (transformed_tensor.layout() == Layout::ROW_MAJOR);

    const float pad_fill = sort_pad_value(input_tensor.dtype(), descending);

    if (!is_row_major) {
        // TILE layout: fill the implicit tile-row padding with the sentinel so the bitonic sort ignores it.
        padded_tensor = ttnn::fill_implicit_tile_padding(transformed_tensor, pad_fill);
    } else {
        // ROW_MAJOR: the kernel processes rows in groups of TILE_HEIGHT (32).
        // If combined_h (= shape[0]*shape[1]*shape[2]) is not a multiple of
        // TILE_HEIGHT, pad the H dimension so every group is complete.
        const auto lshape_4d = padded_tensor.logical_shape();
        const uint32_t combined_h = lshape_4d[0] * lshape_4d[1] * lshape_4d[2];
        if (combined_h % tt::constants::TILE_HEIGHT != 0) {
            // Compute the per-H alignment: smallest k such that nc*k is a
            // multiple of TILE_HEIGHT, i.e. k = TILE_HEIGHT / gcd(TILE_HEIGHT, nc).
            const uint32_t nc = lshape_4d[0] * lshape_4d[1];
            const uint32_t gcd_val = std::gcd(tt::constants::TILE_HEIGHT, nc);
            const uint32_t h_alignment = tt::constants::TILE_HEIGHT / gcd_val;
            const uint32_t new_h = (lshape_4d[2] + h_alignment - 1) / h_alignment * h_alignment;
            padded_tensor = ttnn::pad(
                padded_tensor,
                ttnn::Array4D({lshape_4d[0], lshape_4d[1], new_h, lshape_4d[3]}),
                ttnn::Array4D({0, 0, 0, 0}),
                pad_fill,
                /*use_multicore=*/true);
        }
    }

    // Pad the last dimension to the next power-of-two ≥ 2×TILE_WIDTH.
    // For TILE format use padded_shape (which includes implicit alignment);
    // for ROW_MAJOR use logical_shape (they are identical).
    const auto current_shape = is_row_major ? padded_tensor.logical_shape() : padded_tensor.padded_shape();
    const auto last_dim = current_shape[-1];
    auto padded_last_dim = next_power_of_two(last_dim);
    if ((padded_last_dim == last_dim) && (last_dim > tt::constants::TILE_WIDTH)) {
        return padded_tensor;
    }
    if (padded_last_dim == tt::constants::TILE_WIDTH) {
        padded_last_dim = tt::constants::TILE_WIDTH * 2;
    }

    const auto& padded_logical_shape = padded_tensor.logical_shape();
    return ttnn::pad(
        padded_tensor,
        ttnn::Array4D({padded_logical_shape[0], padded_logical_shape[1], padded_logical_shape[2], padded_last_dim}),
        ttnn::Array4D({0, 0, 0, 0}),
        pad_fill,
        /*use_multicore=*/true);
}

std::vector<Tensor> post_sort_transform_tensor(
    const Tensor& input_tensor,
    std::vector<Tensor>& result,
    const int8_t dim,
    const bool is_dim_last_idx,
    const Shape& original_lshape,
    const MemoryConfig& input_memory_config) {
    // Reverse the pre-sort transformations
    const auto& input_shape = input_tensor.logical_shape();
    const auto orig_rank = input_shape.rank();

    // Check if manual W-padding was applied (for the power-of-two Wt requirement).
    const auto output_logical_shape = result[0].logical_shape();

    const int8_t normalized_dim = dim < 0 ? orig_rank + dim : dim;
    if (output_logical_shape[-1] != original_lshape[normalized_dim]) {
        const ttsl::SmallVector<uint32_t> step = {1, 1, 1, 1};
        const ttsl::SmallVector<uint32_t> start_index = {0, 0, 0, 0};
        const ttsl::SmallVector<uint32_t> end_index = {
            output_logical_shape[-4],
            output_logical_shape[-3],
            output_logical_shape[-2],
            original_lshape[normalized_dim]};
        result[0] = ttnn::slice(result[0], start_index, end_index, step, input_memory_config);
        result[1] = ttnn::slice(result[1], start_index, end_index, step, input_memory_config);
    }

    // Slice H back if it was padded for ROW_MAJOR (combined_h was made a multiple of TILE_HEIGHT).
    // original_combined_h = total elements / sort-dim size, i.e. the product of all non-sort dims.
    {
        const auto cur_shape = result[0].logical_shape();
        const uint32_t result_combined_h = cur_shape[0] * cur_shape[1] * cur_shape[2];
        const uint32_t original_combined_h =
            static_cast<uint32_t>(original_lshape.volume()) / original_lshape[normalized_dim];
        if (result_combined_h != original_combined_h) {
            const uint32_t nc = cur_shape[0] * cur_shape[1];
            const uint32_t h_sliced = original_combined_h / nc;
            const ttsl::SmallVector<uint32_t> step = {1, 1, 1, 1};
            const ttsl::SmallVector<uint32_t> start_index = {0, 0, 0, 0};
            const ttsl::SmallVector<uint32_t> end_index = {cur_shape[0], cur_shape[1], h_sliced, cur_shape[3]};
            result[0] = ttnn::slice(result[0], start_index, end_index, step, input_memory_config);
            result[1] = ttnn::slice(result[1], start_index, end_index, step, input_memory_config);
        }
    }

    // Reshape back to original rank if needed
    if (orig_rank < 4 && orig_rank > 1) {
        result[0] = ttnn::squeeze_from_4D(result[0], orig_rank);
        result[1] = ttnn::squeeze_from_4D(result[1], orig_rank);
    } else if (orig_rank == 1) {
        const ttsl::SmallVector<uint32_t> result_shape(input_shape.cbegin(), input_shape.cend());
        result[0] = ttnn::reshape(result[0], ttnn::Shape{result_shape});
        result[1] = ttnn::reshape(result[1], ttnn::Shape{result_shape});
    } else if (orig_rank > 4) {
        // The 4D `result` tensor came from squeeze_from_ND_to_4D applied to the
        // *transposed* high-rank tensor (the sort dim was moved to the last
        // position by `perform_transpose`).  To invert correctly we must reshape
        // back to the transposed N-D shape — NOT the original — so that the
        // subsequent `transpose` swaps it back to the user's layout.
        //
        // Targeting the transposed shape keeps the last dim unchanged, which
        // triggers ttnn::reshape's `this_is_view` fast path (pure metadata via
        // ttnn::experimental::view) and entirely bypasses the device reshape
        // kernel.  This is essential for UINT16 indices, which the device
        // reshape kernel rejects, and avoids the cost of a dtype round-trip.
        ttsl::SmallVector<uint32_t> reshape_target(input_shape.cbegin(), input_shape.cend());
        if (!is_dim_last_idx) {
            const int normalized = dim < 0 ? orig_rank + dim : dim;
            std::swap(reshape_target[normalized], reshape_target[orig_rank - 1]);
        }
        result[0] = ttnn::reshape(result[0], ttnn::Shape{reshape_target});
        result[1] = ttnn::reshape(result[1], ttnn::Shape{reshape_target});
    }

    // Transpose back to original dimension order if needed
    if (!is_dim_last_idx) {
        result[0] = ttnn::transpose(result[0], dim, -1, input_tensor.memory_config());
        result[1] = ttnn::transpose(result[1], dim, -1, input_tensor.memory_config());
    }

    TT_FATAL(
        result[0].logical_shape() == original_lshape,
        "Output tensor transformation did not create correct output shape! Got: {}, expected: {}",
        result[0].logical_shape(),
        original_lshape);

    return result;
}

// Follows the preallocated-output rules in sort_device_operation.cpp, so the
// composite early exits enforce the same contract as the dispatched path.
void validate_preallocated_output_tensors(
    const std::optional<std::tuple<Tensor&, Tensor&>>& optional_output_tensors,
    const Shape& original_lshape,
    const DataType input_dtype,
    const uint32_t sort_dim_size) {
    if (!optional_output_tensors.has_value()) {
        return;
    }

    const auto& values = std::get<0>(*optional_output_tensors);
    const auto& indices = std::get<1>(*optional_output_tensors);

    TT_FATAL(ttnn::is_device_tensor(values), "Preallocated sort values tensor must be on device");
    TT_FATAL(ttnn::is_device_tensor(indices), "Preallocated sort indices tensor must be on device");

    TT_FATAL(
        values.logical_shape() == original_lshape,
        "Preallocated sort output tensors must match the input shape {}, got values shape {}",
        original_lshape,
        values.logical_shape());
    TT_FATAL(
        indices.logical_shape() == original_lshape,
        "Preallocated sort output tensors must match the input shape {}, got indices shape {}",
        original_lshape,
        indices.logical_shape());

    TT_FATAL(
        values.dtype() == input_dtype,
        "Preallocated sort values tensor dtype must match the input dtype {}, got {}",
        input_dtype,
        values.dtype());
    TT_FATAL(
        indices.dtype() == DataType::UINT16 || indices.dtype() == DataType::UINT32,
        "Preallocated sort indices tensor dtype must be UINT16 or UINT32, got {}",
        indices.dtype());
    if (input_dtype == DataType::FLOAT32 || input_dtype == DataType::UINT16) {
        TT_FATAL(
            indices.dtype() == DataType::UINT32,
            "Preallocated sort indices tensor dtype must be UINT32 when input dtype is FLOAT32 or UINT16, got {}",
            indices.dtype());
    }
    // UINT16 indices hold the positions 0 to 65535, so a longer sort dimension needs UINT32 indices.
    constexpr uint32_t max_uint16_sort_dim = std::numeric_limits<uint16_t>::max() + 1;
    TT_FATAL(
        indices.dtype() == DataType::UINT32 || sort_dim_size <= max_uint16_sort_dim,
        "Preallocated sort indices tensor dtype must be UINT32 when the sort dimension has more than {} elements, got "
        "{} for {} elements",
        max_uint16_sort_dim,
        indices.dtype(),
        sort_dim_size);
}

std::vector<Tensor> fill_preallocated_early_exit_outputs(
    const Tensor& input_tensor, std::optional<std::tuple<Tensor&, Tensor&>>& optional_output_tensors) {
    auto& values = std::get<0>(*optional_output_tensors);
    auto& indices = std::get<1>(*optional_output_tensors);
    // ttnn::copy requires matching layouts.
    const Tensor source =
        input_tensor.layout() == values.layout() ? input_tensor : ttnn::to_layout(input_tensor, values.layout());
    ttnn::copy(source, values);
    ttnn::zeros_like(input_tensor, indices.dtype(), indices.layout(), std::nullopt, indices.memory_config(), indices);
    return {values, indices};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

}  // namespace ttnn::operations::data_movement

namespace ttnn {

std::vector<Tensor> sort(
    const Tensor& input_tensor,
    const int8_t dim,
    const bool descending,
    const bool stable,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<std::tuple<Tensor&, Tensor&>> optional_output_tensors) {
    const ttnn::Shape& original_lshape = input_tensor.logical_shape();
    const auto rank = input_tensor.logical_shape().rank();

    // FLOAT32 and UINT16 inputs require UINT32 indices: both run with
    // fp32_dest_acc_en=true in the sort kernel (device-side validation enforces
    // this for the non-early-exit path; keep early exits consistent).
    const bool idx_is_uint32 = (input_tensor.dtype() == DataType::FLOAT32 || input_tensor.dtype() == DataType::UINT16);
    const DataType index_dtype = idx_is_uint32 ? DataType::UINT32 : DataType::UINT16;

    TT_FATAL(
        (dim >= -static_cast<int8_t>(rank) && dim < static_cast<int8_t>(rank)) ||
            (rank == 0 && (dim == 0 || dim == -1)),
        "Sort dim {} is out of range for rank-{} tensor",
        dim,
        rank);

    const uint32_t sort_dim_size =
        rank == 0 ? 1 : original_lshape[dim < 0 ? static_cast<int32_t>(rank) + dim : static_cast<int32_t>(dim)];
    operations::data_movement::CMAKE_UNIQUE_NAMESPACE::validate_preallocated_output_tensors(
        optional_output_tensors, original_lshape, input_tensor.dtype(), sort_dim_size);

    // Whole padding tiles past the logical shape would be sorted as data. An output that has some takes a copy: the
    // device op writes its pages in the order of the default tile grid.
    const auto needs_copy = [&](const Tensor& output) {
        return output.layout() == input_tensor.layout() &&
               operations::data_movement::has_non_default_tile_padding(output);
    };
    if (optional_output_tensors.has_value()) {
        auto& [values, indices] = *optional_output_tensors;
        const bool copy_values = needs_copy(values);
        const bool copy_indices = needs_copy(indices);
        if (copy_values || copy_indices) {
            Tensor new_values =
                copy_values ? operations::data_movement::allocate_with_default_padding(values) : Tensor();
            Tensor new_indices =
                copy_indices ? operations::data_movement::allocate_with_default_padding(indices) : Tensor();
            const auto results = sort(
                operations::data_movement::with_default_tile_padding(input_tensor),
                dim,
                descending,
                stable,
                memory_config,
                std::tuple<Tensor&, Tensor&>(copy_values ? new_values : values, copy_indices ? new_indices : indices));
            if (copy_values) {
                operations::data_movement::copy_into_padded_output(results[0], values);
            }
            if (copy_indices) {
                operations::data_movement::copy_into_padded_output(results[1], indices);
            }
            return {values, indices};
        }
    }
    if (operations::data_movement::has_non_default_tile_padding(input_tensor)) {
        return sort(
            operations::data_movement::with_default_tile_padding(input_tensor),
            dim,
            descending,
            stable,
            memory_config,
            optional_output_tensors);
    }

    // Check for early exit for scalar tensors
    if ((original_lshape == ttnn::Shape{}) || (original_lshape == ttnn::Shape{1})) {
        if (optional_output_tensors.has_value()) {
            return operations::data_movement::CMAKE_UNIQUE_NAMESPACE::fill_preallocated_early_exit_outputs(
                input_tensor, optional_output_tensors);
        }
        return {
            ttnn::clone(input_tensor, std::nullopt, memory_config, std::nullopt),
            ttnn::zeros_like(input_tensor, index_dtype, std::nullopt, std::nullopt, memory_config)};
    }

    const int32_t normalized_dim = dim < 0 ? static_cast<int32_t>(rank) + dim : dim;

    // Zero-size tensors: torch.sort returns empty values/indices of the input
    // shape, so early-exit with empty tensors here. The prim's validate rejects
    // empty tensors (its program factories cannot build zero-work programs) —
    // that TT_FATAL stays as the backstop for direct prim callers. Checked
    // after the dim-range validation above so an out-of-range dim still
    // raises, matching torch.
    if (original_lshape.volume() == 0) {
        // Zero volume: nothing to write into a preallocated pair.
        if (optional_output_tensors.has_value()) {
            return {std::get<0>(*optional_output_tensors), std::get<1>(*optional_output_tensors)};
        }
        return {
            ttnn::clone(input_tensor, std::nullopt, memory_config, std::nullopt),
            ttnn::zeros_like(input_tensor, index_dtype, std::nullopt, std::nullopt, memory_config)};
    }

    if (original_lshape[normalized_dim] == 1) {
        if (optional_output_tensors.has_value()) {
            return operations::data_movement::CMAKE_UNIQUE_NAMESPACE::fill_preallocated_early_exit_outputs(
                input_tensor, optional_output_tensors);
        }
        return {
            ttnn::clone(input_tensor, std::nullopt, memory_config, std::nullopt),
            ttnn::zeros_like(input_tensor, index_dtype, std::nullopt, std::nullopt, memory_config)};
    }

    const bool is_dim_last_idx = (dim == -1 || dim == rank - 1);
    const bool is_rank_le_4d = rank <= 4;

    namespace dm = operations::data_movement::CMAKE_UNIQUE_NAMESPACE;

    // Determine the user-requested output memory config.
    // Priority: preallocated out= tensors > explicit memory_config arg > input tensor.
    // When preallocated outputs have different memory configs, sort to the values config
    // and convert the index output separately afterwards.
    MemoryConfig sort_mem_cfg = memory_config.value_or(input_tensor.memory_config());
    std::optional<MemoryConfig> index_mem_cfg_override;
    if (optional_output_tensors.has_value()) {
        const auto& out0_mem = std::get<0>(*optional_output_tensors).memory_config();
        const auto& out1_mem = std::get<1>(*optional_output_tensors).memory_config();
        sort_mem_cfg = out0_mem;
        if (out0_mem != out1_mem) {
            index_mem_cfg_override = out1_mem;
        }
    }

    // Convert sharded inputs to DRAM before the pre-sort transforms.
    // ttnn::pad (called inside pre_sort_transform_tensor) does not support
    // sharded tensors and will hang or produce incorrect results if the input
    // is still sharded when it is called.  We capture the user-requested output
    // memory config in sort_mem_cfg above before doing this conversion so that
    // the output can be converted back to the sharded config after sorting.
    const Tensor transform_input = input_tensor.memory_config().is_sharded()
                                       ? ttnn::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG)
                                       : input_tensor;

    Tensor padded_input_tensor =
        dm::pre_sort_transform_tensor(transform_input, dim, is_dim_last_idx, is_rank_le_4d, descending);
    const MemoryConfig device_op_mem_cfg = sort_mem_cfg.is_sharded() ? ttnn::DRAM_MEMORY_CONFIG : sort_mem_cfg;
    // True when the sort dim was padded (for TILE, padded_shape includes the implicit tile padding).
    const bool is_padded = original_lshape[normalized_dim] != padded_input_tensor.padded_shape()[-1];

    // Canonicalize any preallocated output tensors.
    // Only pass them to the device op when their layout matches the padded input.
    // If there is a mismatch (e.g. TILE input with RM preallocated outputs), the
    // TILE program factory would write tile-formatted data into an RM buffer and
    // produce corrupt results.  In that case we sort to the device-default output
    // and convert the layout afterwards before rebinding the user's handles.
    std::vector<std::optional<Tensor>> output_tensors{std::nullopt, std::nullopt};
    bool preallocated_layout_mismatch = false;
    if (optional_output_tensors.has_value()) {
        const auto& out0 = std::get<0>(*optional_output_tensors);
        const auto& out1 = std::get<1>(*optional_output_tensors);
        const bool values_layout_match = (out0.layout() == padded_input_tensor.layout());
        const bool indices_layout_match = (out1.layout() == padded_input_tensor.layout());
        preallocated_layout_mismatch = !values_layout_match || !indices_layout_match;
        if (!preallocated_layout_mismatch) {
            const auto canonicalize_output = [&](const Tensor& t) {
                return dm::pre_sort_transform_tensor(t, dim, is_dim_last_idx, is_rank_le_4d, descending);
            };
            output_tensors[0] = canonicalize_output(out0);
            output_tensors[1] = canonicalize_output(out1);
        }
    }

    // pre_sort_transform_tensor always moves the sort dimension to position -1,
    // so the device op always sorts along the last dimension.
    auto sorted_tensors = ttnn::prim::sort(
        padded_input_tensor, static_cast<int8_t>(-1), descending, stable, device_op_mem_cfg, output_tensors, is_padded);

    auto results = dm::post_sort_transform_tensor(
        input_tensor, sorted_tensors, dim, is_dim_last_idx, original_lshape, device_op_mem_cfg);

    // The device op always writes to DRAM when sort_mem_cfg is sharded (to avoid
    // shard-spec conflicts with the W-padded intermediate tensor shape).  After
    // the post-transform slice has restored the original W dimension, convert back
    // to the sharded config so the output memory layout matches the input.
    if (sort_mem_cfg.is_sharded() && !preallocated_layout_mismatch) {
        results[0] = ttnn::to_memory_config(results[0], sort_mem_cfg);
        results[1] = ttnn::to_memory_config(results[1], sort_mem_cfg);
    }

    // If pre-allocated outputs had a different layout from the device op output
    // (e.g. TILE input + RM preallocated outputs), convert the layout now so the
    // user's handle receives data in the expected format.  Also restore any sharded
    // memory config that was requested on the preallocated outputs.
    if (preallocated_layout_mismatch && optional_output_tensors.has_value()) {
        const Layout values_target = std::get<0>(*optional_output_tensors).layout();
        const Layout indices_target = std::get<1>(*optional_output_tensors).layout();
        if (results[0].layout() != values_target) {
            results[0] = ttnn::to_layout(results[0], values_target);
        }
        if (results[1].layout() != indices_target) {
            results[1] = ttnn::to_layout(results[1], indices_target);
        }
        if (sort_mem_cfg.is_sharded()) {
            results[0] = ttnn::to_memory_config(results[0], sort_mem_cfg);
            results[1] = ttnn::to_memory_config(results[1], sort_mem_cfg);
        }
    }

    // Apply independent memory config for the index output if the preallocated
    // values and indices tensors requested different memory configs.
    if (index_mem_cfg_override.has_value()) {
        results[1] = ttnn::to_memory_config(results[1], *index_mem_cfg_override);
    }

    // For preallocated outputs, rebind the user's handle when the underlying
    // buffer changed.
    if (optional_output_tensors.has_value()) {
        const auto rebind_if_changed = [](Tensor& user_t, const Tensor& result_t) {
            if (user_t.buffer() != result_t.buffer()) {
                user_t = result_t;
            }
        };
        rebind_if_changed(std::get<0>(*optional_output_tensors), results[0]);
        rebind_if_changed(std::get<1>(*optional_output_tensors), results[1]);
    }

    return results;
}

}  // namespace ttnn
