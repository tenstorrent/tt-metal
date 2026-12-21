// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isunique.hpp"

#include "device/isunique_device_operation.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"

#include <enchantum/enchantum.hpp>

namespace ttnn::experimental {

Tensor isunique(
    const Tensor& input,
    std::optional<int32_t> dim,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& out) {
    // Checked before to_layout, which would otherwise fail first with an unrelated message.
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "isunique: input tensor must be on a device");
    TT_FATAL(input.is_allocated(), "isunique: input tensor must be allocated");
    const auto dtype = input.dtype();
    TT_FATAL(
        dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32 ||
            dtype == DataType::UINT32 || dtype == DataType::UINT16 || dtype == DataType::UINT8,
        "isunique: input dtype must be BFLOAT16, FLOAT32, INT32, UINT32, UINT16 or UINT8, got {}",
        enchantum::to_string(dtype));
    if (input.layout() == Layout::TILE) {
        // to_layout(ROW_MAJOR) gives wrong values or fails for other tile shapes.
        const auto& tile = input.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == 32 && tile.get_width() == 32,
            "isunique: TILE input must use 32x32 tiles, got {}x{}",
            tile.get_height(),
            tile.get_width());
    }

    const auto rank = static_cast<int32_t>(input.logical_shape().rank());
    std::optional<int32_t> normalized_dim;
    if (dim.has_value()) {
        const int32_t bound = std::max(rank, 1);
        TT_FATAL(*dim >= -bound && *dim < bound, "isunique: dim {} out of range for rank {}", *dim, rank);
        if (rank > 0) {
            normalized_dim = *dim < 0 ? *dim + rank : *dim;
        }
    }

    Tensor row_major = input;
    if (input.layout() == Layout::TILE) {
        // Untilizing BFLOAT16 turns NaN into Inf and subnormals into zero; untilizing the same bits as UINT16 keeps
        // them, and the device op still compares them as BFLOAT16.
        row_major = dtype == DataType::BFLOAT16
                        ? ttnn::to_layout(ttnn::bitcast(input, DataType::UINT16), Layout::ROW_MAJOR)
                        : ttnn::to_layout(input, Layout::ROW_MAJOR);
    }
    // The input's shard spec does not fit the reduced output shape.
    const auto input_memory_config = input.is_sharded()
                                         ? MemoryConfig{TensorMemoryLayout::INTERLEAVED, input.memory_config().buffer_type()}
                                         : input.memory_config();
    const auto output_memory_config =
        memory_config.value_or(out.has_value() ? out->memory_config() : input_memory_config);
    return prim::isunique(row_major, normalized_dim, keepdim, output_memory_config, out, dtype);
}

}  // namespace ttnn::experimental
