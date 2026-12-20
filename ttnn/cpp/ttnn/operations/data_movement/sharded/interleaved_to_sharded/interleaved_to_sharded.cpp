// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operation.hpp"
#include "device/interleaved_to_sharded_op.hpp"
#include "interleaved_to_sharded.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

using namespace tt::tt_metal;

using ttnn::operations::data_movement::typecast_keeping_padded_shape;
using ttnn::operations::data_movement::uint16_output_dtype_needs_typecast;

namespace ttnn {

namespace {
void validate_shard_shape(const std::array<uint32_t, 2>& shard_shape) {
    TT_FATAL(
        shard_shape[0] > 0 && shard_shape[1] > 0,
        "shard_shape must be greater than 0 in both dims, got [{}, {}]",
        shard_shape[0],
        shard_shape[1]);
}
}  // namespace

ttnn::Tensor interleaved_to_sharded(
    const ttnn::Tensor& input_tensor,
    const MemoryConfig& sharded_memory_config,
    const std::optional<DataType>& data_type_arg,
    const std::optional<bool>& keep_l1_aligned,
    const std::optional<Tensor>& preallocated_output) {
    if (sharded_memory_config.shard_spec().has_value()) {
        validate_shard_shape(sharded_memory_config.shard_spec()->shape);
    }
    // Convert the values while the tensor is still interleaved (typecast's native input), then let the
    // move itself run with matching unpack/pack CB formats so it is a plain copy.
    if (uint16_output_dtype_needs_typecast(input_tensor.dtype(), data_type_arg.value_or(input_tensor.dtype()))) {
        ttnn::Tensor converted =
            typecast_keeping_padded_shape(input_tensor, data_type_arg.value(), input_tensor.memory_config());
        return ttnn::prim::interleaved_to_sharded(
            converted, sharded_memory_config, converted.dtype(), keep_l1_aligned.value_or(false), preallocated_output);
    }
    return ttnn::prim::interleaved_to_sharded(
        input_tensor,
        sharded_memory_config,
        data_type_arg.value_or(input_tensor.dtype()),
        keep_l1_aligned.value_or(false),
        preallocated_output);
}

ttnn::Tensor interleaved_to_sharded(
    const ttnn::Tensor& input_tensor,
    const std::variant<CoreCoord, CoreRangeSet>& grid,
    const std::array<uint32_t, 2> shard_shape,
    const TensorMemoryLayout shard_scheme,
    const ShardOrientation shard_orientation,
    const std::optional<DataType>& data_type_arg,
    const std::optional<bool>& keep_l1_aligned) {
    validate_shard_shape(shard_shape);
    TT_FATAL(
        input_tensor.padded_shape()[-1] > 0,
        "Input tensor width must be greater than 0, got shape {}",
        input_tensor.padded_shape());
    bool row_wise = shard_orientation == ShardOrientation::ROW_MAJOR;
    CoreCoord grid_size;
    CoreRangeSet grid_set;
    std::visit(
        [&](const auto& grid) {
            using GridType = std::decay_t<decltype(grid)>;
            if constexpr (std::is_same_v<GridType, CoreCoord>) {
                grid_size = grid;
                uint32_t num_cores = 0;
                uint32_t total_height = input_tensor.physical_volume() / input_tensor.padded_shape()[-1];
                uint32_t total_width = input_tensor.padded_shape()[-1];
                switch (shard_scheme) {
                    case TensorMemoryLayout::HEIGHT_SHARDED:
                        num_cores = tt::div_up(total_height, shard_shape[0]);
                        break;
                    case TensorMemoryLayout::WIDTH_SHARDED: num_cores = tt::div_up(total_width, shard_shape[1]); break;
                    case TensorMemoryLayout::BLOCK_SHARDED:
                        num_cores = tt::div_up(total_height, shard_shape[0]) * tt::div_up(total_width, shard_shape[1]);
                        break;
                    default: TT_FATAL(false, "Unsupported sharding scheme");
                }
                grid_set = tt::tt_metal::num_cores_to_corerangeset(num_cores, grid_size, row_wise);
            } else if constexpr (std::is_same_v<GridType, CoreRangeSet>) {
                auto bbox = grid.bounding_box();
                grid_size = CoreCoord{bbox.end_coord.x + 1, bbox.end_coord.y + 1};
                grid_set = grid;
            }
        },
        grid);
    ShardSpec shard_spec(grid_set, shard_shape, shard_orientation);
    MemoryConfig sharded_mem_config = MemoryConfig{shard_scheme, BufferType::L1, shard_spec};

    // As in the memory-config overload: convert by value first, then move at the converted dtype.
    if (uint16_output_dtype_needs_typecast(input_tensor.dtype(), data_type_arg.value_or(input_tensor.dtype()))) {
        ttnn::Tensor converted =
            typecast_keeping_padded_shape(input_tensor, data_type_arg.value(), input_tensor.memory_config());
        return ttnn::prim::interleaved_to_sharded(
            converted, sharded_mem_config, converted.dtype(), keep_l1_aligned.value_or(false));
    }

    return ttnn::prim::interleaved_to_sharded(
        input_tensor,
        sharded_mem_config,
        data_type_arg.value_or(input_tensor.dtype()),
        keep_l1_aligned.value_or(false));
}

}  // namespace ttnn
