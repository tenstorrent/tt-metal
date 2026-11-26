// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tilize_with_val_padding.hpp"

#include "device/tilize_with_val_padding_device_operation.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::data_movement {

using OwnedTilizeValArgs = std::tuple<ttnn::Tensor>;
using BaseTilizeValType = std::function<ttnn::Tensor(const ttnn::Tensor&)>;

using MassagedTilizeVal = MassagedOperation<ttnn::Tensor, const ttnn::Tensor&>;
using MassagedTilizeValParams = MassagedOperationParams<ttnn::Tensor, const ttnn::Tensor&>;

MassagedTilizeVal build_ndiml_tilize_val(
    BaseTilizeValType base_tilize,
    const ttnn::Shape& output_padded_shape,
    const ttnn::PadValue pad_value,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    auto original_shape = std::make_shared<Shape>();
    return MassagedTilizeVal(MassagedTilizeValParams{
        .predicate = [](const ttnn::Tensor& input_tensor) -> bool { return input_tensor.logical_shape().rank() > 4; },
        .pre_transform = [=](const ttnn::Tensor& input_tensor) -> OwnedTilizeValArgs {
            *original_shape = input_tensor.logical_shape();
            ttnn::Tensor squeezed_tensor = squeeze_from_ND_to_4D(input_tensor, sub_core_grids);
            return std::make_tuple(squeezed_tensor);
        },
        .post_transform = [=](const ttnn::Tensor& output) -> ttnn::Tensor {
            // The requested padded shape is passed on, or reshape would rebuild the tiles on the default padding.
            // That view is only right when dims 1..rank-4 are unpadded: squeeze folds dims 0..rank-4 into one, so
            // the 4D output holds every logical batch first and the padding batches after them, while a padded
            // middle dim would expect padding batches between logical ones. In that case the default-padding
            // reshape reads the logical batches in order instead.
            const auto rank = original_shape->rank();
            bool middle_dims_unpadded = true;
            for (size_t i = 1; i + 4 <= rank; ++i) {
                middle_dims_unpadded = middle_dims_unpadded && output_padded_shape[i] == (*original_shape)[i];
            }
            if (!middle_dims_unpadded) {
                return ttnn::reshape(
                    output,
                    *original_shape,
                    std::nullopt /*Memory Config*/,
                    pad_value,
                    TileReshapeMapMode::CACHE,
                    sub_core_grids);
            }
            // An ND-sharded output's shards are laid out for the 4D shape, which a view cannot change the rank of, so
            // the reshape redistributes them.
            if (output.memory_config().memory_layout() == TensorMemoryLayout::ND_SHARDED) {
                return ttnn::reshape(
                    output,
                    *original_shape,
                    output_padded_shape,
                    std::nullopt /*Memory Config*/,
                    pad_value,
                    TileReshapeMapMode::CACHE,
                    sub_core_grids);
            }
            // The 4D output already has the requested layout (its dim 1 is dim rank-3, padding included), so only
            // the metadata changes. A reshape could take its view path, which would drop a padded dim rank-3.
            return tt::tt_metal::view(output, *original_shape, output_padded_shape);
        },
        .operation = std::move(base_tilize)});
}

ttnn::Shape squeeze_output_shape(const ttnn::Shape& output_shape) {
    if (output_shape.rank() > 4) {
        std::array<uint32_t, 4> output_shape_4d{};
        output_shape_4d[0] = 1;
        int extra_rank = output_shape.rank() - 4;
        for (int i = extra_rank; i >= 0; i--) {
            output_shape_4d[0] *= output_shape[i];
        }
        output_shape_4d[1] = output_shape[1 + extra_rank];
        output_shape_4d[2] = output_shape[2 + extra_rank];
        output_shape_4d[3] = output_shape[3 + extra_rank];
        return ttnn::Shape(output_shape_4d);
    }
    return output_shape;
}

namespace {

// The device op rejects a host or deallocated input in its validation, but the paths here reach the
// device first: the empty-tensor branch passes input_tensor.device() to create_device_tensor, and the
// tilize setup sizes its buffers from it. device() is null for such an input, so check it here with
// the device op's own messages.
void validate_input_on_device(const ttnn::Tensor& input_tensor) {
    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands need to be allocated in buffers on device!");
}

// Empty tensors skip the device op, so this repeats its output spec: the input's logical shape with
// output_padded_shape as the padded shape, and its dtype default and per-dimension size check.
ttnn::Tensor create_empty_tilized_tensor(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DataType>& output_dtype) {
    const auto& logical_shape = input_tensor.logical_shape();
    if (logical_shape.rank() > 1) {
        for (size_t i = 0; i < logical_shape.rank(); i++) {
            TT_FATAL(
                logical_shape[i] <= output_padded_shape[i],
                "Output tensor shape {} must be greater than or equal to input shape {} in each dimension, but is "
                "smaller in dimension {}",
                output_padded_shape,
                logical_shape,
                i);
        }
    }
    const auto default_dtype = input_tensor.dtype() == DataType::FP8_E4M3 ? DataType::FLOAT32 : input_tensor.dtype();
    const tt::tt_metal::TensorSpec spec(
        logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            output_dtype.value_or(default_dtype),
            PageConfig(Layout::TILE),
            memory_config.value_or(input_tensor.memory_config()),
            logical_shape,
            output_padded_shape));
    return create_device_tensor(spec, input_tensor.device());
}

}  // namespace

}  // namespace ttnn::operations::data_movement

namespace ttnn {

ttnn::Tensor tilize_with_val_padding(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    const ttnn::PadValue pad_value,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> output_dtype,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool runtime_shapes) {
    operations::data_movement::validate_sub_core_grids_not_empty(sub_core_grids);
    // FP8_E4M3 is ROW_MAJOR-only, so it can never be the TILE output dtype. When the caller doesn't
    // request a specific output dtype, default an FP8 input to FLOAT32 (the format it unpacks to in
    // DEST) so every downstream value_or() below resolves to a legal TILE dtype.
    if (!output_dtype.has_value() && input_tensor.dtype() == DataType::FP8_E4M3) {
        output_dtype = DataType::FLOAT32;
    }

    if (input_tensor.layout() == Layout::TILE) {
        return input_tensor;
    }

    operations::data_movement::validate_input_on_device(input_tensor);

    // Handle empty tensors - no tiling needed for tensors with no data
    if (input_tensor.physical_volume() == 0) {
        return operations::data_movement::create_empty_tilized_tensor(
            input_tensor, output_padded_shape, memory_config, output_dtype);
    }

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);
    uint32_t output_single_tile_size =
        output_dtype.has_value() ? tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype.value()))
                                 : input_single_tile_size;

    uint32_t num_tiles_per_row = output_padded_shape[-1] / tt::constants::TILE_WIDTH;

    // Fold in the block factory's c_1 staging CB so routing sees the true CB budget.
    const uint32_t dram_alignment =
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).dram_alignment();
    const uint32_t staging_bytes_per_tile = input_single_tile_size / tt::constants::TILE_HEIGHT;
    const uint32_t fixed_staging_bytes = 2 * dram_alignment;

    // Reserve the output buffer's per-core L1 up front: it is allocated after this check
    // but before the CBs are placed, so leaving it out overestimates the CB budget and can
    // pick a factory whose static CBs then clash with it (issue #21358).
    const uint32_t pending_l1_output_bytes = operations::data_movement::get_pending_l1_output_reservation(
        input_tensor,
        output_padded_shape,
        memory_config.value_or(input_tensor.memory_config()),
        output_dtype.value_or(input_tensor.dtype()),
        Layout::TILE);

    bool enough_space_height = operations::data_movement::is_enough_space(
        input_tensor,
        input_single_tile_size,
        output_single_tile_size,
        num_tiles_per_row,
        staging_bytes_per_tile,
        fixed_staging_bytes,
        pending_l1_output_bytes);

    auto base_tilize = [=](const ttnn::Tensor& input_tensor) {
        const auto output_shape = operations::data_movement::squeeze_output_shape(output_padded_shape);
        const auto output_mem_config = memory_config.value_or(input_tensor.memory_config());
        const auto dtype = output_dtype.value_or(input_tensor.dtype());
        // Wide rows overflow the default factory's L1 CBs; tilize via DRAM interleaved as ttnn::tilize does.
        if (input_tensor.memory_config().is_sharded() && !enough_space_height &&
            !ttnn::prim::can_use_tilize_with_val_padding_sharded_factory(
                {.output_padded_shape = output_shape,
                 .pad_value = pad_value,
                 .output_mem_config = output_mem_config,
                 .output_dtype = dtype,
                 .use_multicore = use_multicore,
                 .enough_space_height = enough_space_height,
                 .sub_core_grids = sub_core_grids},
                input_tensor)) {
            auto interleaved_tile = ttnn::prim::tilize_with_val_padding(
                ttnn::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG),
                output_shape,
                pad_value,
                ttnn::DRAM_MEMORY_CONFIG,
                dtype,
                use_multicore,
                /*enough_space_height=*/false,
                sub_core_grids);
            return ttnn::to_memory_config(interleaved_tile, output_mem_config);
        }
        return ttnn::prim::tilize_with_val_padding(
            input_tensor,
            output_shape,
            pad_value,
            output_mem_config,
            dtype,
            use_multicore,
            enough_space_height,
            sub_core_grids,
            runtime_shapes);
    };

    return operations::data_movement::build_ndiml_tilize_val(
        base_tilize, output_padded_shape, pad_value, sub_core_grids)(input_tensor);
}

ttnn::Tensor tilize_with_val_padding(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<uint32_t>& output_padded_shape,
    const ttnn::PadValue pad_value,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> output_dtype,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    operations::data_movement::validate_sub_core_grids_not_empty(sub_core_grids);
    // Handle empty tensors - no tiling needed for tensors with no data
    if (input_tensor.physical_volume() == 0) {
        operations::data_movement::validate_input_on_device(input_tensor);
        return operations::data_movement::create_empty_tilized_tensor(
            input_tensor, ttnn::Shape{output_padded_shape}, memory_config, output_dtype);
    }

    return tilize_with_val_padding(
        input_tensor,
        ttnn::Shape{output_padded_shape},
        pad_value,
        memory_config,
        output_dtype,
        use_multicore,
        sub_core_grids);
}

ttnn::Tensor tilize_with_zero_padding(
    const ttnn::Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> output_dtype,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace tt::constants;
    auto padded_shape = input_tensor.padded_shape();

    tt::tt_metal::Tile tile =
        (input_tensor.layout() == Layout::TILE) ? input_tensor.tensor_spec().tile() : tt::tt_metal::Tile();
    uint32_t input_tile_width = tile.get_width();
    uint32_t input_tile_height = tile.get_height();

    padded_shape[-2] = tt::round_up(padded_shape[-2], input_tile_height);
    padded_shape[-1] = tt::round_up(padded_shape[-1], input_tile_width);

    // Handle empty tensors - no tiling needed for tensors with no data
    if (input_tensor.physical_volume() == 0) {
        operations::data_movement::validate_input_on_device(input_tensor);
        return operations::data_movement::create_empty_tilized_tensor(
            input_tensor, padded_shape, memory_config, output_dtype);
    }

    ttnn::PadValue pad_value;
    if (input_tensor.dtype() == DataType::BFLOAT16 or input_tensor.dtype() == DataType::FLOAT32) {
        pad_value = 0.0f;
    } else {
        pad_value = (uint32_t)0;
    }
    return tilize_with_val_padding(
        input_tensor, padded_shape, pad_value, memory_config, output_dtype, use_multicore, sub_core_grids);
}

}  // namespace ttnn
