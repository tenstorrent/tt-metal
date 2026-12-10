// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/tilize_with_val_padding/device/tilize_with_val_padding_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

bool can_use_tilize_with_val_padding_sharded_factory(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor) {
    // Its CBs alias the input and output shards, so both must be in L1.
    if (!input_tensor.memory_config().is_l1() || !operation_attributes.output_mem_config.is_l1()) {
        return false;
    }
    if (input_tensor.memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED) {
        return false;
    }

    if (operation_attributes.output_mem_config.memory_layout() != input_tensor.memory_config().memory_layout()) {
        return false;
    }

    const auto& padded_shape = input_tensor.padded_shape();

    for (uint32_t i = 0; i < padded_shape.rank(); i++) {
        if (i != padded_shape.rank() - 2 && (padded_shape[i] != operation_attributes.output_padded_shape[i])) {
            return false;
        }
    }
    if (operation_attributes.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED) {
        return false;  // ND_SHARDED output should take the default factory.
    }
    return !operation_attributes.sub_core_grids.has_value();
}

TilizeWithValPaddingDeviceOperation::program_factory_t TilizeWithValPaddingDeviceOperation::select_program_factory(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor) {
    if (input_tensor.memory_config().is_sharded()) {
        if (can_use_tilize_with_val_padding_sharded_factory(operation_attributes, input_tensor)) {
            return TilizeWithValPaddingMultiCoreShardedFactory{};
        }
        return TilizeWithValPaddingMultiCoreDefaultFactory{};
    }
    if (!operation_attributes.enough_space_height) {
        return TilizeWithValPaddingMultiCoreBlockInterleavedFactory{};
    }
    if (!operation_attributes.use_multicore) {
        return TilizeWithValPaddingSingleCoreFactory{};
    }
    auto* device = input_tensor.device();
    CoreCoord grid_size = device->compute_with_storage_grid_size();
    CoreRange default_cores({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    CoreRangeSet default_grid(default_cores);
    CoreRangeSet available_grid =
        operation_attributes.sub_core_grids.has_value() ? operation_attributes.sub_core_grids.value() : default_grid;
    uint32_t num_blocks = operation_attributes.output_padded_shape.volume() /
                          operation_attributes.output_padded_shape[-1] / tt::constants::TILE_HEIGHT;
    uint32_t num_tiles_per_row = operation_attributes.output_padded_shape[-1] / tt::constants::TILE_WIDTH;

    uint32_t num_tiles_per_col = operation_attributes.output_padded_shape[-2] / tt::constants::TILE_HEIGHT;

    size_t grid_area = available_grid.num_cores();
    auto [ncores, nblocks_per_core] = compute_ncores(grid_area, num_blocks);
    // The default factory tilizes a whole row per block, which the Quasar unpacker cannot complete on
    // RTL past QUASAR_MAX_TILIZE_BLOCK_TILES; the block-interleaved factory bounds the block width
    // instead, whenever the grid admits such a split.
    if (device->arch() == tt::ARCH::QUASAR &&
        num_tiles_per_row > operations::data_movement::QUASAR_MAX_TILIZE_BLOCK_TILES) {
        const uint32_t num_blocks_block = (input_tensor.padded_shape()[-1] * input_tensor.padded_shape()[-2]) /
                                          (tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH);
        if (ttnn::try_compute_ncores_wh_sb(
                grid_area,
                num_blocks_block,
                num_tiles_per_row,
                num_tiles_per_col,
                operations::data_movement::QUASAR_MAX_TILIZE_BLOCK_TILES)
                .has_value()) {
            return TilizeWithValPaddingMultiCoreBlockInterleavedFactory{};
        }
    }
    constexpr uint32_t threshold_row_block = 32;
    if (num_tiles_per_row > threshold_row_block &&
        (num_tiles_per_col > threshold_row_block || num_tiles_per_row > num_tiles_per_col)) {
        uint32_t num_blocks_block = (input_tensor.padded_shape()[-1] * input_tensor.padded_shape()[-2]) /
                                    (tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH);
        auto ncores_wh = compute_ncores_wh(grid_area, num_blocks_block, num_tiles_per_row, num_tiles_per_col);
        if (ncores < ncores_wh.ncores) {
            return TilizeWithValPaddingMultiCoreBlockInterleavedFactory{};
        }
    }
    return TilizeWithValPaddingMultiCoreDefaultFactory{};
}

// The block factory sizes its buffers from the L1 free when the program is built, so what free L1
// decides about its split is part of the key: a call whose free L1 gives a different split misses
// and rebuilds instead of replaying buffers that would clash with what is now resident. The other
// factories never read free L1, so their key is the default one and unrelated L1 allocations do
// not fork it.
ttsl::hash::hash_t TilizeWithValPaddingDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input_tensor) {
    const auto full_hash = [&] {
        std::optional<ttnn::operations::data_movement::BlockL1Fit> block_fit;
        if (std::holds_alternative<TilizeWithValPaddingMultiCoreBlockInterleavedFactory>(
                select_program_factory(operation_attributes, input_tensor))) {
            block_fit = TilizeWithValPaddingMultiCoreBlockInterleavedFactory::block_l1_fit(
                operation_attributes,
                input_tensor,
                compute_output_specs(operation_attributes, input_tensor).padded_shape());
        }
        // The flag stays out of the full hash: where it has no effect, the
        // program is the same either way.
        auto without_flag = operation_attributes;
        without_flag.runtime_shapes = false;
        return ttsl::hash::hash_objects_with_default_seed(without_flag, input_tensor, block_fit);
    };
    // The flag is checked first, so that a call without it does not pay for
    // selecting the factory a second time.
    if (!tilize_with_val_padding_interleaved_is_shape_free(operation_attributes, input_tensor)) {
        return full_hash();
    }
    const auto factory = select_program_factory(operation_attributes, input_tensor);
    if (!std::holds_alternative<TilizeWithValPaddingMultiCoreDefaultFactory>(factory)) {
        return full_hash();
    }
    // The kernels take the counts at run time and the buffers and page sizes
    // follow the row widths, so of the shapes only the last dims and the ranks
    // stay in. The pad value is a runtime arg.
    const auto& layout = input_tensor.tensor_spec().tensor_layout();
    return tt::tt_metal::operation::hash_operation<TilizeWithValPaddingDeviceOperation>(
        factory.index(),
        operation_attributes.output_padded_shape.rank(),
        operation_attributes.output_padded_shape[-1],
        operation_attributes.output_mem_config,
        operation_attributes.output_dtype,
        operation_attributes.use_multicore,
        operation_attributes.enough_space_height,
        operation_attributes.sub_core_grids,
        operation_attributes.runtime_shapes,
        layout.get_data_type(),
        layout.get_page_config(),
        layout.get_memory_config(),
        layout.get_alignment(),
        input_tensor.logical_shape().rank(),
        input_tensor.logical_shape()[-1],
        input_tensor.padded_shape()[-1]);
}

void TilizeWithValPaddingDeviceOperation::validate_on_program_cache_miss(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor) {
    const auto& input_shape = input_tensor.logical_shape();

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands need to be allocated in buffers on device!");
    TT_FATAL(
        !operation_attributes.sub_core_grids.has_value() || operation_attributes.sub_core_grids->num_cores() > 0,
        "sub_core_grids must contain at least one core");
    TT_FATAL(input_tensor.layout() == Layout::ROW_MAJOR, "Can only tilize row major data");
    TT_FATAL(
        input_tensor.dtype() == DataType::BFLOAT16 or input_tensor.dtype() == DataType::INT32 or
            input_tensor.dtype() == DataType::UINT32 or input_tensor.dtype() == DataType::FLOAT32 or
            input_tensor.dtype() == DataType::UINT16 or input_tensor.dtype() == DataType::FP8_E4M3,
        "Can only tilize bfloat16/float32 or int32/uint32/uint16 or fp8_e4m3 tensors");
    // Quasar's packer cannot convert Int32 in DEST to a float format.
    TT_FATAL(
        !(input_tensor.device()->arch() == tt::ARCH::QUASAR && input_tensor.dtype() == DataType::INT32 &&
          operation_attributes.output_dtype != DataType::INT32),
        "INT32 tilize to {} is not supported on Quasar; the output must be INT32",
        operation_attributes.output_dtype);
    // Datacopy via unpack/pack cannot convert across int<->float or uint16<->{int32,uint32}.
    // to_layout(rm->TILE, dtype=) on non-tile-aligned shapes lands here.
    TT_FATAL(
        ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(
            input_tensor.dtype(), operation_attributes.output_dtype),
        "tilize_with_val_padding: datacopy cannot convert {} -> {} (reinterprets bits); use ttnn.typecast.",
        input_tensor.dtype(),
        operation_attributes.output_dtype);
    // fp8 tile INPUT unpacks to fp32 in DEST and packs to any float TILE format. Reject non-float outputs:
    // fp8 itself is ROW_MAJOR-only, and integer outputs are meaningless for a float input.
    if (input_tensor.dtype() == DataType::FP8_E4M3) {
        // Valid TILE float output = a float dtype other than FP8_E4M3 (which is itself ROW_MAJOR-only).
        const DataType out_dt = operation_attributes.output_dtype;
        TT_FATAL(
            is_floating_point(out_dt) && out_dt != DataType::FP8_E4M3,
            "FP8_E4M3 input to tilize requires a float TILE output (FLOAT32, BFLOAT16, BFLOAT8_B, or BFLOAT4_B)");
        // The Blackhole 8-bit unpack-tilize path corrupts odd rows when the output block is a single
        // column tile (ct_dim == 1, i.e. one tile per row); wider outputs are correct. Reject the broken
        // narrow case for fp8 to avoid silently-wrong data (tt-llk narrow 8-bit tilize bug).
        TT_FATAL(
            operation_attributes.output_padded_shape[-1] / TILE_WIDTH > 1,
            "FP8_E4M3 tilize_with_val_padding requires more than one tile per row (padded width {} must exceed "
            "one tile of {}); the single-tile-per-row 8-bit unpack-tilize path is currently broken on this "
            "architecture",
            operation_attributes.output_padded_shape[-1],
            TILE_WIDTH);
    }

    if (input_shape.rank() == 1) {
        // Special case: if input tensor is 1D row-major, output tiled tensor will have 1D logical shape
        // but 2D padded shape
        TT_FATAL(
            input_shape[0] <= operation_attributes.output_padded_shape[-1],
            "Output tensor shape {} must be greater than or equal to input shape {} in each dimension, but is "
            "smaller in dimension {}",
            operation_attributes.output_padded_shape,
            input_shape,
            0);
    } else {
        for (auto i = 0; i < input_shape.rank(); i++) {
            TT_FATAL(
                input_shape[i] <= operation_attributes.output_padded_shape[i],
                "Output tensor shape {} must be greater than or equal to input shape {} in each dimension, but is "
                "smaller in dimension {}",
                operation_attributes.output_padded_shape,
                input_shape,
                i);
        }
    }

    uint32_t num_rows = operation_attributes.output_padded_shape[-1];
    uint32_t inner_dim = operation_attributes.output_padded_shape[-2];
    TT_FATAL(
        inner_dim % TILE_WIDTH == 0 && num_rows % TILE_HEIGHT == 0,
        "To be tilizable output tensor shape {} must be divisible by tile size ({}, {})",
        operation_attributes.output_padded_shape,
        TILE_WIDTH,
        TILE_HEIGHT);

    const uint32_t alignment_requirement =
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
    if (input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED ||
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED) {
        uint32_t l1_address_increment_size =
            operation_attributes.output_padded_shape[-1] *
            input_tensor.element_size();  // For height-sharded and interleaved tensors, the l1 address in the reader
                                          // kernel gets incremented by the output padded width size.
        TT_FATAL(
            l1_address_increment_size % alignment_requirement == 0,
            "Output padded width size {} must be aligned to {} bytes for HEIGHT_SHARDED or INTERLEAVED tensors",
            l1_address_increment_size,
            alignment_requirement);
    } else if (input_tensor.memory_config().is_sharded()) {
        uint32_t shard_width = input_tensor.shard_spec().has_value()
                                   ? input_tensor.shard_spec().value().shape[1]
                                   : input_tensor.nd_shard_spec().value().shard_shape[-1];

        const uint32_t page_size_bytes = input_tensor.mesh_buffer().page_size();
        TT_FATAL(
            page_size_bytes == input_tensor.mesh_buffer().aligned_page_size(),
            "Input row-major shard width {} gives page size {} bytes, which must be aligned to {} bytes L1 SRAM "
            "buffer alignment "
            "requirement",
            shard_width,
            page_size_bytes,
            alignment_requirement);  // The shard_width must be an aligned size, or we will face alignment issues when
                                     // the reader tries to write to the CB, since we might write to unaligned
                                     // addresses.
    }
}

tt::tt_metal::TensorSpec TilizeWithValPaddingDeviceOperation::compute_output_specs(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor) {
    const auto& input_shape = input_tensor.logical_shape();

    if (can_use_tilize_with_val_padding_sharded_factory(operation_attributes, input_tensor)) {
        // This case only applies when we expect the optimized sharded path to be taken. This bit forces the output
        // tensor to be width-sharded.
        log_warning(
            tt::LogOp,
            "ttnn::tilize_with_val_padding: Making the output tensor width-sharded because the optimized sharded "
            "program factory is being used");
        auto shard_spec = input_tensor.shard_spec().value();
        shard_spec.shape[0] =
            operation_attributes.output_padded_shape.volume() / operation_attributes.output_padded_shape[-1];
        auto mem_config = tt::tt_metal::MemoryConfig(
            input_tensor.memory_config().memory_layout(),
            operation_attributes.output_mem_config.buffer_type(),
            shard_spec);  // If the input is using the legacy sharded optimized program
                          // factory, the output has the same shard spec as the input.
        return tt::tt_metal::TensorSpec(
            input_shape,
            tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                operation_attributes.output_dtype,
                PageConfig(Layout::TILE),
                mem_config,
                input_shape,
                operation_attributes.output_padded_shape));
    }

    return tt::tt_metal::TensorSpec(
        input_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            operation_attributes.output_dtype,
            PageConfig(Layout::TILE),
            operation_attributes.output_mem_config,
            input_shape,
            operation_attributes.output_padded_shape));
}

Tensor TilizeWithValPaddingDeviceOperation::create_output_tensors(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor) {
    return create_device_tensor(compute_output_specs(operation_attributes, input_tensor), input_tensor.device());
}

Tensor tilize_with_val_padding(
    const Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    const PadValue& pad_value,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<DataType>& output_dtype,
    bool use_multicore,
    bool enough_space_height,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool runtime_shapes) {
    return ttnn::device_operation::launch<TilizeWithValPaddingDeviceOperation>(
        TilizeWithValPaddingParams{
            .output_padded_shape = output_padded_shape,
            .pad_value = pad_value,
            .output_mem_config = output_mem_config.value_or(input_tensor.memory_config()),
            // FP8_E4M3 is ROW_MAJOR-only, so it can never be the TILE output dtype. When the caller
            // doesn't request a specific output dtype, default an FP8 input to FLOAT32 (the format it
            // unpacks to in DEST) instead of echoing the illegal FP8 dtype.
            .output_dtype = output_dtype.value_or(
                input_tensor.dtype() == DataType::FP8_E4M3 ? DataType::FLOAT32 : input_tensor.dtype()),
            .use_multicore = use_multicore,
            .enough_space_height = enough_space_height,
            .sub_core_grids = sub_core_grids,
            .runtime_shapes = runtime_shapes,
        },
        input_tensor);
}
}  // namespace ttnn::prim
