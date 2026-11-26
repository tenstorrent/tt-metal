// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "to_layout_op.hpp"

#include <bit>
#include <limits>
#include <string_view>

#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/tilize/tilize.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::operations::core::CMAKE_UNIQUE_NAMESPACE {
namespace {

// True when untilize_with_unpadding from this height-sharded tensor into a height-sharded L1 output would see several
// padded matrices straddle shards, which that path rejects.
bool straddles_height_shards(const ttnn::Tensor& tensor, const ttnn::MemoryConfig& output_memory_config) {
    if (tensor.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED ||
        output_memory_config.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED ||
        output_memory_config.buffer_type() != BufferType::L1 || !tensor.shard_spec().has_value() ||
        tensor.logical_volume() == 0) {
        return false;
    }
    const uint32_t padded_h = tensor.padded_shape()[-2];
    const uint64_t num_matrices = tensor.physical_volume() / (uint64_t{padded_h} * tensor.padded_shape()[-1]);
    return num_matrices > 1 && tensor.shard_spec().value().shape[0] % padded_h != 0 &&
           tensor.logical_shape()[-2] != padded_h;
}

bool requires_padding_change(const ttnn::Tensor& tensor, ttnn::Layout layout) {
    if (layout == Layout::ROW_MAJOR) {
        // There shouldn't be extra paddings for Row Major layout
        return tensor.logical_shape() != tensor.padded_shape();
    }
    // It's okay for conversion to tile layout to preserve arbitrary padding as long as it satisfies the alignment
    tt::tt_metal::PageConfig page_config = tt::tt_metal::PageConfig(layout);
    if (tensor.layout() == Layout::TILE) {
        page_config = tt::tt_metal::PageConfig(layout, tensor.tensor_spec().tile());
    }

    // Padded shape only (dtype-independent). Use TensorLayout, not a tt::tt_metal::TensorSpec: tt::tt_metal::TensorSpec
    // rejects FP8_E4M3 + TILE (fp8 is ROW_MAJOR-only) though fp8 is a valid tilize input.
    const auto padded_shape = tt::tt_metal::TensorLayout(tensor.dtype(), page_config, tensor.memory_config())
                                  .compute_padded_shape(tensor.padded_shape());
    return tensor.padded_shape() != padded_shape;
}

bool is_allowed_row_major_dtype(ttnn::DataType tensor_dtype, std::optional<ttnn::DataType> requested_dtype) {
    if (!requested_dtype.has_value() || requested_dtype.value() == tensor_dtype) {
        return true;
    }
    // untilize / untilize_with_unpadding convert BFLOAT8_B -> BFLOAT16 natively as part of de-tiling.
    // MX (Quasar) tiles are expanded to Float16_b by the unpacker, so MX -> BFLOAT16 goes the same way.
    return (tensor_dtype == ttnn::DataType::BFLOAT8_B || tt::tt_metal::is_mx(tensor_dtype)) &&
           requested_dtype.value() == ttnn::DataType::BFLOAT16;
}

constexpr std::string_view kRowMajorDtypeErrorMessage =
    "dtype cannot be different from tensor dtype when converting to ROW_MAJOR_LAYOUT on device "
    "(allowed exception: BFLOAT8_B / MX -> BFLOAT16, which untilize handles natively)!";

Tensor to_layout_impl(
    const ttnn::Tensor& tensor_arg,
    const ttnn::Layout layout,
    const std::optional<ttnn::DataType>& dtype,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const float pad_value,
    const bool runtime_shapes) {
    if (tensor_arg.layout() == layout) {
        if (dtype.has_value() and dtype.value() != tensor_arg.dtype()) {
            log_warning(
                tt::LogOp,
                "ttnn::to_layout: dtype is specified but the tensor is already in the requested layout! So, the "
                "dtype "
                "won't be changed!");
        }
        // Host and deallocated tensors have no memory config.
        const auto current_mem_config = get_memory_config(tensor_arg);
        if (memory_config.has_value() and current_mem_config.has_value() and
            memory_config.value() != current_mem_config.value()) {
            log_warning(
                tt::LogOp,
                "ttnn::to_layout: memory_config is specified but the tensor is already in the requested layout! "
                "So, "
                "the memory_config won't be changed!");
        }
        return tensor_arg;
    }

    const std::set<ttnn::Layout> supported_layouts = {
        ttnn::ROW_MAJOR_LAYOUT,
        ttnn::TILE_LAYOUT,
    };

    if (!supported_layouts.contains(layout)) {
        TT_THROW("ttnn::to_layout: Unsupported layout conversion from {} to {}!", tensor_arg.layout(), layout);
    }

    auto tensor = tensor_arg;
    auto output_shape = tensor_arg.logical_shape();
    auto output_memory_config =
        memory_config.value_or(ttnn::get_memory_config(tensor).value_or(ttnn::DRAM_MEMORY_CONFIG));

    tt::tt_metal::PageConfig page_config = tt::tt_metal::PageConfig(Layout::TILE);
    if (tensor_arg.layout() == Layout::TILE) {
        page_config = tt::tt_metal::PageConfig(Layout::TILE, tensor_arg.tensor_spec().tile());
    }
    // Padded shape only (dtype-independent). Use TensorLayout, not a tt::tt_metal::TensorSpec: tt::tt_metal::TensorSpec
    // rejects FP8_E4M3 + TILE (fp8 is ROW_MAJOR-only) though fp8 is a valid tilize input; the real output dtype flows
    // through `dtype` into tilize()/untilize() below.
    auto padded_output_shape = tt::tt_metal::TensorLayout(tensor_arg.dtype(), page_config, output_memory_config)
                                   .compute_padded_shape(tensor_arg.logical_shape());
    auto original_rank = tensor_arg.logical_shape().rank();
    const auto& original_shape = tensor_arg.logical_shape();

    if (layout == ttnn::TILE_LAYOUT) {
        if (tensor.padded_shape().size() < 2) {
            TT_FATAL(
                !tensor.is_sharded(),
                "ttnn::to_layout: Cannot convert a sharded device tensor with rank {} to TILE_LAYOUT. "
                "Tilize requires shard dimensions divisible by tile size, but rank promotion to 2D "
                "produces a shard height of 1. Move to interleaved first, then tilize.",
                tensor.padded_shape().size());
            const bool is_scalar = tensor.padded_shape().size() == 0;
            ttsl::SmallVector<uint32_t> new_padded_shape =
                is_scalar ? ttsl::SmallVector<uint32_t>{1, 1}
                          : ttsl::SmallVector<uint32_t>{1, tensor.padded_shape()[-1]};
            tensor = ttnn::experimental::view(tensor, tensor.logical_shape(), Shape(new_padded_shape));
        }
    }

    if (ttnn::is_device_tensor(tensor_arg)) {
        bool use_multicore_untilize = true;
        bool use_multicore_tilize = true;

        // With runtime_shapes an interleaved tensor takes the padding ops'
        // shape-free programs whether or not its last two dims are whole tiles,
        // so one program serves every shape with the same last dim. Whole-tile
        // shapes thus give up tilize's and untilize's own programs. The output
        // must be in DRAM, since for L1 the padding ops' factory choice follows
        // the free L1, which follows the shape. The tiles must be 32x32, the
        // only tile size the padding ops count in.
        const bool float_dtype =
            tensor.dtype() == ttnn::DataType::BFLOAT16 || tensor.dtype() == ttnn::DataType::FLOAT32;
        const auto rank = tensor.logical_shape().rank();
        if (runtime_shapes && float_dtype && !tensor.is_sharded() && !output_memory_config.is_sharded() &&
            output_memory_config.buffer_type() == tt::tt_metal::BufferType::DRAM &&
            tensor.tensor_spec().tile() == tt::tt_metal::Tile() && rank >= 2 && rank <= 4) {
            if (layout == ttnn::ROW_MAJOR_LAYOUT) {
                TT_FATAL(is_allowed_row_major_dtype(tensor_arg.dtype(), dtype), "{}", kRowMajorDtypeErrorMessage);
                Shape output_tensor_end(ttsl::SmallVector<uint32_t>(rank, 0));
                for (int index = 0; index < static_cast<int>(rank); ++index) {
                    output_tensor_end[index] = tensor.logical_shape()[index] - 1;
                }
                return ttnn::untilize_with_unpadding(
                    tensor,
                    output_tensor_end,
                    output_memory_config,
                    use_multicore_untilize,
                    sub_core_grids,
                    /*runtime_shapes=*/true);
            }
            return ttnn::tilize_with_val_padding(
                tensor,
                Shape(padded_output_shape),
                PadValue(pad_value),
                output_memory_config,
                dtype,
                use_multicore_tilize,
                sub_core_grids,
                /*runtime_shapes=*/true);
        }

        if (not requires_padding_change(tensor, layout)) {
            if (layout == ttnn::ROW_MAJOR_LAYOUT) {
                TT_FATAL(is_allowed_row_major_dtype(tensor_arg.dtype(), dtype), "{}", kRowMajorDtypeErrorMessage);
                return ttnn::untilize(tensor, output_memory_config, use_multicore_untilize, sub_core_grids);
            }
            tt::tt_metal::Tile tensor_tile = tt::tt_metal::Tile();
            if (layout == ttnn::TILE_LAYOUT) {
                if (tensor.is_sharded()) {
                    if (tensor.layout() == ttnn::TILE_LAYOUT) {
                        tensor_tile = tensor.tensor_spec().tile();
                    }
                    uint32_t tile_height = tensor_tile.get_height();
                    uint32_t tile_width = tensor_tile.get_width();
                    const auto mem_config = get_memory_config(tensor).value();
                    uint32_t shard_h, shard_w;
                    if (mem_config.shard_spec().has_value()) {
                        shard_h = mem_config.shard_spec().value().shape[0];
                        shard_w = mem_config.shard_spec().value().shape[1];
                    } else {
                        const auto& nd_spec = mem_config.nd_shard_spec().value();
                        shard_h = nd_spec.shard_shape[-2];
                        shard_w = nd_spec.shard_shape[-1];
                    }
                    if (shard_h % tile_height != 0 or shard_w % tile_width != 0) {
                        TT_THROW(
                            "ttnn::to_layout: Sharded tensor must have shard shape that is a multiple of "
                            "TILE_SIZE!");
                    }
                }
                return ttnn::tilize(
                    tensor,
                    output_memory_config,
                    dtype,
                    use_multicore_tilize,
                    false /* low perf mode */,
                    tensor_tile,
                    sub_core_grids);
            }
            throw std::runtime_error("ttnn::to_layout: Unsupported layout!");
        }
        if (layout == ttnn::ROW_MAJOR_LAYOUT) {
            TT_FATAL(is_allowed_row_major_dtype(tensor_arg.dtype(), dtype), "{}", kRowMajorDtypeErrorMessage);

            if (tensor.is_sharded()) {
                output_memory_config =
                    memory_config.value_or(ttnn::get_memory_config(tensor).value_or(ttnn::DRAM_MEMORY_CONFIG));
            }
            Shape output_tensor_end(ttsl::SmallVector<uint32_t>(tensor.logical_shape().rank(), 0));
            int logical_rank = tensor.logical_shape().rank();
            for (int index = -1; index >= -logical_rank; --index) {
                output_tensor_end[index] = tensor.logical_shape()[index] - 1;
            }
            if (straddles_height_shards(tensor, output_memory_config)) {
                // untilize_with_unpadding can't strip the pad rows of matrices that straddle shards into a
                // height-sharded output, so untilize into DRAM and reshard on the input's grid with tile-high shards.
                const auto& input_shard_spec = tensor.shard_spec().value();
                const uint32_t width = tensor.logical_shape()[-1];
                const uint32_t rows = tensor.logical_volume() / width;
                const uint32_t shard_h = tt::round_up(
                    tt::div_up(rows, input_shard_spec.num_cores()), tensor.tensor_spec().tile().get_height());
                const MemoryConfig sharded_config(
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::L1,
                    tt::tt_metal::ShardSpec(input_shard_spec.grid, {shard_h, width}, input_shard_spec.orientation));
                return ttnn::to_memory_config(
                    ttnn::untilize_with_unpadding(
                        tensor, output_tensor_end, ttnn::DRAM_MEMORY_CONFIG, use_multicore_untilize, sub_core_grids),
                    sharded_config);
            }
            return ttnn::untilize_with_unpadding(
                tensor, output_tensor_end, output_memory_config, use_multicore_untilize, sub_core_grids);
        }
        if (layout == ttnn::TILE_LAYOUT) {
            if (tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
                // ttnn::tilize_with_val_padding doesn't support height sharded tensors
                // workaround by applying padding and then tilizing
                // Pad only the last two dims (height/width), sized to the tensor's rank.
                int padding_rank = padded_output_shape.rank();
                // Unreachable below rank 2 -- a rank <2 sharded tensor is (1, N) once promoted, so its
                // shard height of 1 fails the tile-alignment check upstream. Assert rather than rely on
                // that: at rank 1 the indexing below would be padding[-1].
                TT_FATAL(padding_rank >= 2, "Height-sharded tilize needs rank >= 2, got {}", padding_rank);
                ttsl::SmallVector<std::array<uint32_t, 2>> padding(padding_rank, {0, 0});
                padding[padding_rank - 2] = {0, padded_output_shape[-2] - output_shape[-2]};
                padding[padding_rank - 1] = {0, padded_output_shape[-1] - output_shape[-1]};
                TT_FATAL(!sub_core_grids.has_value(), "Pad OP does not currently support sub core grid");
                tensor = ttnn::pad(tensor, padding, pad_value, true, std::nullopt);
                tensor = ttnn::tilize(tensor, output_memory_config, dtype, use_multicore_tilize);
                // ttnn::pad grows the logical shape to the padded height/width, so restore the tensor's
                // logical shape to the true (unpadded) output shape while keeping the tile-aligned padded shape.
                return ttnn::experimental::view(tensor, output_shape, padded_output_shape);
            } else {
                PadValue pad_value_variant;
                if (tensor.dtype() == ttnn::DataType::BFLOAT16 or tensor.dtype() == ttnn::DataType::FLOAT32) {
                    pad_value_variant = pad_value;
                } else if (tensor.dtype() == ttnn::DataType::INT32) {
                    TT_FATAL(
                        pad_value >= static_cast<float>(std::numeric_limits<int32_t>::min()) &&
                            pad_value < static_cast<float>(std::numeric_limits<int32_t>::max()),
                        "Pad value must be in the range of INT32 type");
                    // static_cast safely truncates the float into a signed integer,
                    // while std::bit_cast reinterprets those exact bits as unsigned to cleanly handle negative
                    // wrap-arounds.
                    pad_value_variant = std::bit_cast<uint32_t>(static_cast<int32_t>(pad_value));
                } else {
                    TT_FATAL(
                        pad_value >= 0.0f && pad_value < static_cast<float>(std::numeric_limits<uint32_t>::max()),
                        "Pad value must be in the range of UINT32 type");
                    pad_value_variant = (uint32_t)pad_value;
                }
                tensor = ttnn::tilize_with_val_padding(
                    tensor,
                    Shape(padded_output_shape),
                    pad_value_variant,
                    output_memory_config,
                    dtype,
                    use_multicore_tilize,
                    sub_core_grids);
            }
            if (original_rank < 2) {
                return ttnn::reshape(
                    tensor,
                    original_shape,
                    std::nullopt /*Memory Config*/,
                    std::nullopt /*pad value*/,
                    TileReshapeMapMode::CACHE,
                    sub_core_grids);
            }
            return tensor;
        }
        TT_THROW("ttnn::to_layout: Unsupported output layout: {}!", layout);
    }
    TT_ASSERT(!dtype.has_value(), "dtype cannot be specified when converting layout on host!");
    if (!requires_padding_change(tensor, layout)) {
        return tensor.to_layout(layout);
    }
    if (layout == ttnn::ROW_MAJOR_LAYOUT) {
        tensor = tensor.to_layout(layout);
        tensor = tensor.unpad_from_tile(tensor.logical_shape());
        return ttnn::reshape(
            tensor,
            ttnn::Shape{output_shape},
            std::nullopt, /*Memory Config*/
            std::nullopt, /*Pad Value*/
            TileReshapeMapMode::CACHE,
            sub_core_grids);
    }
    if (layout == ttnn::TILE_LAYOUT) {
        ttsl::SmallVector<uint32_t> padded_input_start;
        for (int index = 0; index < padded_output_shape.rank(); ++index) {
            padded_input_start.push_back(0);
        }
        tensor = tensor.pad(ttnn::Shape(padded_output_shape), ttnn::Shape(std::move(padded_input_start)), pad_value);
        tensor = tensor.to_layout(layout);
        return ttnn::experimental::view(tensor, output_shape, padded_output_shape);
    }
    TT_THROW("ttnn::to_layout: Unsupported output layout: {}!", layout);
}
}  // namespace

}  // namespace ttnn::operations::core::CMAKE_UNIQUE_NAMESPACE

namespace ttnn {

Tensor to_layout(
    const Tensor& tensor_arg,
    Layout layout,
    const std::optional<DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const float pad_value,
    const bool runtime_shapes) {
    return operations::core::CMAKE_UNIQUE_NAMESPACE::to_layout_impl(
        tensor_arg, layout, dtype, memory_config, sub_core_grids, pad_value, runtime_shapes);
}

}  // namespace ttnn
