// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "untilize_device_operation.hpp"

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "ttnn/device_operation.hpp"

#include "ttnn/operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "factories/untilize_single_core_program_factory.hpp"
#include "factories/untilize_multi_core_sub_core_grids_program_factory.hpp"
#include "factories/untilize_multi_core_block_program_factory.hpp"
#include "factories/untilize_multi_core_input_and_output_shard_type_and_shard_spec_identical_program_factory.hpp"
#include "factories/untilize_multi_core_input_and_output_nd_shard_type_and_shard_spec_identical_program_factory.hpp"
#include "factories/untilize_multi_core_parallelize_column_program_factory.hpp"
#include "factories/untilize_multi_core_program_factory.hpp"
#include "factories/untilize_multi_core_nd_shard_input_program_factory.hpp"
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/common/constants.hpp"
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::data_movement {

bool is_uneven_nd_sharding(const tt::tt_metal::Shape& tensor_shape, const tt::tt_metal::Shape& shard_shape) {
    if (tensor_shape.volume() == 0) {
        return false;
    }
    // In ND sharding, the tensor and shards may not have the same rank. We may have to adjust the tensor shape before
    // determining if it is unevenly sharded.
    auto [squeezed_tensor_shape, squeezed_shard_shape] =
        tt::tt_metal::detail::squeeze_shape_ranks(tensor_shape, shard_shape);
    TT_FATAL(squeezed_tensor_shape.rank() == squeezed_shard_shape.rank(), "Squeezed tensor and shard ranks must match");

    for (size_t dim = 0; dim < squeezed_shard_shape.rank(); ++dim) {
        TT_FATAL(squeezed_shard_shape[dim] != 0, "Shard dimension cannot be zero");
        if (squeezed_tensor_shape[dim] % squeezed_shard_shape[dim] != 0) {
            return true;
        }
    }
    return false;
}

uint32_t get_pf_type(bool output_is_sharded, const Tensor& tensor) {
    auto* device = tensor.device();
    uint32_t max_l1_size =
        (device->l1_size_per_core() / 2) - device->allocator()->get_base_allocator_addr(HalMemType::L1);
    tt::DataFormat input_cb_data_format = tt::tt_metal::cb_dataformat_for(tensor.dtype());
    uint32_t single_tile_size = tt::tile_size(input_cb_data_format);
    // Determine the max number of tiles that can be in any CB at a given time (1 input CB + 1 output CB = 2 total CBs)
    uint32_t max_tiles_per_cb = max_l1_size / (2 * single_tile_size);

    // TODO : currently multi_core parallelization on column only works for single tile height tensors.
    // Need to debug this to work on wide tensors that are higher than a single tile
    const auto& tile_shape = tensor.tensor_spec().tile().get_tile_shape();
    uint32_t tensor_width = tensor.padded_shape()[-1];
    // tensor_width is 0 for a zero-width input; the height is 0 there in any case.
    uint32_t tensor_height = tensor_width == 0 ? 0 : tensor.physical_volume() / tensor_width;
    uint32_t tile_height = tile_shape[0];
    uint32_t tile_width = tile_shape[1];
    uint32_t num_tiles_per_row = tensor_width / tile_width;
    uint32_t num_tiles_per_col = tensor_height / tile_height;

    // If the input is interleaved and an entire row of tiles can't fit in a CB at once
    if (!tensor.is_sharded() && num_tiles_per_row > max_tiles_per_cb) {
        // If the output is also interleaved and the tensor is only a single tile high, we can
        // parallelize the work column wise. Otherwise the default multi core implementation can't be used,
        // as it processes an entire row of tiles at once.
        if (!output_is_sharded && num_tiles_per_col == 1) {
            return 0;
        }
        return 1;
    }
    return 2;
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {

void UntilizeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor_a = tensor_args.input;
    TT_FATAL(
        !operation_attributes.sub_core_grids.has_value() || operation_attributes.sub_core_grids->num_cores() > 0,
        "sub_core_grids must contain at least one core");

    uint32_t tensor_width = input_tensor_a.padded_shape()[-1];
    // tensor_width is 0 for a zero-width input; the height is 0 there in any case.
    uint32_t tensor_height = tensor_width == 0 ? 0 : input_tensor_a.physical_volume() / tensor_width;

    bool input_is_sharded = input_tensor_a.is_sharded();
    bool output_is_sharded = operation_attributes.output_mem_config.is_sharded();

    BufferType output_buffer_type = operation_attributes.output_mem_config.buffer_type();

    TensorMemoryLayout input_memory_layout = input_tensor_a.memory_config().memory_layout();
    TensorMemoryLayout output_memory_layout = operation_attributes.output_mem_config.memory_layout();

    TT_FATAL(input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to untilize need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands to untilize need to be allocated in buffers on device!");
    TT_FATAL(input_tensor_a.layout() == Layout::TILE, "Can only untilize tile major data");
    // A transposed tile stores each face, and the faces, transposed; the untilize kernels lift the datums out as if it
    // were not, and nothing configures the unpacker for it, so the result would be silently wrong.
    TT_FATAL(
        !input_tensor_a.tensor_spec().tile().get_transpose_within_face() &&
            !input_tensor_a.tensor_spec().tile().get_transpose_of_faces(),
        "{}: transposed tiles are not supported; convert the tensor with ttnn.to_torch on host instead",
        "untilize");

    // Input must be in valid tile layout
    TT_FATAL(tensor_width % TILE_WIDTH == 0, "Width must be evenly divisible into tiles");
    TT_FATAL(tensor_height % TILE_HEIGHT == 0, "Height must be evenly divisible into tiles");

    // Special conditions for sub_core_grids special case
    if (operation_attributes.sub_core_grids.has_value()) {
        TT_FATAL(
            input_memory_layout == TensorMemoryLayout::INTERLEAVED,
            "Input memory layout must be interleaved when sub_core_grid argument provided");
        TT_FATAL(
            output_memory_layout == TensorMemoryLayout::INTERLEAVED,
            "Output memory layout must be interleaved when sub_core_grid argument provided");
        TT_FATAL(
            operation_attributes.use_multicore,
            "sub_core_grid implementation only supported when use_multicore flag argument is set to true");
        // The sub_core_grid factory parallelizes over columns, and its writer derives its tile count
        // from the tensor-wide stick count -- so it only agrees with the reader's per-core tile count
        // when the tensor is one tile row tall. Taller tensors deadlock in the writer's wait_front
        // rather than failing, so reject them here. `get_pf_type` holds the same restriction for the
        // non-sub-core column-parallel factory this one derives from.
        // The restriction protects a kernel that never runs for an empty input - there is no work
        // to parallelize and no program is built - so a height of 0 is allowed through. It can only
        // be 0 when the volume is 0, so this does not loosen anything for a non-empty tensor.
        TT_FATAL(
            tensor_height == 0 || tensor_height == input_tensor_a.tensor_spec().tile().get_tile_shape()[0],
            "sub_core_grid untilize only supports tensors one tile row tall, got height {} with tile height {}",
            tensor_height,
            input_tensor_a.tensor_spec().tile().get_tile_shape()[0]);
    }

    // If input is sharded, then the shard shape must be in multiples of tiles
    if (input_is_sharded) {
        uint32_t input_shard_width;
        uint32_t input_shard_height;
        TT_FATAL(
            input_tensor_a.shard_spec().has_value() || input_tensor_a.nd_shard_spec().has_value(),
            "Input tensor is sharded but no shard spec or nd shard spec is provided");
        if (input_tensor_a.shard_spec().has_value()) {
            std::array<uint32_t, 2> input_shard_shape = input_tensor_a.shard_spec().value().shape;
            input_shard_width = input_shard_shape[1];
            input_shard_height = input_shard_shape[0];
        } else {
            const auto& nd_spec = input_tensor_a.nd_shard_spec().value();
            input_shard_width = nd_spec.shard_shape[-1];
            input_shard_height = nd_spec.shard_shape[-2];
        }
        TT_FATAL(
            input_shard_width % TILE_WIDTH == 0,
            "Input shard width {} must be a multiple of tile width",
            input_shard_width);
        TT_FATAL(
            input_shard_height % TILE_HEIGHT == 0,
            "Input shard height {} must be a multiple of tile height",
            input_shard_height);
    }

    if (output_is_sharded) {
        TT_FATAL(
            operation_attributes.output_mem_config.shard_spec().has_value() ||
                operation_attributes.output_mem_config.nd_shard_spec().has_value(),
            "Output memory config is sharded but no shard spec or nd shard spec is provided");
        uint32_t output_shard_width;

        if (operation_attributes.output_mem_config.shard_spec().has_value()) {
            std::array<uint32_t, 2> output_shard_shape =
                operation_attributes.output_mem_config.shard_spec().value().shape;
            output_shard_width = output_shard_shape[1];
        } else {
            output_shard_width = operation_attributes.output_mem_config.nd_shard_spec().value().shard_shape[-1];
        }

        // Use the effective output element size for alignment checks.
        // Untilize converts BFLOAT8_B inputs to BFLOAT16 outputs, so the element size becomes 2 bytes.
        uint32_t output_element_size_in_bytes = input_tensor_a.element_size();
        if (input_tensor_a.dtype() == tt::tt_metal::DataType::BFLOAT8_B ||
            tt::tt_metal::is_mx(input_tensor_a.dtype())) {
            output_element_size_in_bytes = 2;
        }
        const uint32_t output_row_size_bytes = output_shard_width * output_element_size_in_bytes;
        const uint32_t alignment_requirement = input_tensor_a.device()->allocator()->get_alignment(output_buffer_type);
        TT_FATAL(
            output_row_size_bytes % alignment_requirement == 0,
            "Output shard row size {} bytes must be aligned to {} bytes buffer alignment requirement",
            output_row_size_bytes,
            alignment_requirement);
    }

    // We don't support input or output uneven sharding for the single core implementation
    if (!operation_attributes.use_multicore) {
        // Check if output shard has width less than a tile width
        if (output_is_sharded) {
            uint32_t output_shard_width;
            if (operation_attributes.output_mem_config.shard_spec().has_value()) {
                output_shard_width = operation_attributes.output_mem_config.shard_spec().value().shape[1];
            } else {
                output_shard_width = operation_attributes.output_mem_config.nd_shard_spec().value().shard_shape[-1];
            }
            TT_FATAL(
                output_shard_width % TILE_WIDTH == 0,
                "Output shard width {} must be a multiple of tile width {} for single core implementation",
                output_shard_width,
                TILE_WIDTH);
        }
        // Check for input uneven sharding
        if (input_is_sharded) {
            uint32_t input_shard_width;
            uint32_t input_shard_height;
            TT_FATAL(
                input_tensor_a.shard_spec().has_value() || input_tensor_a.nd_shard_spec().has_value(),
                "Input tensor is sharded but no shard spec or nd shard spec is provided");
            if (input_tensor_a.shard_spec().has_value()) {
                std::array<uint32_t, 2> input_shard_shape = input_tensor_a.shard_spec().value().shape;
                input_shard_width = input_shard_shape[1];
                input_shard_height = input_shard_shape[0];
                TT_FATAL(
                    tensor_width % input_shard_width == 0,
                    "Uneven input shard width {} for tensor width {} not supported for single core implementation",
                    input_shard_width,
                    tensor_width);
                TT_FATAL(
                    tensor_height % input_shard_height == 0,
                    "Uneven input shard height {} for tensor height {} not supported for single core implementation",
                    input_shard_height,
                    tensor_height);
            } else {
                const auto& nd_spec = input_tensor_a.nd_shard_spec().value();
                bool input_is_uneven_sharded = operations::data_movement::is_uneven_nd_sharding(
                    input_tensor_a.padded_shape(), nd_spec.shard_shape);
                TT_FATAL(
                    !input_is_uneven_sharded,
                    "Uneven ND sharding of input tensor is not supported for single core implementation");
            }
        }
        // Check for output uneven sharding
        if (output_is_sharded) {
            uint32_t output_shard_width;
            uint32_t output_shard_height;
            if (operation_attributes.output_mem_config.shard_spec().has_value()) {
                std::array<uint32_t, 2> output_shard_shape =
                    operation_attributes.output_mem_config.shard_spec().value().shape;
                output_shard_width = output_shard_shape[1];
                output_shard_height = output_shard_shape[0];
                TT_FATAL(
                    tensor_width % output_shard_width == 0,
                    "Uneven output shard width {} for tensor width {} not supported for single core implementation",
                    output_shard_width,
                    tensor_width);
                TT_FATAL(
                    tensor_height % output_shard_height == 0,
                    "Uneven output shard height {} for tensor height {} not supported for single core implementation",
                    output_shard_height,
                    tensor_height);
            } else {
                const auto& nd_spec = operation_attributes.output_mem_config.nd_shard_spec().value();
                bool output_is_uneven_sharded = operations::data_movement::is_uneven_nd_sharding(
                    input_tensor_a.padded_shape(), nd_spec.shard_shape);
                TT_FATAL(
                    !output_is_uneven_sharded,
                    "Uneven ND sharding of output tensor is not supported for single core implementation");
            }
        }
    }

    // We don't support output DRAM block sharding
    if (output_memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
        TT_FATAL(output_buffer_type == BufferType::L1, "We don't support DRAM block sharding");
    }
}

namespace {
// The multi-core factory with interleaved input and output derives its per-core rows on device when
// asked to; only that configuration takes the row count at runtime.
bool row_free_configuration(
    const UntilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const UntilizeDeviceOperation::tensor_args_t& tensor_args) {
    if (!operation_attributes.runtime_rows || tensor_args.input.is_sharded() ||
        operation_attributes.output_mem_config.is_sharded()) {
        return false;
    }
    return std::holds_alternative<UntilizeMultiCoreProgramFactory>(
        UntilizeDeviceOperation::select_program_factory(operation_attributes, tensor_args));
}
}  // namespace

void UntilizeDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (!row_free_configuration(operation_attributes, tensor_args)) {
        validate_on_program_cache_miss(operation_attributes, tensor_args);
        return;
    }
    using namespace tt::constants;
    const auto& input_tensor_a = tensor_args.input;
    // The program hash keys the tile's shape, not its transpose flags, so a transposed tile can hit a cached program.
    const auto& tile = input_tensor_a.tensor_spec().tile();
    TT_FATAL(
        !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "{}: transposed tiles are not supported; convert the tensor with ttnn.to_torch on host instead",
        "untilize");
    uint32_t tensor_width = input_tensor_a.padded_shape()[-1];
    uint32_t tensor_height = tensor_width == 0 ? 0 : input_tensor_a.physical_volume() / tensor_width;
    TT_FATAL(tensor_width % TILE_WIDTH == 0, "Width must be evenly divisible into tiles");
    TT_FATAL(tensor_height % TILE_HEIGHT == 0, "Height must be evenly divisible into tiles");
}

ttsl::hash::hash_t UntilizeDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (!row_free_configuration(operation_attributes, tensor_args)) {
        // The block factory's split depends on the L1 free at dispatch, so key on it: a hit must not
        // replay a plan sized for other L1.
        std::optional<ttnn::operations::data_movement::BlockL1Fit> block_fit;
        if (std::holds_alternative<UntilizeMultiCoreBlockProgramFactory>(
                select_program_factory(operation_attributes, tensor_args))) {
            block_fit = UntilizeMultiCoreBlockProgramFactory::block_l1_fit(tensor_args);
        }
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<UntilizeDeviceOperation>, operation_attributes, tensor_args, block_fit);
    }
    return tt::tt_metal::operation::hash_operation<UntilizeDeviceOperation>(
        operation_attributes, ttnn::operations::common::hash_spec_without_rows(tensor_args.input));
}

UntilizeDeviceOperation::spec_return_value_t UntilizeDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor = tensor_args.input;
    DataType output_dtype = ttnn::operations::data_movement::untilize_output_dtype(input_tensor.dtype());

    const auto& logical_shape = input_tensor.logical_shape();
    const auto layout_padded_as = [&](const Shape& padded_shape) {
        return tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            output_dtype,
            PageConfig(Layout::ROW_MAJOR),
            operation_attributes.output_mem_config,
            logical_shape,
            padded_shape);
    };
    const auto output_layout = layout_padded_as(input_tensor.padded_shape());
    // The output keeps the input's tile padding, so a 2D shard spec sized for the logical shape doesn't fit it
    // (#68197). The layout check doesn't know the padding came from untilize, so say so here.
    TT_FATAL(
        tt::tt_metal::can_shape_fits_shard_grid(output_layout, logical_shape) ||
            !tt::tt_metal::can_shape_fits_shard_grid(layout_padded_as(logical_shape), logical_shape),
        "untilize keeps the input's tile padding, so the output's shards must cover its padded shape {} rather than "
        "its logical shape {}; use untilize_with_unpadding for an output without the padding",
        input_tensor.padded_shape(),
        logical_shape);
    return {tt::tt_metal::TensorSpec(logical_shape, output_layout)};
}

UntilizeDeviceOperation::tensor_return_value_t UntilizeDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

UntilizeDeviceOperation::program_factory_t UntilizeDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input;
    const auto& output_tensor = operation_attributes.output_mem_config;

    bool input_is_sharded = input_tensor_a.is_sharded();
    bool output_is_sharded = output_tensor.is_sharded();

    BufferType input_buffer_type = input_tensor_a.memory_config().buffer_type();
    BufferType output_buffer_type = output_tensor.buffer_type();

    TensorMemoryLayout input_memory_layout = input_tensor_a.memory_config().memory_layout();
    TensorMemoryLayout output_memory_layout = output_tensor.memory_layout();

    if (!operation_attributes.use_multicore) {
        // Single core implementation
        return UntilizeSingleCoreProgramFactory{};
    }
    if (operation_attributes.sub_core_grids.has_value()) {
        // If sub_core_grids parameter is provided, use custom sub_core_grid implementation instead
        // of the standard multicore implementation or the block multicore implementation.
        // Note that this implementation does not support sharding, which is enforced in validate().
        return UntilizeMultiCoreSubCoreGridsProgramFactory{};
    }
    if (!operation_attributes.enough_space_height && !input_is_sharded && !output_is_sharded) {
        // Optimized special case implementation, only supported when neither input or output is sharded
        return UntilizeMultiCoreBlockProgramFactory{};
    }
    if (input_is_sharded && output_is_sharded && input_buffer_type == BufferType::L1 &&
        output_buffer_type == BufferType::L1 && input_memory_layout == output_memory_layout) {
        // Optimized special case: both input and output are sharded in L1 with identical specs.
        // The identical factories use backed CBs (zero-copy) which work correctly with pack_untilize.
        bool identical_shard_specs = false;
        identical_shard_specs |= input_tensor_a.shard_spec().has_value() && output_tensor.shard_spec().has_value() &&
                                 input_tensor_a.shard_spec().value() == output_tensor.shard_spec().value();
        if (identical_shard_specs) {
            return UntilizeMultiCoreInputAndOutputShardTypeAndShardSpecIdenticalProgramFactory{};
        }
        identical_shard_specs |= input_tensor_a.nd_shard_spec().has_value() &&
                                 output_tensor.nd_shard_spec().has_value() &&
                                 input_tensor_a.nd_shard_spec().value() == output_tensor.nd_shard_spec().value();
        // The ND-identical factory is a Gen1 (ProgramDescriptor / DataMovementKernel) zero-copy path not
        // ported to Quasar; on Quasar fall through to the general ND-shard-input factory (ported, non
        // zero-copy) selected below.
        if (identical_shard_specs && input_tensor_a.device()->arch() != tt::ARCH::QUASAR) {
            return UntilizeMultiCoreInputAndOutputNDShardTypeAndShardSpecIdenticalProgramFactory{};
        }
    }

    uint32_t tensor_width = input_tensor_a.padded_shape()[-1];
    // tensor_width is 0 for a zero-width input; the height is 0 there in any case.
    uint32_t tensor_height = tensor_width == 0 ? 0 : input_tensor_a.physical_volume() / tensor_width;

    const auto& tile_shape = input_tensor_a.tensor_spec().tile().get_tile_shape();
    uint32_t tile_height = tile_shape[0];
    uint32_t tile_width = tile_shape[1];

    uint32_t num_tiles_per_row = tensor_width / tile_width;
    uint32_t num_tiles_per_col = tensor_height / tile_height;

    auto grid_size = input_tensor_a.device()->compute_with_storage_grid_size();

    size_t grid_area = grid_size.x * grid_size.y;
    auto [num_compute_cores, nblocks_per_core] = compute_ncores(grid_area, num_tiles_per_col);

    constexpr uint32_t threshold_row_block = 32;
    if (!input_is_sharded and !output_is_sharded) {
        if (num_tiles_per_row > threshold_row_block and
            (num_tiles_per_col > threshold_row_block or num_tiles_per_row > num_tiles_per_col)) {
            uint32_t num_blocks_block = (input_tensor_a.padded_shape()[-1] * input_tensor_a.padded_shape()[-2]) /
                                        (tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH);
            auto ncores_wh = compute_ncores_wh(grid_area, num_blocks_block, num_tiles_per_row, num_tiles_per_col);
            if (num_compute_cores < ncores_wh.ncores) {
                return UntilizeMultiCoreBlockProgramFactory{};
            }
        }
    }
    // TODO : currently multi_core parallelization on column only works for single tile height tensors.
    // Need to debug this to work on wide tensors that are higher than a single tile
    auto pf_option = ttnn::operations::data_movement::get_pf_type(output_is_sharded, input_tensor_a);
    if (pf_option == 0) {
        return UntilizeMultiCoreParallelizeColumnProgramFactory{};
    }
    if (pf_option == 1) {
        // get_pf_type only returns 1 for interleaved input, so the block factory (interleaved only) applies
        // unless the output is sharded, or no block split fits in L1 (very tall tensors on a small grid).
        // Those two cases still run on a single core.
        if (!output_is_sharded) {
            const auto fit = UntilizeMultiCoreBlockProgramFactory::block_l1_fit(tensor_args);
            if (!fit.limited || fit.sizes.has_value()) {
                return UntilizeMultiCoreBlockProgramFactory{};
            }
        }
        return UntilizeSingleCoreProgramFactory{};
    }

    if (input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::ND_SHARDED) {
        return UntilizeMultiCoreNDShardInputProgramFactory{};
    }
    // default multi core implementation, non ND-sharded input
    return UntilizeMultiCoreProgramFactory{};
}

tt::tt_metal::operation::OpPerformanceModelGeneral<UntilizeDeviceOperation::tensor_return_value_t>
UntilizeDeviceOperation::create_op_performance_model(
    const UntilizeDeviceOperation::operation_attributes_t& /*op_attr*/,
    const UntilizeDeviceOperation::tensor_args_t& inputs,
    tensor_return_value_t& output) {
    const auto& input_tensor = inputs.input;
    const auto& output_tensor = output;
    uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
    uint32_t tile_height = input_tensor.tensor_spec().tile().get_height();
    uint32_t num_tiles = static_cast<uint32_t>(input_tensor.physical_volume() / (tile_width * tile_height));
    int compute_cycles = 0;
    const int max_tiles_per_row = 8;
    const int latency_untilize = 390;      // measured latency for untilize_block
    const int latency_pack_untilize = 80;  // measured latency for pack_untilize_block
    if (std::ceil(static_cast<float>(input_tensor.padded_shape()[-1]) / static_cast<float>(tile_width)) <=
        max_tiles_per_row) {
        compute_cycles = num_tiles * latency_pack_untilize;
    } else {
        compute_cycles = num_tiles * latency_untilize;
    }

    int ideal_dev_clock_cycles =
        ttnn::operations::data_movement::common_tm_bw_model(input_tensor, output_tensor, false, compute_cycles);
    tt::tt_metal::operation::OpPerformanceModelGeneral<UntilizeDeviceOperation::tensor_return_value_t> result(
        {input_tensor}, output_tensor, ideal_dev_clock_cycles);
    return result;
}

Tensor untilize(
    const Tensor& input,
    tt::tt_metal::MemoryConfig output_mem_config,
    bool use_multicore,
    bool fp32_dest_acc_en,
    std::optional<CoreRangeSet> sub_core_grids,
    bool enough_space_height,
    uint32_t pf_type,
    bool runtime_rows) {
    return ttnn::device_operation::launch<UntilizeDeviceOperation>(
        UntilizeOperationAttributes{
            .output_mem_config = std::move(output_mem_config),
            .use_multicore = use_multicore,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .sub_core_grids = std::move(sub_core_grids),
            .enough_space_height = enough_space_height,
            .pf_type = pf_type,
            .runtime_rows = runtime_rows},
        UntilizeTensorArgs{.input = input});
}

}  // namespace ttnn::prim
