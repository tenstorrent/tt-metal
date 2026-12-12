// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/slice/device/slice_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/operations/experimental/quasar/slice/device/slice_program_factory_rm.hpp"
#include "ttnn/operations/experimental/quasar/slice/device/slice_program_factory_rm_sharded.hpp"
#include "ttnn/operations/experimental/quasar/slice/device/slice_program_factory_rm_stride.hpp"
#include "ttnn/operations/experimental/quasar/slice/device/slice_program_factory_tile.hpp"
#include "ttnn/operations/experimental/quasar/slice/device/slice_program_factory_tile_tensor_args.hpp"
#include "ttnn/operations/data_movement/transpose/device/transpose_utils.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::experimental::quasar {

inline __attribute__((always_inline)) uint32_t get_upper_dims_compressed(const ttnn::Shape& shape) {
    return std::accumulate(shape.cbegin(), shape.cend() - 2, 1, std::multiplies<uint32_t>{});
}

inline __attribute__((always_inline)) uint32_t
get_upper_start_offset(const ttnn::Shape& shape, Layout layout, const ttnn::Shape& slice_start) {
    // offset for every dim except last 2
    // 64-bit: shape.volume() (element count) overflows uint32 for tensors > 4 GB. (Port of ed33d897725.)
    uint64_t start_offset = 0;

    uint64_t num_pages = shape.volume();
    if (layout == Layout::TILE) {
        num_pages /= tt::constants::TILE_HW;
    } else {
        uint32_t page_width = shape[-1];
        num_pages /= page_width;
    }

    for (uint32_t dim_outer = 0; dim_outer < shape.rank() - 2; dim_outer++) {
        uint64_t compressed_dims = 1;
        for (uint32_t dim_inner = 0; dim_inner <= dim_outer; dim_inner++) {
            compressed_dims *= shape[dim_inner];
        }
        start_offset += (num_pages / compressed_dims) * slice_start[dim_outer];
    }
    return static_cast<uint32_t>(start_offset);  // page index, fits uint32
}

inline __attribute__((always_inline)) uint32_t
get_upper_start_offset(const Tensor& tensor, const ttnn::Shape& slice_start) {
    return get_upper_start_offset(tensor.padded_shape(), tensor.layout(), slice_start);
}

// Returns the start offset for a tiled tensor, given the input tensor and the slice start shape.
// If round_up is true, and the slice_start is not aligned to a tile boundary, it will round up to the next tile.
uint32_t get_tiled_start_offset(const ttnn::Shape& input_shape, const ttnn::Shape& slice_start, bool round_up) {
    using namespace tt::constants;
    uint32_t num_input_pages = input_shape.volume() / (TILE_HW);
    uint32_t upper_dims_compressed = get_upper_dims_compressed(input_shape);
    uint32_t num_pages_width = num_input_pages / (upper_dims_compressed * tt::div_up(input_shape[-2], TILE_HEIGHT));

    // offset for every dim except last 2
    uint32_t start_offset = get_upper_start_offset(input_shape, Layout::TILE, slice_start);

    if (round_up) {
        start_offset +=
            tt::div_up(slice_start[-2], TILE_HEIGHT) * num_pages_width + tt::div_up(slice_start[-1], TILE_WIDTH);
    } else {
        start_offset += slice_start[-2] / TILE_HEIGHT * num_pages_width + slice_start[-1] / TILE_WIDTH;
    }
    return start_offset;
}

uint32_t get_tiled_start_offset(const Tensor& input_tensor, const ttnn::Shape& slice_start, bool round_up) {
    const auto& shape = input_tensor.padded_shape();
    return get_tiled_start_offset(shape, slice_start, round_up);
}

uint32_t get_rm_start_offset(const Tensor& tensor, const ttnn::Shape& slice_start) {
    uint32_t start_offset = 0;

    if (tensor.padded_shape().rank() >= 2) {
        start_offset = get_upper_start_offset(tensor, slice_start);
        start_offset += slice_start[-2];
    }

    return start_offset;
}

void validate_contiguous_nd_output_spec(const tt::tt_metal::TensorSpec& output_spec) {
    const auto& output_nd_shard_spec = output_spec.memory_config().nd_shard_spec();
    if (!output_nd_shard_spec.has_value() ||
        output_nd_shard_spec->shard_distribution_strategy != tt::tt_metal::ShardDistributionStrategy::CONTIGUOUS_1D ||
        output_spec.logical_shape().volume() == 0) {
        return;
    }
    // The allocator only enforces this in compute_page_mapping, which the slice kernels never call, so an
    // invalid output spec would otherwise reach the device and hang it.
    const auto distribution = output_spec.compute_buffer_sharding_args().buffer_distribution_spec();
    TT_FATAL(
        distribution.has_value() && distribution->num_shards() % distribution->num_cores() == 0,
        "Slice output ND shard spec {} is CONTIGUOUS_1D but splits the output shape {} into {} shard(s), which is "
        "not a multiple of its {} core(s). Pass a memory_config that fits the sliced shape, or omit memory_config "
        "to derive one from the input.",
        *output_nd_shard_spec,
        output_spec.logical_shape(),
        distribution.has_value() ? distribution->num_shards() : 0,
        distribution.has_value() ? distribution->num_cores() : 0);
}

}  // namespace ttnn::operations::experimental::quasar

namespace ttnn::prim::qsr {

void SliceDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const bool has_step = std::any_of(args.step.cbegin(), args.step.cend(), [](uint32_t s) { return s != 1; });
    TT_FATAL(tensor_args.input.storage_type() == StorageType::DEVICE, "Operands to unpad need to be on device!");
    TT_FATAL(tensor_args.input.is_allocated(), "Operands to unpad need to be allocated in buffers on device!");
    TT_FATAL(
        tensor_args.input.layout() == Layout::TILE || tensor_args.input.layout() == Layout::ROW_MAJOR,
        "Input tensor layout must be TILE or ROW_MAJOR but got {}",
        tensor_args.input.layout());
    TT_FATAL(
        tensor_args.input.padded_shape().rank() == args.slice_start.rank() &&
            args.slice_start.rank() == args.slice_end.rank(),
        "Input tensor rank ({}), slice start rank ({}), and slice end rank ({}) must all be equal",
        tensor_args.input.padded_shape().rank(),
        args.slice_start.rank(),
        args.slice_end.rank());
    for (uint32_t i = 0; i < tensor_args.input.padded_shape().rank(); i++) {
        TT_FATAL(
            args.slice_start[i] < tensor_args.input.padded_shape()[i],
            "Slice start[{}] ({}) must be less than input tensor shape[{}] ({})",
            i,
            args.slice_start[i],
            i,
            tensor_args.input.padded_shape()[i]);
        TT_FATAL(
            args.slice_end[i] <= tensor_args.input.padded_shape()[i],
            "Ends {} must be less than or equal to the shape of the tensor {}",
            args.slice_end[i],
            tensor_args.input.padded_shape()[i]);
        // Check if start shape is <= end shape
        TT_FATAL(
            args.slice_start[i] <= args.slice_end[i],
            "Slice start[{}] ({}) must be <= slice end[{}] ({})",
            i,
            args.slice_start[i],
            i,
            args.slice_end[i]);
    }
    if (tensor_args.preallocated_output.has_value()) {
        const auto spec_required = compute_output_specs(args, tensor_args);
        const auto& out_tensor = tensor_args.preallocated_output.value();
        // Padded, not logical: quasar::slice pads the tile-path ends up to a tile boundary before
        // calling here and views the result back down afterwards, so the caller's tensor legitimately
        // carries a smaller logical shape than the spec. That licence is tile-only; see below.
        TT_FATAL(
            out_tensor.padded_shape() == spec_required.padded_shape(),
            "The preallocated output tensor needs a padded shape of {}, however it is {}",
            spec_required.padded_shape(),
            out_tensor.padded_shape());
        // Row-major ends are passed through unpadded, and a sharded output's alignment is its shard
        // width, so padded equality does not imply logical equality. SliceRmShardedProgramFactory sizes
        // each row's copy from output.logical_shape()[-1].
        if (tensor_args.input.layout() == Layout::ROW_MAJOR) {
            TT_FATAL(
                out_tensor.logical_shape() == spec_required.logical_shape(),
                "The preallocated output tensor needs a logical shape of {}, however it is {}",
                spec_required.logical_shape(),
                out_tensor.logical_shape());
        }
        // create_output_tensors hands the program the caller's tensor verbatim, so the destination's
        // dtype, page_config, memory_config and alignment must be what the factories were built against.
        TT_FATAL(
            out_tensor.tensor_spec().tensor_layout() == spec_required.tensor_layout(),
            "The preallocated output tensor needs a layout of {}, however it is {}",
            spec_required.tensor_layout(),
            out_tensor.tensor_spec().tensor_layout());
    }
    const auto output_spec = compute_output_specs(args, tensor_args);
    ttnn::operations::experimental::quasar::validate_contiguous_nd_output_spec(output_spec);
    const auto& output_tensor_shape = output_spec.logical_shape();
    if (has_step) {  // if all ones modify before passing in to function
        TT_FATAL(
            tensor_args.input.layout() == Layout::ROW_MAJOR, "Strided slice is only supported for row major layout");
        // Strided + sharded is natively supported: reader/writer kernels route per-row NOC calls
        // through noc_async_*_sharded, which handles cross-shard splitting transparently.
        TT_FATAL(
            args.step.size() == args.slice_end.rank(),
            "Number of steps {} must match number of ends/starts {}",
            args.step.size(),
            args.slice_end.rank());
    }
    if (tensor_args.input.layout() == Layout::TILE) {
        TT_FATAL(
            tensor_args.input.physical_volume() % TILE_HW == 0,
            "Input tensor physical volume ({}) must be divisible by TILE_HW ({})",
            tensor_args.input.physical_volume(),
            TILE_HW);
        TT_FATAL(
            (output_tensor_shape[-2] % TILE_HEIGHT == 0) && (args.slice_start[-2] % TILE_HEIGHT == 0),
            "Can only slice tilized tensor with height begin index aligned to tiles");
        TT_FATAL(
            (output_tensor_shape[-1] % TILE_WIDTH == 0) && (args.slice_start[-1] % TILE_WIDTH == 0),
            "Can only slice tilized tensor with width begin index aligned to tiles");
    }
}

SliceDeviceOperation::spec_return_value_t SliceDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    ttsl::SmallVector<uint32_t> out_shape(input_tensor.logical_shape().rank());

    if (args.use_tensor_args) {
        TT_FATAL(
            args.slice_dim.has_value() && args.num_devices.has_value(),
            "slice_dim and num_devices must be provided for tensor args path");

        uint32_t slice_dimension = args.slice_dim.value();
        uint32_t num_parts = args.num_devices.value();

        for (uint32_t i = 0; i < out_shape.size(); i++) {
            out_shape[i] = input_tensor.logical_shape()[i];
        }
        TT_FATAL(
            slice_dimension < out_shape.size(),
            "slice_dim ({}) must be less than tensor rank ({})",
            slice_dimension,
            out_shape.size());

        uint32_t original_size = out_shape[slice_dimension];
        uint32_t slice_size = original_size / num_parts;

        TT_FATAL(
            original_size % num_parts == 0,
            "Input dimension {} (size={}) must be evenly divisible by num_devices ({})",
            slice_dimension,
            original_size,
            num_parts);

        out_shape[slice_dimension] = slice_size;
    } else {
        // Regular path using slice_start, slice_end, step
        auto output_dim_i = [&args](size_t i) {
            // args.step is unsigned, so this only rejects 0 (the divide-by-zero); sign is checked in quasar::slice.
            TT_FATAL(args.step[i] != 0, "Step({}) must be non-zero", i);
            return (args.slice_end[i] - args.slice_start[i] + args.step[i] - 1) / args.step[i];
        };
        for (uint32_t i = 0; i < out_shape.size(); i++) {
            out_shape[i] = output_dim_i(i);
        }
    }
    ttnn::Shape output_tensor_shape(std::move(out_shape));

    // Synthesize shard spec for sharded-no-spec output: scale from input spec when layouts match,
    // else fall back to generate_transpose_shard_spec for a fresh full-grid spec. A true ND config
    // (e.g. CONTIGUOUS_1D) is already fully described by its nd_shard_spec and has no legacy equivalent.
    auto output_mem_config = args.output_mem_config;
    if (output_mem_config.is_sharded() && !output_mem_config.shard_spec().has_value() &&
        !output_mem_config.nd_shard_spec().has_value()) {
        std::optional<tt::tt_metal::ShardSpec> derived;
        if (input_tensor.is_sharded() && input_tensor.memory_config().shard_spec().has_value() &&
            input_tensor.memory_config().memory_layout() == output_mem_config.memory_layout() &&
            input_tensor.memory_config().buffer_type() == output_mem_config.buffer_type() &&
            input_tensor.logical_shape().rank() == output_tensor_shape.rank()) {
            auto adjusted = ttnn::operations::data_movement::transpose::adjust_shard_spec_to_shape(
                *input_tensor.memory_config().shard_spec(), input_tensor.logical_shape(), output_tensor_shape);
            if (adjusted.has_value()) {
                // TILE factories require tile-aligned shards; sub-tile results from
                // adjust_shard_spec_to_shape fall through to generate_transpose_shard_spec.
                const bool tile_layout = input_tensor.layout() == Layout::TILE;
                const bool tile_aligned = adjusted->shape[0] % tt::constants::TILE_HEIGHT == 0 &&
                                          adjusted->shape[1] % tt::constants::TILE_WIDTH == 0;
                if (!tile_layout || tile_aligned) {
                    derived = std::move(adjusted);
                }
            }
        }
        if (!derived.has_value()) {
            derived = ttnn::operations::data_movement::transpose::generate_transpose_shard_spec(
                input_tensor, output_tensor_shape, output_mem_config.memory_layout(), output_mem_config.buffer_type());
        }
        output_mem_config =
            tt::tt_metal::MemoryConfig(output_mem_config.memory_layout(), output_mem_config.buffer_type(), derived);
    }

    return tt::tt_metal::TensorSpec(
        output_tensor_shape,
        tt::tt_metal::TensorLayout(input_tensor.dtype(), PageConfig(input_tensor.layout()), output_mem_config));
}

Tensor SliceDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }

    const auto& input = tensor_args.input;
    const auto output_spec = compute_output_specs(args, tensor_args);

    return create_device_tensor(output_spec, input.device());
}

SliceDeviceOperation::program_factory_t SliceDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;

    if (args.use_tensor_args) {
        return SliceTileTensorArgsProgramFactory{};
    }

    // Check if we have step != 1
    bool has_step = std::any_of(args.step.cbegin(), args.step.cend(), [](uint32_t s) { return s != 1; });

    if (input.layout() == Layout::ROW_MAJOR) {
        // Misaligned W-begin needs SliceRmProgramFactory's tt_memmove fixup (issue #50714).
        const uint32_t begins_bytes_last =
            args.slice_start.rank() > 0 ? args.slice_start[-1] * input.element_size() : 0u;
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(*input.device()).node_local_mem_alignment();
        const bool w_begin_aligned = (begins_bytes_last % l1_alignment) == 0;
        const bool height_sharded_in_out_no_step =
            input.is_sharded() &&
            input.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
            args.output_mem_config.is_sharded() &&
            args.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED && !has_step &&
            w_begin_aligned;
        if (height_sharded_in_out_no_step) {
            return SliceRmShardedProgramFactory{};
        }
        if (has_step) {
            return SliceRmStrideProgramFactory{};
        }
        return SliceRmProgramFactory{};
    }
    // Layout::TILE — TensorAccessor at tile granularity handles all sharded buffer types natively.
    return SliceTileProgramFactory{};
}

// Port of tt-metal e517beb3f41 (#47602): the default program hash (boost::hash_combine style) has weak
// distribution for small-integer shape sequences, causing false cache hits when shapes differ but
// collide -> TT_FATAL on back-to-back slices with differing shapes. Mix in full input/output specs and
// slice params so distinct invocations get distinct keys.
ttsl::hash::hash_t SliceDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto factory = select_program_factory(operation_attributes, tensor_args);
    auto hash = tt::tt_metal::operation::hash_operation<SliceDeviceOperation>(
        operation_attributes.slice_start,
        operation_attributes.slice_end,
        operation_attributes.step,
        operation_attributes.use_tensor_args,
        operation_attributes.slice_dim,
        operation_attributes.num_devices,
        operation_attributes.output_mem_config,
        operation_attributes.sub_core_grids,
        factory.index(),
        tensor_args.start_tensor.has_value(),
        tensor_args.end_tensor.has_value());

    const auto& input = tensor_args.input;
    hash = ttsl::hash::hash_objects(
        hash,
        input.logical_shape().rank(),
        input.logical_shape(),
        input.padded_shape(),
        input.layout(),
        input.dtype(),
        input.memory_config());

    if (tensor_args.start_tensor.has_value()) {
        const auto& st = tensor_args.start_tensor.value();
        hash = ttsl::hash::hash_objects(
            hash,
            st.logical_shape().rank(),
            st.logical_shape(),
            st.padded_shape(),
            st.layout(),
            st.dtype(),
            st.memory_config());
    }

    // SliceTileTensorArgsProgramFactory gives the end tensor its own TensorAccessorArgs in the reader's
    // compile-time args, so its memory config picks the bank table and cannot be refreshed on a hit.
    if (tensor_args.end_tensor.has_value()) {
        const auto& et = tensor_args.end_tensor.value();
        hash = ttsl::hash::hash_objects(
            hash,
            et.logical_shape().rank(),
            et.logical_shape(),
            et.padded_shape(),
            et.layout(),
            et.dtype(),
            et.memory_config());
    }

    const auto output_spec = compute_output_specs(operation_attributes, tensor_args);
    hash = ttsl::hash::hash_objects(
        hash,
        output_spec.logical_shape().rank(),
        output_spec.logical_shape(),
        output_spec.padded_shape(),
        output_spec.layout(),
        output_spec.data_type(),
        output_spec.memory_config());

    return hash;
}

tt::tt_metal::operation::OpPerformanceModelGeneral<SliceDeviceOperation::tensor_return_value_t>
SliceDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args, const Tensor& output) {
    const auto& input_tensor = tensor_args.input;
    const auto& output_tensor = output;
    int ideal_dev_clock_cycles = ttnn::operations::data_movement::common_tm_bw_model(input_tensor, output_tensor, true);
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {input_tensor}, {output}, ideal_dev_clock_cycles);
    return result;
}

SliceDeviceOperation::tensor_return_value_t slice(
    const Tensor& input,
    const ttnn::Shape& slice_start,
    const ttnn::Shape& slice_end,
    const ttnn::Shape& step,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    bool use_tensor_args,
    std::optional<Tensor> start_tensor,
    std::optional<Tensor> end_tensor,
    const std::optional<uint32_t>& slice_dim,
    const std::optional<uint32_t>& num_devices,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<Tensor>& preallocated_output) {
    using OperationType = ttnn::prim::qsr::SliceDeviceOperation;
    const auto attributes = [&](const tt::tt_metal::MemoryConfig& mem_config) {
        return OperationType::operation_attributes_t{
            slice_start, slice_end, step, mem_config, use_tensor_args, slice_dim, num_devices, sub_core_grids};
    };
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input,
        output_mem_config,
        preallocated_output,
        [&] {
            return OperationType::compute_output_specs(
                attributes(output_mem_config),
                OperationType::tensor_args_t{input, start_tensor, end_tensor, preallocated_output});
        },
        [&](const Tensor& launch_input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            return ttnn::device_operation::launch<OperationType>(
                attributes(explicit_mem_config.value_or(output_mem_config)),
                OperationType::tensor_args_t{
                    launch_input,
                    start_tensor,
                    end_tensor,
                    explicit_mem_config.has_value() ? std::nullopt : preallocated_output});
        });
}
}  // namespace ttnn::prim::qsr
