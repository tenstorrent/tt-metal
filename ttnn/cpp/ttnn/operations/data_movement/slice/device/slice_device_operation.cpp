// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/common/synthesize_output_shard_spec.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

#include "ttnn/operations/data_movement/slice/device/slice_program_factory_rm.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_rm_sharded.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_rm_stride.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_tile.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_tile_tensor_args.hpp"
#include "ttnn/operations/data_movement/transpose/device/transpose_utils.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::data_movement {

inline __attribute__((always_inline)) uint32_t get_upper_dims_compressed(const ttnn::Shape& shape) {
    return std::accumulate(shape.cbegin(), shape.cend() - 2, 1, std::multiplies<uint32_t>{});
}

inline __attribute__((always_inline)) uint32_t
get_upper_start_offset(const ttnn::Shape& shape, Layout layout, const ttnn::Shape& slice_start) {
    // offset for every dim except last 2
    // 64-bit: shape.volume() (element count) overflows uint32 for tensors > 4 GB.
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

tt::DataFormat get_slice_dfb_data_format(tt::tt_metal::DataType dtype, tt::ARCH arch) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    // Quasar rejects UInt16 and UInt32 as DFB formats.
    if (arch == tt::ARCH::QUASAR) {
        if (format == tt::DataFormat::UInt16) {
            return tt::DataFormat::RawUInt16;
        }
        if (format == tt::DataFormat::UInt32) {
            return tt::DataFormat::RawUInt32;
        }
    }
    return format;
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {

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
    // use_tensor_args unconditionally selects SliceTileTensorArgsProgramFactory, which counts work as
    // output.physical_volume() / TILE_HW and sizes its CBs with tile_size(). The public slice() entry
    // point already refuses to take this path for a non-TILE input, but ttnn::prim::slice is callable
    // directly, so re-check it here where the factory is actually chosen.
    TT_FATAL(
        !args.use_tensor_args || tensor_args.input.layout() == Layout::TILE,
        "Tensor-args slice does not currently support non-TILE inputs, but got {} layout",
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
        // Padded, not logical: ttnn::slice pads the tile-path ends up to a tile boundary before
        // calling here and views the result back down afterwards, so the caller's tensor legitimately
        // carries a smaller logical shape than the spec. That licence is tile-only; see below.
        TT_FATAL(
            out_tensor.padded_shape() == spec_required.padded_shape(),
            "The preallocated output tensor needs a padded shape of {}, however it is {}",
            spec_required.padded_shape(),
            out_tensor.padded_shape());
        // Row-major ends are passed through unpadded, so here the caller's logical shape has to match
        // exactly too, and padded-versus-padded does not imply it: a sharded output's alignment is its
        // shard width, so any logical width in the same shard column pads to the same value.
        // SliceRmShardedProgramFactory sizes each row's copy from output.logical_shape()[-1] -- the one
        // place any factory reads the logical shape -- so a short one there copies part of every row
        // and leaves the remainder untouched, with no error.
        if (tensor_args.input.layout() == Layout::ROW_MAJOR) {
            TT_FATAL(
                out_tensor.logical_shape() == spec_required.logical_shape(),
                "The preallocated output tensor needs a logical shape of {}, however it is {}",
                spec_required.logical_shape(),
                out_tensor.logical_shape());
        }
        // create_output_tensors hands the program the caller's tensor verbatim, so the destination's
        // page geometry has to be what the factories were built against. One comparison covers dtype,
        // page_config, memory_config and alignment — including the fields compute_program_hash omits.
        // page_config is the load-bearing one: the writer's TensorAccessorArgs bakes the destination's
        // aligned page size in as a compile-time word, and for a tile-paged buffer that size is
        // tile.get_tile_size(dtype), so two outputs differing only in tile would share one program
        // whose writer addresses the wrong page offsets. A mismatch here is a caller error in every
        // case, so reject it rather than key on it.
        TT_FATAL(
            out_tensor.tensor_spec().tensor_layout() == spec_required.tensor_layout(),
            "The preallocated output tensor needs a layout of {}, however it is {}",
            spec_required.tensor_layout(),
            out_tensor.tensor_spec().tensor_layout());
    }
    const auto output_spec = compute_output_specs(args, tensor_args);
    // noc_async_{read,write}_sharded walks a rank-1 ND spec one aligned page at a time, so a shard whose payload is
    // not alignment-sized would have its padding read as data (or real data skipped) once a transfer goes past the
    // shard's payload. Reject sub-aligned rank-1 shards unless every transfer provably stays inside the payload:
    //  - rank-1, unstrided tensor: the helper sees one row addressed by byte offset, and reader and writer both end
    //    at end_bytes, so the transfer is exact iff end_bytes <= shard_bytes (the first page's payload; the bytes
    //    up to the aligned page are padding).
    //  - higher rank with a shard exactly one row wide: the page is the whole row and every per-row transfer ends
    //    inside it, so the early return never leaves its page.
    // Strided rank-1 slices and shards narrower than the row stay rejected.
    if (tensor_args.input.layout() == Layout::ROW_MAJOR && output_spec.logical_shape().volume() != 0) {
        const bool rank1_unstrided = tensor_args.input.padded_shape().rank() == 1 && !has_step;
        const uint32_t element_size = tensor_args.input.element_size();
        const auto props = tt::tt_metal::experimental::get_device_properties(*tensor_args.input.device());
        const auto check_rank1_nd_shard_aligned = [&](const tt::tt_metal::MemoryConfig& mc,
                                                      const ttnn::Shape& padded_shape,
                                                      const char* which,
                                                      const uint32_t end_elements) {
            const auto& nd = mc.nd_shard_spec();
            if (!nd.has_value() || nd->shard_shape.rank() != 1) {
                return;
            }
            const uint32_t alignment = props.alignment(mc.buffer_type());
            const uint32_t shard_bytes = nd->shard_shape[0] * element_size;
            if (shard_bytes % alignment == 0) {
                return;
            }
            if (padded_shape.rank() > 1 && nd->shard_shape[0] == padded_shape[-1]) {
                return;
            }
            if (rank1_unstrided && end_elements * element_size <= shard_bytes) {
                return;
            }
            TT_FATAL(
                false,
                "Slice {} is ND-sharded with rank-1 shard shape {} ({} bytes), which is not a multiple of the {}-byte "
                "buffer alignment, and the slice reaches past the shard's payload. Use a shard size whose byte size "
                "is aligned.",
                which,
                nd->shard_shape,
                shard_bytes,
                alignment);
        };
        // The input is read up to its slice end; the output is written from offset 0 up to its length.
        const uint32_t input_end = rank1_unstrided ? args.slice_end[0] : 0;
        const uint32_t output_end = rank1_unstrided ? args.slice_end[0] - args.slice_start[0] : 0;
        check_rank1_nd_shard_aligned(
            tensor_args.input.memory_config(), tensor_args.input.padded_shape(), "input", input_end);
        check_rank1_nd_shard_aligned(output_spec.memory_config(), output_spec.padded_shape(), "output", output_end);
    }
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
        // Both tile factories derive their page sizes and tile counts from the architectural 32x32
        // constants, and the tile is absent from compute_program_hash, so a non-standard tile would
        // both compile a mis-sized program and alias onto a cached 32x32 one.
        const auto tile = tensor_args.input.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH,
            "slice does not currently support tiles other than 32x32, got {}x{}",
            tile.get_height(),
            tile.get_width());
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
        TT_FATAL(num_parts > 0, "num_devices must be greater than 0");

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
            // args.step is unsigned, so this only rejects 0 (the divide-by-zero); sign is checked in ttnn::slice.
            TT_FATAL(args.step[i] != 0, "Step({}) must be non-zero", i);
            return (args.slice_end[i] - args.slice_start[i] + args.step[i] - 1) / args.step[i];
        };
        for (uint32_t i = 0; i < out_shape.size(); i++) {
            out_shape[i] = output_dim_i(i);
        }
    }
    ttnn::Shape output_tensor_shape(std::move(out_shape));

    // Synthesize shard spec for sharded-no-spec output: scale from input spec when layouts match,
    // else fall back to generate_transpose_shard_spec for a freshly synthesized spec.
    auto output_mem_config = args.output_mem_config;
    // Only an output config that was defaulted from the input may be rescaled; an explicitly supplied
    // config is honored verbatim even if it happens to equal the input's.
    if (args.output_mem_config_inherited &&
        output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED &&
        !output_mem_config.shard_spec().has_value() && output_mem_config.nd_shard_spec().has_value() &&
        input_tensor.padded_shape().rank() == output_tensor_shape.rank()) {
        // True ND sharding (e.g. CONTIGUOUS_1D): rescale the shard shape to the sliced output instead
        // of falling through to generate_transpose_shard_spec, which knows nothing of ND distribution.
        // (Issue #46954)
        const auto& nd_shard_spec_val = output_mem_config.nd_shard_spec().value();
        const auto& input_padded_shape = input_tensor.padded_shape();
        if (nd_shard_spec_val.shard_shape.rank() <= output_tensor_shape.rank()) {
            auto new_nd_spec = ttnn::operations::data_movement::common::rescale_nd_shard_spec_for_output(
                nd_shard_spec_val,
                input_padded_shape,
                output_tensor_shape,
                input_tensor.dtype(),
                PageConfig(input_tensor.layout(), input_tensor.tensor_spec().tile()),
                output_mem_config.buffer_type());
            output_mem_config = MemoryConfig(output_mem_config.buffer_type(), new_nd_spec);
            tt::tt_metal::experimental::range_lockstep_allocation::set_range_lockstep_allocation(
                output_mem_config,
                tt::tt_metal::experimental::range_lockstep_allocation::is_range_lockstep_allocation(
                    args.output_mem_config));
        }
    }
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

    auto output_spec = tt::tt_metal::TensorSpec(
        output_tensor_shape,
        tt::tt_metal::TensorLayout(input_tensor.dtype(), PageConfig(input_tensor.layout()), output_mem_config));

    // Creating the output buffer would also reject a CONTIGUOUS_1D spec whose shard count isn't a multiple of its
    // nodes. Checking here first gives an error that names slice and says how to fix memory_config.
    const auto& output_nd_shard_spec = output_spec.memory_config().nd_shard_spec();
    if (output_nd_shard_spec.has_value() &&
        output_nd_shard_spec->shard_distribution_strategy == tt::tt_metal::ShardDistributionStrategy::CONTIGUOUS_1D &&
        output_spec.logical_shape().volume() != 0) {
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
    return output_spec;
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

    if (slice_rm_by_pages(args, tensor_args)) {
        return SliceRmPagesProgramFactory{};
    }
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

ttsl::hash::hash_t SliceDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Default hash has weak distribution for small-integer shape sequences (boost::hash_combine
    // style), causing false cache hits when shapes differ but collide. Mix in full input/output
    // specs and slice params so any two invocations with different core-grid sizes get distinct
    // keys. Same pattern as concat fix in PR #45144 (issue #47602).
    auto factory = select_program_factory(operation_attributes, tensor_args);
    if (std::holds_alternative<SliceRmPagesProgramFactory>(factory)) {
        // The page map, the offset into each page and the counts are runtime arguments, so of the
        // shapes only the row widths, which set the page sizes, are in the key.
        return tt::tt_metal::operation::hash_operation<SliceDeviceOperation>(
            operation_attributes.output_mem_config,
            factory.index(),
            ttnn::operations::common::hash_spec_row_width(tensor_args.input),
            operation_attributes.slice_end[-1] - operation_attributes.slice_start[-1]);
    }
    if (std::holds_alternative<SliceTileProgramFactory>(factory) &&
        slice_tile_program_is_row_free(operation_attributes, tensor_args)) {
        // Input rows, output rows and the slice's start/end rows are runtime
        // arguments, so they stay out of the key. The core set is compiled
        // into the program: the whole grid when the output has at least one
        // tile per core, otherwise one core per output tile. So the key holds
        // the number of cores.
        auto start = operation_attributes.slice_start;
        auto end = operation_attributes.slice_end;
        start[-2] = 0;
        end[-2] = 0;
        using ttnn::operations::common::hash_spec_without_rows;
        const auto output_spec = compute_output_specs(operation_attributes, tensor_args);
        const CoreCoord grid = tensor_args.input.device()->compute_with_storage_grid_size();
        const uint64_t num_cores = std::min<uint64_t>(
            output_spec.padded_shape().volume() / tt::constants::TILE_HW, static_cast<uint64_t>(grid.x) * grid.y);
        return tt::tt_metal::operation::hash_operation<SliceDeviceOperation>(
            start,
            end,
            operation_attributes.step,
            operation_attributes.output_mem_config,
            operation_attributes.output_mem_config_inherited,
            factory.index(),
            num_cores,
            hash_spec_without_rows(tensor_args.input),
            hash_spec_without_rows(output_spec));
    }
    auto hash = tt::tt_metal::operation::hash_operation<SliceDeviceOperation>(
        operation_attributes.slice_start,
        operation_attributes.slice_end,
        operation_attributes.step,
        operation_attributes.use_tensor_args,
        operation_attributes.slice_dim,
        operation_attributes.num_devices,
        operation_attributes.output_mem_config,
        operation_attributes.output_mem_config_inherited,
        operation_attributes.sub_core_grids,
        factory.index(),
        tensor_args.start_tensor.has_value(),
        tensor_args.end_tensor.has_value(),
        tensor_args.preallocated_output.has_value());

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

    // On Quasar the tile program can batch or not depending on the L1 that is free when it is built, so two
    // calls with the same specs can need different programs. The tile count is taken from the tensor the
    // program will write, as the factory takes it.
    const auto& destination_padded_shape = tensor_args.preallocated_output.has_value()
                                               ? tensor_args.preallocated_output->padded_shape()
                                               : output_spec.padded_shape();
    const bool tile_program_batches =
        std::holds_alternative<SliceTileProgramFactory>(factory) &&
        SliceTileProgramFactory::batches_tiles(
            operation_attributes, input, destination_padded_shape.volume() / tt::constants::TILE_HW);
    hash = ttsl::hash::hash_objects(hash, tile_program_batches);

    // compute_output_specs derives the spec above from operation_attributes.output_mem_config, but
    // create_output_tensors hands the program the caller's tensor verbatim when one is supplied, and
    // every factory bakes a TensorAccessorArgs for that destination buffer into its writer's
    // compile-time args. Key on the real destination so it cannot alias a differently-placed one.
    if (tensor_args.preallocated_output.has_value()) {
        const auto& po = tensor_args.preallocated_output.value();
        hash = ttsl::hash::hash_objects(
            hash,
            po.logical_shape().rank(),
            po.logical_shape(),
            po.padded_shape(),
            po.layout(),
            po.dtype(),
            po.memory_config());
    }

    // The RM factory sizes its input DFB from the L1 free at program creation. Key on that plan, or a
    // program built while L1 was emptier replays its larger DFB over buffers allocated since.
    if (std::holds_alternative<SliceRmProgramFactory>(factory)) {
        const auto& destination =
            tensor_args.preallocated_output.has_value() ? tensor_args.preallocated_output->tensor_spec() : output_spec;
        hash = ttsl::hash::hash_objects(
            hash, SliceRmProgramFactory::dfb_entry_size(operation_attributes, tensor_args, destination));
    }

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
    const std::optional<Tensor>& preallocated_output,
    bool output_mem_config_inherited,
    bool runtime_rows) {
    using OperationType = ttnn::prim::SliceDeviceOperation;
    const auto attributes = [&](const tt::tt_metal::MemoryConfig& mem_config, bool inherited) {
        return OperationType::operation_attributes_t{
            slice_start,
            slice_end,
            step,
            mem_config,
            use_tensor_args,
            slice_dim,
            num_devices,
            sub_core_grids,
            inherited,
            runtime_rows};
    };
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input,
        output_mem_config,
        preallocated_output,
        [&] {
            return OperationType::compute_output_specs(
                attributes(output_mem_config, output_mem_config_inherited),
                OperationType::tensor_args_t{input, start_tensor, end_tensor, preallocated_output});
        },
        [&](const Tensor& launch_input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            return ttnn::device_operation::launch<OperationType>(
                explicit_mem_config.has_value() ? attributes(*explicit_mem_config, false)
                                                : attributes(output_mem_config, output_mem_config_inherited),
                OperationType::tensor_args_t{
                    launch_input,
                    start_tensor,
                    end_tensor,
                    explicit_mem_config.has_value() ? std::nullopt : preallocated_output});
        });
}
}  // namespace ttnn::prim
