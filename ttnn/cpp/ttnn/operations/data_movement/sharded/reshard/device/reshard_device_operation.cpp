// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/sharded/reshard/device/reshard_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <enchantum/enchantum.hpp>

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace CMAKE_UNIQUE_NAMESPACE {
bool is_valid_for_legacy_reshard(const Tensor& input_tensor, const MemoryConfig& out_mem_config) {
    auto inp_mem_layout = input_tensor.memory_config().memory_layout();
    auto out_mem_layout = out_mem_config.memory_layout();

    auto inp_buffer_type = input_tensor.memory_config().buffer_type();
    auto out_buffer_type = out_mem_config.buffer_type();

    if (!input_tensor.memory_config().shard_spec().has_value() || !out_mem_config.shard_spec().has_value()) {
        // If shard_spec has no value, then we can only use nd resharding
        return false;
    }

    if (inp_mem_layout == out_mem_layout && inp_mem_layout != TensorMemoryLayout::BLOCK_SHARDED &&
        inp_mem_layout != TensorMemoryLayout::ND_SHARDED) {
        // Resharding must have at least one buffer in L1
        return inp_buffer_type == BufferType::L1 || out_buffer_type == BufferType::L1;
    }  // Resharding requires output buffer to be in L1
    return out_mem_config.buffer_type() == BufferType::L1;

    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        if (inp_mem_layout == TensorMemoryLayout::WIDTH_SHARDED) {
            // row major must have shard_spec[0] be the same on both input and output
            return input_tensor.memory_config().shard_spec().value().shape[0] ==
                   out_mem_config.shard_spec().value().shape[0];
        }  // row major must have shard_spec[1] be the same on both input and output
        return input_tensor.memory_config().shard_spec().value().shape[1] ==
               out_mem_config.shard_spec().value().shape[1];
    }
    return true;
}
}  // namespace CMAKE_UNIQUE_NAMESPACE

ReshardDeviceOperation::program_factory_t ReshardDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    auto output_tensor_spec = compute_output_specs(args, tensor_args);
    const auto& out_mem_config = output_tensor_spec.memory_config();

    if (CMAKE_UNIQUE_NAMESPACE::is_valid_for_legacy_reshard(input_tensor, out_mem_config)) {
        if (input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
            out_mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            if (out_mem_config.buffer_type() == BufferType::L1) {
                return ReshardSameWidthFactory</*local_is_output*/ true>{};
            }
            return ReshardSameWidthFactory</*local_is_output*/ false>{};
        }
        if (input_tensor.layout() == Layout::ROW_MAJOR &&
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
            out_mem_config.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
            if (out_mem_config.buffer_type() == BufferType::L1) {
                bool has_padding = false;
                // Width shards fill every core of the grid, so a 2D grid holds x * y of them, not x or y.
                uint32_t input_num_shard_cores = input_tensor.buffer()->shard_spec().grid().num_cores();
                uint32_t output_num_shard_cores = out_mem_config.shard_spec().value().grid.num_cores();
                uint32_t input_shard_width = input_tensor.buffer()->shard_spec().shape()[1];
                uint32_t output_shard_width = out_mem_config.shard_spec().value().shape[1];
                has_padding = input_num_shard_cores * input_shard_width > input_tensor.logical_shape()[-1];
                has_padding =
                    has_padding || output_num_shard_cores * output_shard_width > input_tensor.logical_shape()[-1];
                if (has_padding) {
                    return ReshardGenericFactory{};
                }
                return ReshardSameHeightFactory</*local_is_output*/ true>{};
            }
            return ReshardSameHeightFactory</*local_is_output*/ false>{};
        }
        // ReshardGenericFactory uses a legacy reader kernel (reshard_reader.cpp) that issues raw
        // NOC reads against a single shard base address, which is correct only for L1-sharded
        // buffers. When a DRAM buffer is involved on either side, fall through to the ND reshard
        // path below, which addresses both DRAM banks and L1 cores uniformly via TensorAccessor.
        const bool dram_involved = input_tensor.memory_config().buffer_type() == BufferType::DRAM ||
                                   out_mem_config.buffer_type() == BufferType::DRAM;
        if (!dram_involved) {
            return ReshardGenericFactory{};
        }
    }
    auto input_buffer_type = input_tensor.memory_config().buffer_type();
    auto output_buffer_type = out_mem_config.buffer_type();
    auto input_page_size = input_tensor.mesh_buffer().page_size();
    auto output_page_size = output_tensor_spec.compute_page_size_bytes();

    TT_FATAL(
        input_buffer_type == BufferType::DRAM || input_buffer_type == BufferType::L1,
        "Input buffer type must be DRAM or L1");
    TT_FATAL(
        output_buffer_type == BufferType::DRAM || output_buffer_type == BufferType::L1,
        "Output buffer type must be DRAM or L1");

    if (input_buffer_type == BufferType::DRAM && output_buffer_type == BufferType::DRAM) {
        return NdReshardCopyPagesFactory{};
    }
    if (input_buffer_type == BufferType::L1 && output_buffer_type == BufferType::L1 &&
        input_page_size != output_page_size) {
        return NdReshardCopyLocalShardFactory</*local_is_input*/ true>{};
    }

    if (input_buffer_type == BufferType::DRAM) {
        return NdReshardCopyLocalShardFactory</*local_is_input*/ false>{};
    }
    return NdReshardCopyLocalShardFactory</*local_is_input*/ true>{};
}

std::pair<bool, std::string> ReshardDeviceOperation::validate_inputs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;

    if (input_tensor.storage_type() != StorageType::DEVICE) {
        return {false, "Operands to shard need to be on device!"};
    }
    if (!input_tensor.is_allocated()) {
        return {false, "Operands to shard need to be allocated in buffers on device!"};
    }
    if (!input_tensor.is_sharded()) {
        return {false, "input must be sharded"};
    }
    if (tensor_args.preallocated_output.has_value()) {
        const auto& output_tensor = tensor_args.preallocated_output.value();
        if (input_tensor.logical_shape() != output_tensor.logical_shape()) {
            return {
                false,
                fmt::format(
                    "Input tensor logical shape ({}) must equal output tensor logical shape ({})",
                    input_tensor.logical_shape(),
                    output_tensor.logical_shape())};
        }
        if (input_tensor.dtype() != output_tensor.dtype()) {
            return {
                false,
                fmt::format(
                    "Input tensor dtype ({}) must equal output tensor dtype ({})",
                    input_tensor.dtype(),
                    output_tensor.dtype())};
        }
        if (input_tensor.layout() != output_tensor.layout()) {
            return {
                false,
                fmt::format(
                    "Input tensor layout ({}) must equal output tensor layout ({})",
                    input_tensor.layout(),
                    output_tensor.layout())};
        }
    }

    const auto& out_mem_config = tensor_args.preallocated_output.has_value()
                                     ? tensor_args.preallocated_output->memory_config()
                                     : args.output_mem_config;
    if (!out_mem_config.is_sharded()) {
        return {false, "output must be sharded"};
    }

    // MX (Quasar): a tile is 32 B of block exponents plus the elements, so it is not a multiple of every buffer
    // alignment, and an MX element has no byte size. The L1 -> L1 factories for 2D shard specs (same-width and generic)
    // copy whole tiles at the tile size, which is exact as long as the L1 pages carry no alignment padding. The ND
    // factories size their copies from element_size(), and a DRAM shard pads each tile up to the DRAM alignment, so
    // those paths are rejected rather than left to copy from the wrong offsets.
    if (tt::tt_metal::is_mx(input_tensor.dtype())) {
        const bool both_l1 = input_tensor.memory_config().buffer_type() == BufferType::L1 &&
                             out_mem_config.buffer_type() == BufferType::L1;
        const bool both_2d_specs =
            input_tensor.memory_config().shard_spec().has_value() && out_mem_config.shard_spec().has_value();
        const uint32_t mx_tile_size =
            tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype()));
        const bool pages_unpadded =
            input_tensor.mesh_buffer().page_size() == input_tensor.mesh_buffer().aligned_page_size() &&
            mx_tile_size % input_tensor.device()->allocator()->get_alignment(out_mem_config.buffer_type()) == 0;
        if (!both_l1 || !both_2d_specs || !pages_unpadded) {
            return {
                false,
                fmt::format(
                    "reshard of an MX tensor ({}) supports only L1 input and output with 2D (height / width / block) "
                    "shard specs and unpadded tile pages; go through interleaved memory with ttnn.to_memory_config "
                    "instead",
                    input_tensor.dtype())};
        }
    }

    // Legacy 2D-grid BLOCK_SHARDED on DRAM is unsupported across ttnn (interleaved_to_sharded,
    // untilize, reduce_scatter all reject it): DRAM banks form a 1D grid, so a 2D block core-grid
    // collides on bank id. Reject it here too rather than silently producing wrong data. Block-shaped
    // shards on DRAM are supported via an ND shard spec (ND_SHARDED, 1D bank grid + round-robin),
    // which is not caught here.
    if ((input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED &&
         input_tensor.memory_config().buffer_type() == BufferType::DRAM) ||
        (out_mem_config.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED &&
         out_mem_config.buffer_type() == BufferType::DRAM)) {
        return {false, "We don't support DRAM block sharding"};
    }

    // Two reshard paths handle unaligned shard widths and so don't need the alignment check:
    //  1. The height->height same-width factory (selected when at least one buffer is in L1): its
    //     reader path (L1 output) re-strides via a scratch buffer and its writer path (non-L1
    //     output) re-strides row-by-row.
    //  2. The DRAM->DRAM ND copy-pages factory (selected when both buffers are in DRAM): it copies
    //     each page whole at aligned_page_size, so per-row padding is carried along transparently.
    // Every other legacy/ND path requires L1-aligned shard widths for correct NOC transfers.
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        bool is_height_to_height = input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                                   out_mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
        bool one_buffer_in_l1 = input_tensor.memory_config().buffer_type() == BufferType::L1 ||
                                out_mem_config.buffer_type() == BufferType::L1;
        bool both_in_dram = input_tensor.memory_config().buffer_type() == BufferType::DRAM &&
                            out_mem_config.buffer_type() == BufferType::DRAM;
        bool has_unaligned_handling = (is_height_to_height && one_buffer_in_l1) || both_in_dram;

        if (!has_unaligned_handling) {
            const uint32_t alignment =
                tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();

            uint32_t input_page_size = input_tensor.mesh_buffer().page_size();
            uint32_t input_aligned_page_size = input_tensor.mesh_buffer().aligned_page_size();
            if (input_page_size != input_aligned_page_size) {
                return {
                    false,
                    fmt::format(
                        "Input row-major shard width {} with data type {} gives page size {} bytes, "
                        "which must be aligned to {} bytes for reshard",
                        input_tensor.memory_config().shard_spec().has_value()
                            ? input_tensor.memory_config().shard_spec().value().shape[1]
                            : input_tensor.memory_config().nd_shard_spec().value().shard_shape[-1],
                        input_tensor.dtype(),
                        input_page_size,
                        alignment)};
            }

            uint32_t output_shard_width = out_mem_config.shard_spec().has_value()
                                              ? out_mem_config.shard_spec().value().shape[1]
                                              : out_mem_config.nd_shard_spec().value().shard_shape[-1];
            uint32_t output_page_size = output_shard_width * input_tensor.element_size();
            uint32_t output_aligned_page_size = tt::align(output_page_size, alignment);
            if (output_page_size != output_aligned_page_size) {
                return {
                    false,
                    fmt::format(
                        "Output row-major shard width {} with data type {} gives page size {} bytes, "
                        "which must be aligned to {} bytes for reshard",
                        output_shard_width,
                        input_tensor.dtype(),
                        output_page_size,
                        alignment)};
            }
        }
    }

    auto output_tensor_spec = compute_output_specs(args, tensor_args);
    if (!CMAKE_UNIQUE_NAMESPACE::is_valid_for_legacy_reshard(input_tensor, output_tensor_spec.memory_config())) {
        auto input_buffer_type = input_tensor.memory_config().buffer_type();
        auto output_buffer_type = output_tensor_spec.memory_config().buffer_type();
        if (input_buffer_type != BufferType::DRAM && input_buffer_type != BufferType::L1) {
            return {false, "Input buffer type must be DRAM or L1 for ND sharded specialized reshard path"};
        }
        if (output_buffer_type != BufferType::DRAM && output_buffer_type != BufferType::L1) {
            return {false, "Output buffer type must be DRAM or L1 for ND sharded specialized reshard path"};
        }

        auto out_distribution_spec = output_tensor_spec.compute_buffer_sharding_args().buffer_distribution_spec();
        auto input_distribution_spec =
            input_tensor.mesh_buffer().device_local_config().sharding_args.buffer_distribution_spec();

        auto n_logical_input_pages = input_distribution_spec->tensor_shape_in_pages().volume();
        auto n_logical_output_pages = out_distribution_spec->tensor_shape_in_pages().volume();

        auto input_page_size = input_tensor.tensor_spec().compute_page_size_bytes();
        auto output_page_size = output_tensor_spec.compute_page_size_bytes();

        if (n_logical_input_pages != n_logical_output_pages) {
            return {
                false,
                fmt::format(
                    "Number of input ({}) and output ({}) pages must match",
                    n_logical_input_pages,
                    n_logical_output_pages)};
        }
        if (input_page_size != output_page_size) {
            return {
                false,
                fmt::format(
                    "Input and output tensors must have the same page size. Input page size: {}, Output page size: {}",
                    input_page_size,
                    output_page_size)};
        }
        if (input_tensor.layout() != output_tensor_spec.tensor_layout().get_layout()) {
            return {
                false,
                fmt::format(
                    "Input and output tensors must have the same layout. Input layout: {}, Output layout: {}",
                    enchantum::to_string(input_tensor.layout()),
                    enchantum::to_string(output_tensor_spec.tensor_layout().get_layout()))};
        }
    } else {
        if (input_tensor.layout() == Layout::TILE) {
            auto tile = input_tensor.tensor_spec().tile();
            if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
                return {
                    false,
                    fmt::format(
                        "reshard requires standard 32x32 tiles, got {}x{}", tile.get_height(), tile.get_width())};
            }
            if (tensor_args.preallocated_output.has_value()) {
                auto out_tile = tensor_args.preallocated_output.value().tensor_spec().tile();
                if (out_tile != tile) {
                    return {false, "Output tensor tile shape must match input tensor tile shape"};
                }
            }
        }
    }
    return {true, ""};
}

void ReshardDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto [valid, msg] = validate_inputs(args, tensor_args);
    TT_FATAL(valid, "{}", msg);
}

tt::tt_metal::TensorSpec ReshardDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }

    const auto& input_tensor = tensor_args.input;
    return tt::tt_metal::TensorSpec(
        input_tensor.logical_shape(),
        tt::tt_metal::TensorLayout(
            input_tensor.dtype(), tt::tt_metal::PageConfig(input_tensor.layout()), args.output_mem_config));
}

Tensor ReshardDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }

    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> ReshardDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) const {
    int ideal_dev_clock_cycles = ttnn::operations::data_movement::common_tm_bw_model(tensor_args.input, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> result(
        {tensor_args.input}, {output_tensor}, ideal_dev_clock_cycles);
    return result;
}

Tensor reshard(
    const Tensor& input_tensor,
    const tt::tt_metal::MemoryConfig& memory_config,
    const std::optional<Tensor>& preallocated_output) {
    return ttnn::device_operation::launch<ReshardDeviceOperation>(
        ReshardParams{.output_mem_config = memory_config},
        ReshardInputs{.input = input_tensor, .preallocated_output = preallocated_output});
}

}  // namespace ttnn::prim
