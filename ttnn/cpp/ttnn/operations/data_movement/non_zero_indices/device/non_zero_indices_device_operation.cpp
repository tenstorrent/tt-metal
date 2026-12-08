// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/non_zero_indices/device/non_zero_indices_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/non_zero_indices/device/non_zero_indices_device_operation_types.hpp"
#include "ttnn/operations/data_movement/non_zero_indices/device/non_zero_indices_program_factory.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

#include <limits>
#include <tt-metalium/utils/math.hpp>

using namespace tt::tt_metal;

namespace ttnn::prim {
void NonZeroIndicesDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    TT_FATAL(
        input_tensor.logical_shape().rank() == 4,
        "non_zero_indices: input must be rank-4, got rank {}",
        input_tensor.logical_shape().rank());
    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to Non-zero need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to Non-zero need to be allocated in buffers on device!");

    const uint32_t elem_size = input_tensor.element_size();
    TT_FATAL(
        elem_size == 1 || elem_size == 2 || elem_size == 4,
        "non_zero_indices: unsupported element size {} bytes; only 1, 2, or 4-byte dtypes are supported",
        elem_size);

    TT_FATAL(
        args.output_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "non_zero_indices: output_memory_config must be INTERLEAVED; variable-length output cannot be sharded");

    // The ROW_MAJOR kernel scans whole pages, so shape padding would emit out-of-range indices.
    // TILE layout masks padding; ROW_MAJOR must have none.
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(
            input_tensor.padded_shape() == input_tensor.logical_shape(),
            "non_zero_indices: ROW_MAJOR input has shape padding (padded_shape={} vs logical_shape={}); "
            "padded rows/columns are not masked and would produce out-of-range indices",
            input_tensor.padded_shape(),
            input_tensor.logical_shape());
    }

    const uint64_t total_elements = static_cast<uint64_t>(input_tensor.logical_shape().volume());
    TT_FATAL(
        total_elements <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
        "non_zero_indices: input volume {} exceeds uint32_t representable range",
        total_elements);
    // The reader's three scratchpads must fit in the L1 that is free on its core: one input page, the 32-byte
    // count, and the indices staging buffer, which is one output-indices page. Each non-zero element emits 4
    // uint32 values (b, n, h, c), so that page is volume x 4 x sizeof(uint32_t) bytes, aligned like the output
    // buffer. The program places each scratchpad at the DRAM alignment, so round each to that as well. Sizes are
    // computed in 64 bits so a large volume can't wrap.
    auto* device = input_tensor.device();
    const auto& allocator = *device->allocator();
    const uint64_t scratchpad_alignment = allocator.get_alignment(BufferType::DRAM);
    const uint64_t output_alignment = allocator.get_alignment(args.output_memory_config.buffer_type());
    const uint64_t input_page_bytes =
        tt::round_up(uint64_t{input_tensor.mesh_buffer().aligned_page_size()}, scratchpad_alignment);
    const uint64_t count_bytes = tt::round_up(uint64_t{32}, scratchpad_alignment);
    const uint64_t indices_bytes =
        tt::round_up(tt::round_up(total_elements * 4 * sizeof(uint32_t), output_alignment), scratchpad_alignment);
    const uint64_t scratchpad_bytes = input_page_bytes + count_bytes + indices_bytes;

    // Free L1 is what lies between the program region's base and the lowest L1 buffer already allocated.
    // When the outputs go to L1 they are allocated after this check, so leave room for them too.
    uint64_t free_l1_bytes = ttnn::operations::core::available_program_l1_capacity(device);
    if (args.output_memory_config.buffer_type() == BufferType::L1) {
        const auto [count_spec, indices_spec] = compute_output_specs(args, tensor_args);
        const uint64_t output_bytes = uint64_t{ttnn::operations::data_movement::get_pending_l1_output_reservation(
                                          input_tensor,
                                          count_spec.padded_shape(),
                                          count_spec.memory_config(),
                                          count_spec.data_type(),
                                          count_spec.layout(),
                                          /*require_constructible=*/true)} +
                                      ttnn::operations::data_movement::get_pending_l1_output_reservation(
                                          input_tensor,
                                          indices_spec.padded_shape(),
                                          indices_spec.memory_config(),
                                          indices_spec.data_type(),
                                          indices_spec.layout(),
                                          /*require_constructible=*/true);
        free_l1_bytes = free_l1_bytes > output_bytes ? free_l1_bytes - output_bytes : 0;
    }
    TT_FATAL(
        scratchpad_bytes <= free_l1_bytes,
        "non_zero_indices: needs {} bytes of L1 on one core (input page {}, count {}, indices {} for an input of {} "
        "elements) but only {} bytes are free",
        scratchpad_bytes,
        input_page_bytes,
        count_bytes,
        indices_bytes,
        total_elements,
        free_l1_bytes);
}

NonzeroResultSpec NonZeroIndicesDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    ttnn::Shape num_non_zero_shape({1, 1, 1, 8});
    // Output indices tensor is [1, 1, 1, N*4] where each non-zero element stores a (b,n,h,c) 4-tuple
    // of uint32 values, matching torch.nonzero() output format.  Shape must remain a single large
    // page (not [1,1,N,4]) so the NOC write can flush the whole buffer in one {.page_id=0} transfer.
    // Layout is always INTERLEAVED (validated above); honour the caller's requested buffer_type
    // so that memory_config=L1_MEMORY_CONFIG produces an L1 output rather than silently using DRAM.
    // Compute the width in 64 bits and check it fits before narrowing, so a large volume can't wrap.
    const uint64_t indices_width = static_cast<uint64_t>(tensor_args.input.logical_shape().volume()) * 4;
    TT_FATAL(
        indices_width <= std::numeric_limits<uint32_t>::max(),
        "non_zero_indices: output indices width {} (4 x input volume) exceeds uint32_t representable range",
        indices_width);
    const ttnn::Shape indices_shape({1, 1, 1, static_cast<uint32_t>(indices_width)});
    const tt::tt_metal::MemoryConfig output_mc{
        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, args.output_memory_config.buffer_type()};
    TensorLayout layout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), output_mc);
    return {tt::tt_metal::TensorSpec(num_non_zero_shape, layout), tt::tt_metal::TensorSpec(indices_shape, layout)};
}

NonzeroResult NonZeroIndicesDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto output_specs = compute_output_specs(args, tensor_args);
    return {
        create_device_tensor(std::get<0>(output_specs), tensor_args.input.device()),
        create_device_tensor(std::get<1>(output_specs), tensor_args.input.device()),
    };
}

NonzeroResult nonzero(const Tensor& input_tensor, const tt::tt_metal::MemoryConfig& memory_config) {
    return ttnn::device_operation::launch<NonZeroIndicesDeviceOperation>(
        NonzeroParams{.output_memory_config = memory_config}, NonzeroInputs{.input = input_tensor});
}

}  // namespace ttnn::prim
