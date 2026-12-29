// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/move/move.hpp"

#include "device/move_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::experimental::quasar {

/**
 * @brief Creates a ghost tensor (an allocated tensor that does not own the underlying device memory)
 * before deallocation to avoid passing deallocated tensor through the TTNN infrastructure.
 *
 * @param input_tensor The input tensor to create a ghost copy from.
 * @return Tensor The created ghost tensor.
 */
Tensor create_ghost_tensor(const Tensor& input_tensor) {
    const auto& mesh_buffer = input_tensor.mesh_buffer();
    auto ghost_mesh_buffer = tt::tt_metal::distributed::MeshBuffer::create_view(
        mesh_buffer, mesh_buffer.device_local_config(), mesh_buffer.device(), mesh_buffer.address());
    return Tensor(mesh_tensor_from_buffer_with_topology(
        std::move(*ghost_mesh_buffer), input_tensor.tensor_spec(), input_tensor.tensor_topology()));
}

// Whether, once the input is freed, the output would be allocated at the input's address, so move returns without
// copying. The L1 allocator takes the fitting free block that starts highest and allocates from its top. Freeing the
// input merges its space with any free space next to it. That merged block starts at or below the input, so it is
// chosen only if no free block above the input can hold the output, and its top is the input's top only if nothing is
// free directly above the input. A free block below the input merges with it and does not change the answer.
// Each buffer takes up its size per bank rounded up to the allocator's alignment, which for L1 is the DRAM alignment,
// so the rounding is not mistaken for free space. When in doubt this returns false, so the caller rejects the move.
static bool output_reuses_input_address(
    const Tensor& input_tensor, const tt::tt_metal::TensorSpec& output_tensor_spec) {
    if (output_tensor_spec != input_tensor.tensor_spec()) {
        return false;
    }
    const auto& allocator = *input_tensor.device()->allocator();
    const tt::tt_metal::Buffer& input_buffer = *input_tensor.buffer();
    const auto buffer_type = input_buffer.buffer_type();
    const DeviceAddr allocator_alignment = allocator.get_alignment(tt::tt_metal::BufferType::DRAM);
    const auto reserved_size = [&](const tt::tt_metal::Buffer& buffer) {
        return tt::align(buffer.aligned_size_per_bank(), allocator_alignment);
    };
    const DeviceAddr size_per_bank = reserved_size(input_buffer);
    const DeviceAddr input_end = input_buffer.address() + size_per_bank;
    const DeviceAddr bank_end =
        allocator.get_base_allocator_addr(HalMemType::L1) + allocator.get_bank_size(buffer_type);

    // The live allocations above the input, as [start, end) ranges per bank, in address order.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> above;
    for (const tt::tt_metal::Buffer* buffer : allocator.get_allocated_buffers()) {
        if (buffer->buffer_type() == buffer_type && buffer->address() >= input_end) {
            above.emplace_back(buffer->address(), buffer->address() + reserved_size(*buffer));
        }
    }
    std::sort(above.begin(), above.end());

    // Walk the free gaps above the input: the first must be empty and none may hold the output.
    DeviceAddr cursor = input_end;
    for (const auto& [start, end] : above) {
        if (start > cursor && (cursor == input_end || start - cursor >= size_per_bank)) {
            return false;
        }
        cursor = std::max(cursor, end);
    }
    return !(bank_end > cursor && (cursor == input_end || bank_end - cursor >= size_per_bank));
}

// Whether input_tensor.deallocate(false) will free the input. It does not when another Tensor shares the input or its
// device memory (see Tensor::deallocate_impl); move then returns the input unchanged.
static bool input_will_be_freed(const Tensor& input_tensor) {
    return input_tensor.tensor_attributes.use_count() == 1 &&
           input_tensor.device_storage().is_sole_owner_of_device_memory();
}

inline Tensor move_impl(const Tensor& input_tensor, const std::optional<MemoryConfig>& mem_config) {
    TT_FATAL(input_tensor.is_allocated(), "Expected input tensor to be allocated");

    tt::tt_metal::TensorSpec output_tensor_spec = input_tensor.tensor_spec();
    if (mem_config) {
        output_tensor_spec = tt::tt_metal::TensorSpec(
            output_tensor_spec.logical_shape(),
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                output_tensor_spec.tensor_layout().get_data_type(),
                output_tensor_spec.tensor_layout().get_page_config(),
                *mem_config,
                output_tensor_spec.tensor_layout().get_alignment()));
    }

    // The MULTI_CORE staging buffer would overwrite an input at the bottom of L1 before reading it. Reject such an
    // input while it is still allocated, so it survives, unless the move will not copy anything: the input is shared
    // and will not be freed, or the output would take the input's own address.
    const auto staging_range = ttnn::prim::qsr::MoveProgramFactory::staging_range_over_input(input_tensor);
    TT_FATAL(
        !staging_range.has_value() || !input_will_be_freed(input_tensor) ||
            output_reuses_input_address(input_tensor, output_tensor_spec),
        "ttnn.move: the L1 input at address {} is too low in L1 to move safely: the move's staging buffer would "
        "occupy [{}, {}) and overwrite it before it is read. The input was left in place.",
        input_tensor.mesh_buffer().address(),
        staging_range.has_value() ? staging_range->first : 0,
        staging_range.has_value() ? staging_range->second : 0);

    // Construct a ghost tensor so we can pass an deallocated tensor through the TTNN infrastructure.
    auto ghost_input_tensor = create_ghost_tensor(input_tensor);
    const_cast<Tensor&>(input_tensor).deallocate(/* force = */ false);
    if (input_tensor.is_allocated()) {
        // Shared input: deallocate left it in place, so the move is a no-op.
        return input_tensor;
    }

    auto input_address = ghost_input_tensor.mesh_buffer().address();
    const auto& input_mem_config = ghost_input_tensor.memory_config();

    auto output_tensor = create_device_tensor(output_tensor_spec, ghost_input_tensor.device());
    auto output_mem_config = output_tensor.memory_config();

    // get_parallelization_strategy
    bool move_within_same_mem_space = input_mem_config.buffer_type() == output_mem_config.buffer_type();

    // A tensor moved within L1 it is meant to reallocate at higher addresses and a tensor moved within DRAM is meant to
    // reallocate at lower addresses If the tensor is not allocated in a new address, there is no need to move the data
    if (move_within_same_mem_space and input_address == output_tensor.mesh_buffer().address()) {
        log_debug(
            tt::LogOp,
            "WARNING: No space to move the tensor. Move op's input address and output address are equal: {}",
            input_address);
        return output_tensor;
    }
    // output_reuses_input_address said the output would land on the input; it did not, and the input is gone.
    TT_FATAL(
        !staging_range.has_value(),
        "ttnn.move: the L1 input at address {} was freed, but its new address {} differs from the expected one and "
        "the move's staging buffer would overwrite it",
        input_address,
        output_tensor.mesh_buffer().address());

    // Input and output addresses won't overlap if they are in different memory substrates
    bool non_overlap = not move_within_same_mem_space;
    const auto num_banks =
        ghost_input_tensor.device()->allocator()->get_num_banks(output_tensor.memory_config().buffer_type());
    const DeviceAddr size_per_bank = tt::tt_metal::detail::calculate_bank_size_spread(
        output_tensor.mesh_buffer().device_local_size(),
        output_tensor.mesh_buffer().page_size(),
        num_banks,
        output_tensor.mesh_buffer().alignment());

    // If input and output buffers overlap, input has to be copied into circular buffer before writing to output
    // Only compute with storage cores allow CBs to be created
    auto compute_with_storage_grid_size = ghost_input_tensor.device()->compute_with_storage_grid_size();
    const auto num_l1_banks = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    uint32_t size_per_l1_bank = tt::tt_metal::detail::calculate_bank_size_spread(
        output_tensor.mesh_buffer().device_local_size(),
        output_tensor.mesh_buffer().page_size(),
        num_l1_banks,
        std::max(
            {tt::tt_metal::experimental::get_device_properties(*ghost_input_tensor.device()).node_local_mem_alignment(),
             ghost_input_tensor.buffer()->alignment(),
             output_tensor.buffer()->alignment()}));

    if (move_within_same_mem_space) {
        switch (input_mem_config.buffer_type()) {
            // If DRAM, inverse logic because memory is allocated bottom up
            case tt::tt_metal::BufferType::DRAM: {
                non_overlap = output_tensor.mesh_buffer().address() + size_per_bank <= input_address;
            } break;
            case tt::tt_metal::BufferType::L1: {
                non_overlap = input_address + size_per_bank <= output_tensor.mesh_buffer().address();
            } break;
            default: break;
        }
    }

    bool fits_in_cb =
        (output_tensor.device()->allocator()->get_base_allocator_addr(HalMemType::L1) + size_per_l1_bank) <=
        (output_mem_config.buffer_type() == tt::tt_metal::BufferType::L1 ? output_tensor.mesh_buffer().address()
                                                                         : output_tensor.device()->l1_size_per_core());

    ttnn::prim::qsr::MoveOpParallelizationStrategy move_op_parallelization_strategy =
        ttnn::prim::qsr::MoveOpParallelizationStrategy::MULTI_CORE;
    if ((not non_overlap) and fits_in_cb and compute_with_storage_grid_size.x > 1 and
        compute_with_storage_grid_size.y > 1) {
        move_op_parallelization_strategy = ttnn::prim::qsr::MoveOpParallelizationStrategy::MULTI_CORE_OVERLAP;
    }

    return ttnn::prim::qsr::move(
        ghost_input_tensor, output_tensor, output_mem_config, move_op_parallelization_strategy, not non_overlap);
}

inline Tensor move_sharded(const Tensor& input_tensor, const std::optional<MemoryConfig>& mem_config) {
    TT_FATAL(input_tensor.is_allocated(), "Expected input tensor to be allocated");
    TT_FATAL(input_tensor.memory_config().is_sharded(), "Expected input tensor to be sharded");

    // Construct a ghost tensor so we can pass an deallocated tensor through the TTNN infrastructure.
    auto ghost_input_tensor = create_ghost_tensor(input_tensor);

    const_cast<Tensor&>(input_tensor).deallocate(/* force = */ false);
    if (input_tensor.is_allocated()) {
        TT_FATAL(
            false,
            "Expect input tensor to be deallocated after move op. Cannot deallocate before there is probably "
            "another consumer.");
        // TODO: Should this throw error?
        return {input_tensor};
    }

    [[maybe_unused]] auto input_address = ghost_input_tensor.mesh_buffer().address();
    auto shard_spec = ghost_input_tensor.shard_spec().value();

    auto output_tensor_spec = ghost_input_tensor.tensor_spec();
    if (mem_config) {
        TT_FATAL(mem_config->is_sharded(), "Expected output tensor memory config to be sharded");
        auto output_mem_config = MemoryConfig(mem_config->memory_layout(), mem_config->buffer_type(), shard_spec);
        output_tensor_spec = tt::tt_metal::TensorSpec(
            output_tensor_spec.logical_shape(),
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                output_tensor_spec.tensor_layout().get_data_type(),
                output_tensor_spec.tensor_layout().get_page_config(),
                output_mem_config,
                output_tensor_spec.tensor_layout().get_alignment()));
    }

    auto output_tensor = create_device_tensor(output_tensor_spec, ghost_input_tensor.device());
    if (ghost_input_tensor.mesh_buffer().address() == output_tensor.mesh_buffer().address()) {
        log_debug(
            tt::LogOp,
            "WARNING: No space to move the tensor. Move op's input address and output address are equal: {}",
            input_address);
        return {output_tensor};
    }
    ttnn::prim::qsr::MoveOpParallelizationStrategy move_op_parallelization_strategy =
        ttnn::prim::qsr::MoveOpParallelizationStrategy::MULTI_CORE_SHARDED;
    return ttnn::prim::qsr::move(
        ghost_input_tensor, output_tensor, output_tensor.memory_config(), move_op_parallelization_strategy);
}

}  // namespace ttnn::operations::experimental::quasar

namespace ttnn::operations::experimental::quasar {

Tensor move(const Tensor& input_tensor, const std::optional<MemoryConfig>& output_mem_config) {
    if (input_tensor.memory_config().is_sharded()) {
        return move_sharded(input_tensor, output_mem_config);
    }
    return move_impl(input_tensor, output_mem_config);
}

}  // namespace ttnn::operations::experimental::quasar
