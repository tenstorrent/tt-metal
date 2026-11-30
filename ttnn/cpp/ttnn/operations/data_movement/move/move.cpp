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

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::data_movement {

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

inline Tensor move_impl(const Tensor& input_tensor, const std::optional<MemoryConfig>& mem_config) {
    TT_ASSERT(input_tensor.is_allocated(), "Expected input tensor to be allocated");

    // Construct a ghost tensor so we can pass an deallocated tensor through the TTNN infrastructure.
    auto ghost_input_tensor = create_ghost_tensor(input_tensor);
    const_cast<Tensor&>(input_tensor).deallocate(/* force = */ false);
    if (input_tensor.is_allocated()) {
        // TODO: Should this throw error?
        return input_tensor;
    }

    auto input_address = ghost_input_tensor.mesh_buffer().address();
    tt::tt_metal::TensorSpec output_tensor_spec = ghost_input_tensor.tensor_spec();
    const auto& input_mem_config = ghost_input_tensor.memory_config();

    if (mem_config) {
        output_tensor_spec = tt::tt_metal::TensorSpec(
            output_tensor_spec.logical_shape(),
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                output_tensor_spec.tensor_layout().get_data_type(),
                output_tensor_spec.tensor_layout().get_page_config(),
                *mem_config,
                output_tensor_spec.tensor_layout().get_alignment()));
    }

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

    // Input and output addresses won't overlap if they are in different memory substrates
    bool non_overlap = not move_within_same_mem_space;
    const auto num_banks =
        ghost_input_tensor.device()->allocator()->get_num_banks(output_tensor.memory_config().buffer_type());
    uint32_t size_per_bank = tt::tt_metal::detail::calculate_bank_size_spread(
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
            {hal::get_l1_alignment(), ghost_input_tensor.buffer()->alignment(), output_tensor.buffer()->alignment()}));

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

    // CBs are placed from the allocator base up. The input is already deallocated, so the allocator won't stop a CB
    // from landing on input pages that other cores haven't read yet; bound CBs by every L1 buffer the op touches.
    const uint32_t l1_base_addr = output_tensor.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    uint32_t cb_limit = output_tensor.device()->l1_size_per_core();
    if (input_mem_config.buffer_type() == tt::tt_metal::BufferType::L1) {
        cb_limit = std::min(cb_limit, static_cast<uint32_t>(input_address));
    }
    if (output_mem_config.buffer_type() == tt::tt_metal::BufferType::L1) {
        cb_limit = std::min(cb_limit, static_cast<uint32_t>(output_tensor.mesh_buffer().address()));
    }
    bool fits_in_cb = (l1_base_addr + size_per_l1_bank) <= cb_limit;

    // The MULTI_CORE copy double-buffers each page in a CB, which must also stay clear of the input.
    const uint32_t copy_cb_size =
        2 * tt::align(
                ghost_input_tensor.mesh_buffer().page_size(),
                std::max(ghost_input_tensor.buffer()->alignment(), output_tensor.buffer()->alignment()));
    bool copy_cb_fits = (l1_base_addr + copy_cb_size) <= cb_limit;

    const bool output_interleaved = output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED;
    ttnn::prim::MoveOpParallelizationStrategy move_op_parallelization_strategy =
        ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE;
    if (not non_overlap) {
        // MULTI_CORE splits pages across cores without synchronization, so an overlapping move must either stage
        // through L1 or copy each bank on a single core in a direction that reads every page before it is overwritten.
        if (fits_in_cb and compute_with_storage_grid_size.x > 1 and compute_with_storage_grid_size.y > 1) {
            move_op_parallelization_strategy = ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_OVERLAP;
        } else {
            TT_FATAL(
                output_interleaved,
                "ttnn.move: the output overlaps the input and cannot be staged in L1 ({} B per core needed, {} B "
                "free), and an overlapping move to a {} output is only supported through staging",
                size_per_l1_bank,
                cb_limit > l1_base_addr ? cb_limit - l1_base_addr : 0,
                output_mem_config.memory_layout());
            move_op_parallelization_strategy = ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT;
        }
    } else if (not copy_cb_fits and output_interleaved) {
        move_op_parallelization_strategy = ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT;
    }

    if (move_op_parallelization_strategy == ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT) {
        // Checked on every call: a cached program keeps its CB at the allocator base while the input address changes.
        const uint32_t staging_page_size = tt::align(
            ghost_input_tensor.mesh_buffer().page_size(),
            std::max(
                {hal::get_l1_alignment(),
                 ghost_input_tensor.buffer()->alignment(),
                 output_tensor.buffer()->alignment()}));
        TT_FATAL(
            l1_base_addr + staging_page_size <= cb_limit,
            "ttnn.move: no free L1 below the input and output for a {} B staging page (L1 base {}, lowest buffer at "
            "{})",
            staging_page_size,
            l1_base_addr,
            cb_limit);
    }

    return ttnn::prim::move(ghost_input_tensor, output_tensor, output_mem_config, move_op_parallelization_strategy);
}

inline Tensor move_sharded(const Tensor& input_tensor, const std::optional<MemoryConfig>& mem_config) {
    TT_ASSERT(input_tensor.is_allocated(), "Expected input tensor to be allocated");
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
    ttnn::prim::MoveOpParallelizationStrategy move_op_parallelization_strategy =
        ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_SHARDED;
    return ttnn::prim::move(
        ghost_input_tensor, output_tensor, output_tensor.memory_config(), move_op_parallelization_strategy);
}

}  // namespace ttnn::operations::data_movement

namespace ttnn {

Tensor move(const Tensor& input_tensor, const std::optional<MemoryConfig>& output_mem_config) {
    if (input_tensor.memory_config().is_sharded()) {
        return operations::data_movement::move_sharded(input_tensor, output_mem_config);
    }
    return operations::data_movement::move_impl(input_tensor, output_mem_config);
}

}  // namespace ttnn
