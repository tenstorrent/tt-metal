// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/move/move.hpp"

#include "device/move_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

#include <algorithm>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>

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

// The spec of a move's output in mem_config: the input's spec in that memory config, with the input's alignment.
static tt::tt_metal::TensorSpec move_output_spec(
    const tt::tt_metal::TensorSpec& input_spec, const MemoryConfig& mem_config) {
    return tt::tt_metal::TensorSpec(
        input_spec.logical_shape(),
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            input_spec.tensor_layout().get_data_type(),
            input_spec.tensor_layout().get_page_config(),
            mem_config,
            input_spec.tensor_layout().get_alignment()));
}

// Whether a row of the interleaved ROW_MAJOR input spans several pages of the output in mem_config, as in width, block
// or ND shards narrower than the row. The move programs copy a whole row into each output page.
static bool rows_span_output_pages(const Tensor& input_tensor, const MemoryConfig& mem_config) {
    if (input_tensor.layout() != Layout::ROW_MAJOR || !mem_config.is_sharded() ||
        !(mem_config.shard_spec().has_value() || mem_config.nd_shard_spec().has_value())) {
        return false;
    }
    try {
        const auto output_spec = move_output_spec(input_tensor.tensor_spec(), mem_config);
        return output_spec.compute_packed_buffer_size_bytes() >
               output_spec.physical_shape().height() * output_spec.compute_page_size_bytes();
    } catch (...) {
        // move_impl raises the same error once it has deallocated the input.
        return false;
    }
}

// Whether input_tensor.deallocate(false) will free the input. It does not when another Tensor shares the input or its
// device memory (see Tensor::deallocate_impl); move then returns the input unchanged.
static bool input_will_be_freed(const Tensor& input_tensor) {
    return input_tensor.tensor_attributes.use_count() == 1 &&
           input_tensor.device_storage().is_sole_owner_of_device_memory();
}

// Whether every page of the sharded output buffer starts where the interleaved input buffer has the same page: page i
// in bank i % num_banks, i / num_banks of the input's aligned pages above the input's address.
static bool pages_in_place(const tt::tt_metal::Buffer& input_buffer, tt::tt_metal::Buffer& output_buffer) {
    if (output_buffer.num_pages() != input_buffer.num_pages()) {
        return false;
    }
    const auto& allocator = *output_buffer.allocator();
    const uint32_t num_banks = allocator.get_num_banks(input_buffer.buffer_type());
    const DeviceAddr input_aligned_page_size = input_buffer.aligned_page_size();
    const DeviceAddr output_aligned_page_size = output_buffer.aligned_page_size();
    const auto& page_mapping = *output_buffer.get_buffer_page_mapping();
    std::vector<std::optional<uint32_t>> core_bank_ids(page_mapping.all_cores.size());
    for (auto mapped_page : page_mapping) {
        const auto& core = page_mapping.all_cores[mapped_page.core_id];
        auto& bank_id = core_bank_ids[mapped_page.core_id];
        if (!bank_id.has_value()) {
            bank_id = allocator.get_bank_ids_from_logical_core(output_buffer.buffer_type(), core)[0];
        }
        const DeviceAddr output_page_address =
            tt::tt_metal::experimental::per_core_allocation::get_shard_base_address(output_buffer, core) +
            mapped_page.device_page * output_aligned_page_size;
        const DeviceAddr input_page_address =
            input_buffer.address() + (mapped_page.host_page / num_banks) * input_aligned_page_size;
        if (*bank_id != mapped_page.host_page % num_banks || output_page_address != input_page_address) {
            return false;
        }
    }
    return true;
}

// The bytes per bank up to the end of the highest page the sharded output buffer writes. The allocator also reserves
// the slots of a partly filled last shard that hold no page.
static DeviceAddr written_size_per_bank(tt::tt_metal::Buffer& output_buffer) {
    uint32_t num_device_pages = 0;
    for (auto mapped_page : *output_buffer.get_buffer_page_mapping()) {
        num_device_pages = std::max(num_device_pages, mapped_page.device_page + 1);
    }
    return num_device_pages * output_buffer.aligned_page_size();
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
        output_tensor_spec = move_output_spec(output_tensor_spec, *mem_config);
    }

    auto output_tensor = create_device_tensor(output_tensor_spec, ghost_input_tensor.device());
    auto output_mem_config = output_tensor.memory_config();
    const bool output_interleaved = output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED;

    // get_parallelization_strategy
    bool move_within_same_mem_space = input_mem_config.buffer_type() == output_mem_config.buffer_type();

    // A tensor moved within L1 it is meant to reallocate at higher addresses and a tensor moved within DRAM is meant to
    // reallocate at lower addresses If the tensor is not allocated in a new address, there is no need to move the data
    // unless the output is sharded and holds some page elsewhere than the input did.
    if (move_within_same_mem_space and input_address == output_tensor.mesh_buffer().address() and
        (output_interleaved or pages_in_place(*ghost_input_tensor.buffer(), *output_tensor.buffer()))) {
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
            {tt::tt_metal::experimental::get_device_properties(*ghost_input_tensor.device()).node_local_mem_alignment(),
             ghost_input_tensor.buffer()->alignment(),
             output_tensor.buffer()->alignment()}));

    if (move_within_same_mem_space) {
        switch (input_mem_config.buffer_type()) {
            // If DRAM, inverse logic because memory is allocated bottom up
            case tt::tt_metal::BufferType::DRAM: {
                non_overlap = output_tensor.mesh_buffer().address() + size_per_bank <= input_address;
                // A sharded output can take more of each bank than its size spread over all the banks.
                const DeviceAddr output_address = output_tensor.mesh_buffer().address();
                if (non_overlap and not output_interleaved and
                    output_address + output_tensor.buffer()->aligned_size_per_bank() > input_address) {
                    non_overlap = output_address + written_size_per_bank(*output_tensor.buffer()) <= input_address;
                }
            } break;
            case tt::tt_metal::BufferType::L1: {
                non_overlap = input_address + size_per_bank <= output_tensor.mesh_buffer().address();
            } break;
            default: break;
        }
    }

    const uint32_t l1_base_addr = ttnn::prim::move_l1_program_local_base(output_tensor);
    const uint32_t cb_limit = ttnn::prim::move_l1_cb_limit(ghost_input_tensor, output_tensor);
    bool fits_in_cb = (l1_base_addr + size_per_l1_bank) <= cb_limit;

    // The MULTI_CORE copy double-buffers each page in a CB, which must also stay clear of the input.
    const uint32_t copy_cb_size =
        2 * tt::align(
                ghost_input_tensor.mesh_buffer().page_size(),
                std::max(ghost_input_tensor.buffer()->alignment(), output_tensor.buffer()->alignment()));
    bool copy_cb_fits = (l1_base_addr + copy_cb_size) <= cb_limit;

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
                "free), and an overlapping move to a {} output is only supported through staging. The input has "
                "already been deallocated.",
                size_per_l1_bank,
                cb_limit > l1_base_addr ? cb_limit - l1_base_addr : 0,
                output_mem_config.memory_layout());
            move_op_parallelization_strategy = ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT;
        }
    } else if (not copy_cb_fits) {
        TT_FATAL(
            output_interleaved,
            "ttnn.move: the copy's {} B two-page CB would overlap the input or another L1 buffer (L1 base {}, lowest "
            "buffer at {}), and the bank-split fallback doesn't support a {} output. The input has already been "
            "deallocated.",
            copy_cb_size,
            l1_base_addr,
            cb_limit,
            output_mem_config.memory_layout());
        move_op_parallelization_strategy = ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT;
    }

    uint32_t bank_split_pages_per_batch = 1;
    if (move_op_parallelization_strategy == ttnn::prim::MoveOpParallelizationStrategy::MULTI_CORE_BANK_SPLIT) {
        bank_split_pages_per_batch = ttnn::prim::move_bank_split_pages_per_batch(ghost_input_tensor, output_tensor);
        // Checked on every call: a cached program keeps its CB at the allocator base while the input address changes.
        ttnn::prim::validate_move_bank_split_staging(ghost_input_tensor, output_tensor, bank_split_pages_per_batch);
    }

    return ttnn::prim::move(
        ghost_input_tensor,
        output_tensor,
        output_mem_config,
        move_op_parallelization_strategy,
        bank_split_pages_per_batch);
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
    // Reshard from the input, which stays allocated until then. A shared input is returned unmoved, as in move_impl.
    if (output_mem_config.has_value() && input_tensor.is_allocated() &&
        operations::data_movement::rows_span_output_pages(input_tensor, *output_mem_config)) {
        if (!operations::data_movement::input_will_be_freed(input_tensor)) {
            return input_tensor;
        }
        auto output_tensor = ttnn::to_memory_config(input_tensor, *output_mem_config, std::nullopt);
        const_cast<Tensor&>(input_tensor).deallocate(/* force = */ false);
        return output_tensor;
    }
    return operations::data_movement::move_impl(input_tensor, output_mem_config);
}

}  // namespace ttnn
