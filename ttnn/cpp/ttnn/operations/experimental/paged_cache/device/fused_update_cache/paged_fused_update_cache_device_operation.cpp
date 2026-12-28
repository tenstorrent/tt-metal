// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "paged_fused_update_cache_device_operation.hpp"
#include "paged_fused_update_cache_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <algorithm>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

PagedFusedUpdateCacheDeviceOperation::program_factory_t PagedFusedUpdateCacheDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor1 = tensor_args.input_tensor1;
    const auto& input_tensor2 = tensor_args.input_tensor2;
    const bool use_mesh_workload_factory = operation_attributes.mesh_coords.has_value();

    if (input_tensor1.layout() == Layout::TILE && input_tensor2.layout() == Layout::TILE) {
        if (use_mesh_workload_factory) {
            return PagedTiledFusedUpdateCacheMeshWorkloadFactory{};
        }
        return PagedTiledFusedUpdateCacheProgramFactory{};
    }
    if (input_tensor1.layout() == Layout::ROW_MAJOR && input_tensor2.layout() == Layout::ROW_MAJOR) {
        if (use_mesh_workload_factory) {
            return PagedRowMajorFusedUpdateCacheMeshWorkloadFactory{};
        }
        return PagedRowMajorFusedUpdateCacheProgramFactory{};
    }
    TT_FATAL(false, "input_tensor1 and input_tensor2 must be either both tiled or both row-major");
}

void PagedFusedUpdateCacheDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& cache_tensor1 = tensor_args.cache_tensor1;
    const auto& input_tensor1 = tensor_args.input_tensor1;
    const auto& cache_tensor2 = tensor_args.cache_tensor2;
    const auto& input_tensor2 = tensor_args.input_tensor2;
    const auto& update_idxs_tensor = tensor_args.update_idxs_tensor;
    const auto& page_table = tensor_args.page_table;

    // Common validation for both tensor pairs
    for (int i = 0; i < 2; ++i) {
        const auto& cache_tensor = (i == 0) ? cache_tensor1 : cache_tensor2;
        const auto& input_tensor = (i == 0) ? input_tensor1 : input_tensor2;

        // Device and storage validation
        TT_FATAL(
            input_tensor.storage_type() == StorageType::DEVICE && cache_tensor.storage_type() == StorageType::DEVICE,
            "Operands to update_cache need to be on device!");
        TT_FATAL(
            input_tensor.device() == cache_tensor.device(), "Operands to update_cache need to be on the same device!");
        TT_FATAL(
            input_tensor.is_allocated() && cache_tensor.is_allocated(),
            "Operands to update_cache need to be allocated in buffers on device!");

        // Layout and data type validation
        TT_FATAL(cache_tensor.layout() == Layout::TILE, "Cache tensor in update_cache must be tilized");
        // MX (Quasar) tiles are read, expanded to Float16_b by the unpacker for the row update (the intermediate DFBs
        // are Float16_b) and packed back to MX; the kernels size entries with get_entry_size().
        TT_FATAL(
            cache_tensor.dtype() == DataType::FLOAT32 || cache_tensor.dtype() == DataType::BFLOAT16 ||
                cache_tensor.dtype() == DataType::BFLOAT8_B || cache_tensor.dtype() == DataType::BFLOAT4_B ||
                tt::tt_metal::is_mx(cache_tensor.dtype()),
            "Data type of cache tensor must be FLOAT32, BFLOAT16, BFLOAT8_B, BFLOAT4_B, or an MX format and is {}",
            cache_tensor.dtype());

        // Shape validation
        TT_FATAL(input_tensor.padded_shape()[0] == 1, "Dim 0 of input tensor must be 1");
        TT_FATAL(
            cache_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Only interleaved cache is supported");
        TT_FATAL(
            input_tensor.padded_shape()[-1] == cache_tensor.padded_shape()[-1],
            "Last dim of input tensor must match last dim of cache tensor");

        // Paged cache validation
        const bool paged_cache = page_table.has_value();
        if (!paged_cache) {
            if (operation_attributes.share_cache) {
                TT_FATAL(
                    cache_tensor.padded_shape()[0] == 1, "Share cache feature expects cache tensor to have batch of 1");
            } else {
                TT_FATAL(
                    input_tensor.padded_shape()[1] == cache_tensor.padded_shape()[0],
                    "Expect batch in input tensor match the batch in cache tensor");
            }
        } else {
            TT_FATAL(!operation_attributes.share_cache, "share_cache not supported with paged cache");
            TT_FATAL(update_idxs_tensor.has_value(), "Paged cache requires update_idxs tensor");

            if (page_table.value().is_sharded()) {
                TT_FATAL(page_table.value().dtype() == DataType::UINT16, "Expect page table to have datatype UINT16");
            } else {
                TT_FATAL(page_table.value().dtype() == DataType::INT32, "Expect page table to have datatype INT32");
            }

            TT_FATAL(
                page_table.value().layout() == Layout::ROW_MAJOR,
                "Expect page table to have memory layout in ROW MAJOR");

            if (page_table.value().is_sharded()) {
                uint32_t num_cores = page_table.value().memory_config().shard_spec()->grid.num_cores();
                uint32_t page_table_shard_height = page_table.value().padded_shape()[0] / num_cores;
                TT_FATAL(
                    page_table_shard_height == input_tensor.padded_shape()[1],
                    "Batch size in input tensor {} should match page table shard height {}",
                    input_tensor.padded_shape()[1],
                    page_table_shard_height);
            } else {
                TT_FATAL(
                    page_table.value().padded_shape()[0] == input_tensor.padded_shape()[1],
                    "Batch size between page_table and input_tensor must match");
            }
            TT_FATAL(
                page_table.value().padded_shape()[1] <= cache_tensor.padded_shape()[0],
                "max_num_blocks_per_seq must be less than max_num_blocks: max_num_blocks_per_seq={}, "
                "max_num_blocks={}",
                page_table.value().padded_shape()[1],
                cache_tensor.padded_shape()[0]);
        }

        // Update indices validation
        TT_FATAL(
            (update_idxs_tensor.has_value()) != (!operation_attributes.update_idxs.empty()),
            "Only an update tensor or an update vector can be provided. Not both or neither.");

        uint32_t num_indices = 0;
        uint32_t num_cores_cur_pos = 0;
        if (update_idxs_tensor.has_value()) {
            const auto& update_idxs_tensor_val = update_idxs_tensor.value();
            TT_FATAL(update_idxs_tensor_val.dtype() == DataType::INT32, "Expected update_idxs to have datatype INT32");
            TT_FATAL(
                update_idxs_tensor_val.layout() == Layout::ROW_MAJOR,
                "Expected update_idxs to have memory layout in ROW MAJOR");

            if (update_idxs_tensor_val.is_sharded()) {
                TT_FATAL(
                    update_idxs_tensor_val.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
                    "Expect update_idxs to be HEIGHT SHARDED if sharded");
                TT_FATAL(
                    update_idxs_tensor_val.buffer()->buffer_type() == tt::tt_metal::BufferType::L1,
                    "Expect update_idxs to have buffer type L1 if sharded");
                num_cores_cur_pos = update_idxs_tensor_val.padded_shape()[0];
                num_indices = update_idxs_tensor_val.logical_shape()[1];
            } else {
                TT_FATAL(
                    update_idxs_tensor_val.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                    "Expect update_idxs to be DRAM INTERLEAVED");
                TT_FATAL(
                    update_idxs_tensor_val.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
                    "Expect update_idxs to have buffer type DRAM");
                num_cores_cur_pos = 0;
                num_indices = update_idxs_tensor_val.padded_shape()[0];
            }
        } else {
            num_indices = operation_attributes.update_idxs.size();
        }
        // Multi-row mode: one position per row, rows_per_user rows per user.
        const uint32_t rows_per_user = operation_attributes.rows_per_user;
        if (update_idxs_tensor.has_value() && update_idxs_tensor.value().is_sharded()) {
            uint32_t in_num_cores_cur_pos = update_idxs_tensor.value().shard_spec().value().grid.num_cores();
            TT_FATAL(
                input_tensor.logical_shape()[1] * rows_per_user == num_indices,
                "Number of update_idxs ({}) should match batch size ({}) x rows_per_user ({}) if sharded",
                num_indices,
                input_tensor.logical_shape()[1],
                rows_per_user);
            TT_FATAL(
                in_num_cores_cur_pos == num_cores_cur_pos,
                "Number of cores sharded on L1 ({}) should match dimension of update_idxs at 0 ({})",
                in_num_cores_cur_pos,
                num_cores_cur_pos);
        } else {
            TT_FATAL(
                input_tensor.padded_shape()[1] * rows_per_user == num_indices,
                "Number of update_idxs ({}) should match batch size ({}) x rows_per_user ({})",
                num_indices,
                input_tensor.padded_shape()[1],
                rows_per_user);
        }
        if (rows_per_user > 1) {
            TT_FATAL(
                input_tensor.layout() == Layout::TILE, "rows_per_user > 1 requires TILE inputs (the tiled factory)");
            TT_FATAL(
                update_idxs_tensor.has_value(), "rows_per_user > 1 requires update_idxs_tensor (one entry per row)");
            TT_FATAL(!operation_attributes.share_cache, "rows_per_user > 1 does not support share_cache");
            TT_FATAL(input_tensor.is_sharded(), "rows_per_user > 1 requires a height-sharded input");
            const uint32_t user_rows = rows_per_user * tt::constants::TILE_HEIGHT;
            TT_FATAL(
                input_tensor.shard_spec().value().shape[0] == user_rows && input_tensor.padded_shape()[-2] == user_rows,
                "rows_per_user ({}) > 1 expects input [1, users, rows_per_user*32, head_dim] with one user per shard "
                "(shard height {}); got padded height {} and shard height {}",
                rows_per_user,
                user_rows,
                input_tensor.padded_shape()[-2],
                input_tensor.shard_spec().value().shape[0]);
            // The multi-row writer reads head h of row j at tile row h of input tile j.
            TT_FATAL(
                cache_tensor.padded_shape()[1] <= tt::constants::TILE_HEIGHT,
                "rows_per_user > 1 supports at most {} cache heads, one input tile per row; got {} heads",
                tt::constants::TILE_HEIGHT,
                cache_tensor.padded_shape()[1]);
        }

        // Sharding validation
        TT_FATAL(input_tensor.is_sharded(), "Expect input_tensor to be sharded");
        if (input_tensor.is_sharded()) {
            TT_FATAL(
                input_tensor.memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED,
                "Expect input_tensor to NOT have memory layout WIDTH SHARDED");
            TT_FATAL(
                input_tensor.shard_spec().value().shape[1] == input_tensor.padded_shape()[-1],
                "Expect input_tensor to have shard width ({}) equal to the last dimension of the input tensor padded "
                "shape ({})",
                input_tensor.shard_spec().value().shape[1],
                input_tensor.padded_shape()[-1]);
            TT_FATAL(
                (input_tensor.physical_volume() / input_tensor.padded_shape()[-1]) %
                        input_tensor.shard_spec().value().shape[0] ==
                    0,
                "Input tensor's height must be divisible by the number of shards along the height dimension. Got "
                "height = {}, number of shards = {}.",
                (input_tensor.physical_volume() / input_tensor.padded_shape()[-1]),
                input_tensor.shard_spec().value().shape[0]);
            TT_FATAL(
                input_tensor.shard_spec().value().orientation == ShardOrientation::ROW_MAJOR,
                "Only ROW_MAJOR sharding is supported");
        }

        // Data type validation
        TT_FATAL(
            input_tensor.dtype() == DataType::FLOAT32 || input_tensor.dtype() == DataType::BFLOAT16,
            "Data type of input tensor for paged_fused_update_cache must be FLOAT32 or BFLOAT16; decode update "
            "repacks into the cache dtype and should not receive low-precision packed input");

        TT_FATAL(operation_attributes.batch_offset == 0, "batch_offset must be 0");
    }
    TT_FATAL(
        operation_attributes.rows_per_user >= 1 && operation_attributes.rows_per_user <= tt::constants::TILE_HEIGHT,
        "rows_per_user must be in [1, {}], got {}",
        tt::constants::TILE_HEIGHT,
        operation_attributes.rows_per_user);

    // Fused update specific validation
    // Validate either both should be tiled or row-major
    bool is_tiled = input_tensor1.layout() == Layout::TILE && input_tensor2.layout() == Layout::TILE;
    bool is_row_major = input_tensor1.layout() == Layout::ROW_MAJOR && input_tensor2.layout() == Layout::ROW_MAJOR;

    TT_FATAL(is_tiled || is_row_major, "input_tensor1 and input_tensor2 must be either both tiled or both row-major");
    // Both kernel triples share buffer formats and row-width calculations.
    TT_FATAL(
        cache_tensor1.dtype() == cache_tensor2.dtype(),
        "Fused update requires matching cache tensor dtypes, got {} and {}",
        cache_tensor1.dtype(),
        cache_tensor2.dtype());
    TT_FATAL(
        input_tensor1.dtype() == input_tensor2.dtype(),
        "Fused update requires matching input tensor dtypes, got {} and {}",
        input_tensor1.dtype(),
        input_tensor2.dtype());
    if (is_row_major) {
        TT_FATAL(
            input_tensor1.padded_shape()[-1] == 128 && input_tensor2.padded_shape()[-2] == 8,
            "when input_tensor1 and input_tensor2 are row major, only Llama70b tensor shapes are supported");
    }

    CoreRangeSet input1_cores = input_tensor1.shard_spec().value().grid;
    CoreRangeSet input2_cores = input_tensor2.shard_spec().value().grid;

    bool is_overlap = input1_cores.intersects(input2_cores);
    TT_FATAL(!is_overlap, "input_tensor1 ({}) and input_tensor2 ({}) must not overlap", input1_cores, input2_cores);
    TT_FATAL(
        input1_cores.num_cores() == input2_cores.num_cores(),
        "input_tensor1 ({}) and input_tensor2 ({}) must have same number of cores",
        input1_cores,
        input2_cores);

    // A sharded update_idxs or page_table is read in place on every input core, so each input core must hold a shard;
    // a grid that contains the input cores is not enough when there are fewer shards than grid cores.
    const auto input_cores = corerange_to_cores(input1_cores.merge(input2_cores), std::nullopt, true);
    for (const auto& [name, t] : {std::pair{"update_idxs", tensor_args.update_idxs_tensor},
                                  std::pair{"page_table", tensor_args.page_table}}) {
        if (t.has_value() && t->is_sharded()) {
            const auto& spec = t->shard_spec().value();
            const uint32_t num_shards = tt::div_up(t->physical_volume() / t->padded_shape()[-1], spec.shape[0]);
            const auto data_cores =
                corerange_to_cores(spec.grid, num_shards, spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
            for (const auto& core : input_cores) {
                TT_FATAL(
                    std::find(data_cores.begin(), data_cores.end(), core) != data_cores.end(),
                    "Sharded {} must hold a shard on every input core, but core {} has none (shard grid {}, {} shards)",
                    name,
                    core,
                    spec.grid,
                    num_shards);
            }
        }
    }

    if (operation_attributes.rows_per_user > 1) {
        // The multi-row untilized-input buffer grows with rows_per_user * head_dim, so a valid shape can
        // outgrow the L1 below the input shards; refuse it here instead of failing in buffer allocation.
        const uint64_t needed_l1 =
            PagedTiledFusedUpdateCacheProgramFactory::program_l1_bytes_per_core(operation_attributes, tensor_args);
        const uint64_t free_l1 = ttnn::operations::core::available_program_l1_capacity(input_tensor1.device());
        TT_FATAL(
            needed_l1 <= free_l1,
            "rows_per_user ({}) with head_dim {} needs {} B of L1 per core for the program's buffers, but only {} B "
            "are free below the allocated L1 tensors",
            operation_attributes.rows_per_user,
            cache_tensor1.padded_shape()[-1],
            needed_l1,
            free_l1);
    }
}

PagedFusedUpdateCacheDeviceOperation::spec_return_value_t PagedFusedUpdateCacheDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    // Do nothing because it's an in-place operation
    return {tensor_args.cache_tensor1.tensor_spec(), tensor_args.cache_tensor2.tensor_spec()};
}

PagedFusedUpdateCacheDeviceOperation::tensor_return_value_t PagedFusedUpdateCacheDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    // In-place operation, return the cache tensors
    return std::make_tuple(tensor_args.cache_tensor1, tensor_args.cache_tensor2);
}

ttsl::hash::hash_t PagedFusedUpdateCacheDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto program_factory = select_program_factory(operation_attributes, tensor_args);

    // Exclude runtime-only parameters from hash:
    // - update_idxs: values are runtime-only (used only in runtime args), size is validated to match input tensor shape
    // (already in tensor_args)
    // - batch_offset: validated to be 0, doesn't affect program structure
    // Include parameters that affect program structure:
    // - compute_kernel_config: affects compile-time args (fp32_dest_acc_en)
    // - share_cache: affects program structure (semaphore setup)
    // - mesh_coords: affects program factory selection
    // - rows_per_user: selects the multi-row kernels and sizes their buffers
    return operation::hash_operation<PagedFusedUpdateCacheDeviceOperation>(
        operation_attributes.compute_kernel_config,
        operation_attributes.share_cache,
        operation_attributes.mesh_coords,
        operation_attributes.rows_per_user,
        tensor_args,
        program_factory.index());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

ttnn::experimental::prim::PagedFusedUpdateCacheResult paged_fused_update_cache(
    const Tensor& cache_tensor1,
    const Tensor& input_tensor1,
    const Tensor& cache_tensor2,
    const Tensor& input_tensor2,
    const std::vector<uint32_t>& update_idxs,
    const std::optional<const Tensor>& update_idxs_tensor,
    const std::optional<bool> share_cache,
    const std::optional<const Tensor>& page_table,
    const uint32_t batch_offset,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const std::set<ttnn::MeshCoordinate>>& mesh_coords,
    const uint32_t rows_per_user) {
    using OperationType = ttnn::experimental::prim::PagedFusedUpdateCacheDeviceOperation;

    auto kernel_config_val = init_device_compute_kernel_config(input_tensor1.device()->arch(), compute_kernel_config);
    const bool share_cache_arg = share_cache.has_value() ? share_cache.value() : false;

    auto operation_attributes = OperationType::operation_attributes_t{
        .update_idxs = update_idxs,
        .batch_offset = batch_offset,
        .compute_kernel_config = kernel_config_val,
        .share_cache = share_cache_arg,
        .mesh_coords = mesh_coords,
        .rows_per_user = rows_per_user};

    auto tensor_args = OperationType::tensor_args_t{
        .cache_tensor1 = cache_tensor1,
        .input_tensor1 = input_tensor1,
        .cache_tensor2 = cache_tensor2,
        .input_tensor2 = input_tensor2,
        .update_idxs_tensor =
            update_idxs_tensor.has_value() ? std::optional<Tensor>(update_idxs_tensor.value()) : std::nullopt,
        .page_table = page_table.has_value() ? std::optional<Tensor>(page_table.value()) : std::nullopt};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
