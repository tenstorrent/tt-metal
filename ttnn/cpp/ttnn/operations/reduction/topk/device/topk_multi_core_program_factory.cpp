// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/reduction/topk/device/topk_device_operation.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "tt_stl/assert.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/reduction/topk/device/topk_utils.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <tuple>
#include <cstdint>

using namespace tt::tt_metal;

namespace ttnn::prim {

struct TopKCoreDistribution {
    std::uint16_t num_cores;         // Local cores plus the final aggregation core
    std::uint16_t local_input_size;  // Width elements each local core sorts
    std::uint16_t remainder;         // Width elements left for the final core to sort itself
    std::uint16_t final_input_size;  // Width elements the final core merges
    std::uint16_t selected_x;        // Chosen core-grid width
    std::uint16_t selected_y;        // Chosen core-grid height
};

/**
 * Core Configuration Utility
 *
 * Determines optimal work distribution across available cores while respecting hardware
 * constraints and memory limitations. Each core must process at least min_dim elements
 * (64 minimum for LLK efficiency), and total memory usage must fit within L1 constraints.
 *
 * @param width Input tensor width dimension
 * @param min_dim Minimum elements per core (64 for LLK compatibility)
 * @param max_dim Maximum elements per core (width/2 for load balancing)
 * @param k TopK value
 * @param core_range Available core grid
 * @param l1_size L1 memory size per core
 * @param value_tile_size Memory size of value tiles
 * @param index_tile_size Memory size of index tiles
 */
static inline TopKCoreDistribution cores_utilized(
    std::uint32_t width,
    std::uint32_t min_dim,
    std::uint32_t max_dim,
    std::uint32_t k,
    const CoreRange core_range,
    const std::uint32_t l1_size,
    const std::uint32_t value_tile_size,
    const std::uint32_t index_tile_size,
    std::uint32_t tile_width = 32) {
    const auto config_opt = find_topk_core_config(
        width, min_dim, max_dim, k, core_range, l1_size, value_tile_size, index_tile_size, tile_width);
    // select_program_factory only picks the multi-core factory after verify_multi_core_cost
    // succeeded with the same arguments, so a valid config must exist here. The old fallback
    // fabricated a config with selected_x/selected_y = 0 (and an unsigned-underflow-prone core
    // count), which only failed later with a confusing "Failed to select local cores range".
    TT_FATAL(
        config_opt.has_value(),
        "TopK multi-core factory selected but no valid core configuration exists for width={} k={} grid={}",
        width,
        k,
        core_range.str());
    const auto& config = config_opt.value();
    return TopKCoreDistribution{
        .num_cores = static_cast<std::uint16_t>(config.num_cores + 1),
        .local_input_size = static_cast<std::uint16_t>(config.split_size),
        .remainder = static_cast<std::uint16_t>(config.rem),
        .final_input_size = static_cast<std::uint16_t>(config.final_input_size),
        .selected_x = static_cast<std::uint16_t>(config.selected_x),
        .selected_y = static_cast<std::uint16_t>(config.selected_y)};
}

// Rows padded up to topk_multicore_width sort stably, so a real +/-inf always beats the pad slots it ties with.
static bool multicore_runs_stable(const TopkParams& args, const Tensor& input) {
    const std::uint32_t width = input.padded_shape()[args.dim];
    return args.stable || topk_multicore_width(width, input.tensor_spec().tile().get_width()) != width;
}

// The final core's aggregation buffers are L1 tensors sharded on it: the local cores write their local TopK
// results into them through ShardView, and the final core reads them through DFBs borrowed from them. (A DFB's
// address on a local core is not its address on the final core, so the local cores cannot write into a DFB of the
// final core.) Allocated per call like the outputs, so they hold L1 only while the op runs. Mirrors the core
// selection and gather formats of create_program_artifacts, whose borrowed DFBs check placement and size.
std::tuple<std::optional<Tensor>, std::optional<Tensor>>
TopKDeviceOperation::TopKMultiCoreProgramFactory::create_gather_tensors(
    const TopkParams& operation_attributes, const TopkInputs& tensor_args, const Tensor& index_tensor) {
    const auto& args = operation_attributes;
    const auto& input_tensor = tensor_args.input;
    const tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const bool uint16_indices = index_tensor.dtype() == DataType::UINT16;
    const tt::DataFormat index_cb_data_format = uint16_indices ? tt::DataFormat::UInt16 : tt::DataFormat::UInt32;
    const bool has_fp32_values = input_cb_data_format == tt::DataFormat::Float32;
    const bool fused_stable_keys = multicore_runs_stable(args, input_tensor) && !has_fp32_values && uint16_indices;

    const auto first_core_range = args.sub_core_grids.ranges().at(0);
    const auto first_core_range_set = CoreRangeSet(first_core_range);
    const auto input_shape = input_tensor.padded_shape();
    const std::uint32_t tile_height = input_tensor.tensor_spec().tile().get_height();
    const std::uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
    const std::uint32_t multicore_width = topk_multicore_width(input_shape[args.dim], tile_width);
    const auto distribution = cores_utilized(
        multicore_width,
        64,
        multicore_width / 2,
        args.k,
        first_core_range,
        input_tensor.device()->l1_size_per_core(),
        tile_size(input_cb_data_format),
        tile_size(index_cb_data_format),
        tile_width);
    const auto final_cores_range_set =
        select_from_corerangeset(first_core_range_set, distribution.selected_y, distribution.selected_y, false);
    const std::uint32_t Wt_final = distribution.final_input_size / tile_width;

    const auto gather_spec = [&](DataType dtype) {
        const ShardSpec shard_spec(
            final_cores_range_set, {tile_height, Wt_final * tile_width}, ShardOrientation::ROW_MAJOR);
        return TensorSpec(
            ttnn::Shape({1, 1, tile_height, Wt_final * tile_width}),
            TensorLayout(
                dtype,
                PageConfig(Layout::TILE),
                MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec)));
    };
    // Packed fused keys and fp32 values gather as fp32 tiles, bf16-family values as bf16 tiles.
    const DataType gathered_values_dtype =
        (fused_stable_keys || has_fp32_values) ? DataType::FLOAT32 : DataType::BFLOAT16;
    std::optional<Tensor> gathered_values =
        create_device_tensor(gather_spec(gathered_values_dtype), input_tensor.device());
    std::optional<Tensor> gathered_indices;
    if (!fused_stable_keys) {
        gathered_indices = create_device_tensor(
            gather_spec(uint16_indices ? DataType::UINT16 : DataType::UINT32), input_tensor.device());
    }
    return {std::move(gathered_values), std::move(gathered_indices)};
}

ttnn::device_operation::ProgramArtifacts TopKDeviceOperation::TopKMultiCoreProgramFactory::create_program_artifacts(
    const TopkParams& operation_attributes, const TopkInputs& tensor_args, tensor_return_value_t& tensor_return_value) {
    const auto& args = operation_attributes;
    auto& output_tensors = tensor_return_value;
    // Tensor references
    const auto& input_tensor = tensor_args.input.mesh_tensor();
    const auto& value_tensor = std::get<0>(output_tensors).mesh_tensor();
    const auto& index_tensor = std::get<1>(output_tensors).mesh_tensor();
    TT_FATAL(
        std::get<2>(output_tensors).has_value(),
        "TopK multi-core factory needs the gathered values tensor from create_output_tensors");
    const auto& gathered_values_tensor = std::get<2>(output_tensors)->mesh_tensor();

    // Data format configuration for all dataflow buffers
    const tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const tt::DataFormat value_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(value_tensor.dtype());
    tt::DataFormat index_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(index_tensor.dtype());
    const bool has_32bit_index =
        index_cb_data_format == tt::DataFormat::UInt32 || index_cb_data_format == tt::DataFormat::Int32;
    // The sort datapath handles 32-bit indices as UInt32. INT32 shares the same 4-byte little-endian layout for
    // the non-negative positions TopK produces, so run the compute in UInt32 and let the writer copy the raw tile
    // bytes into the (INT32-typed) output buffer unchanged.
    if (index_cb_data_format == tt::DataFormat::Int32) {
        index_cb_data_format = tt::DataFormat::UInt32;
    }

    // Use bf16 for compute intermediate buffers to avoid precision loss from bfp8/bfp4
    // shared-exponent grouping during sort (e.g. a single inf in a block makes all other
    // elements in that block encode to 0, corrupting the sort result).
    // fp32 is kept full-width (no downcast): with a 32-bit dest and unpack-to-dest the value DFBs
    // stay fp32 and the sort's default SFPLOAD mode resolves to FP32, so the inter-core transfer
    // and compute buffers stay fp32.
    const bool has_fp32_values = input_cb_data_format == tt::DataFormat::Float32;
    const tt::DataFormat compute_cb_data_format =
        (input_cb_data_format == tt::DataFormat::Bfp8_b || input_cb_data_format == tt::DataFormat::Bfp4_b)
            ? tt::DataFormat::Float16_b
            : input_cb_data_format;

    // Fused-key stable mode: pack each datum into one 32-bit [bf16 value | u16 index] sort key at
    // local-sort entry and run the plain UNSTABLE network on the packed words end-to-end (through
    // the intermediate DFBs and the NoC gather), splitting values/indices back apart only on the
    // final core. This makes stable=true CHEAPER than the comparator-stable network (the tie-break
    // rides inside the key, index tiles stop travelling, and the LLK regains full replay
    // compression). Eligibility is keyed on the INDEX dtype, not on "multicore", so it fails safe
    // if the width gate ever changes: bf16-family values (16-bit key half) and u16 indices only;
    // fp32 inputs / 32-bit indices keep the comparator-stable network.
    const bool stable = multicore_runs_stable(args, tensor_args.input);
    const bool fused_stable_keys = stable && !has_fp32_values && index_cb_data_format == tt::DataFormat::UInt16;
    // Packed keys move as raw 32-bit words. Float32 is the proven raw transport here: the packer's
    // fp32->fp32 path is a documented identity (no rounding, denormals and NaN patterns preserved —
    // Round_10b_mant stays 0) and it is exactly the configuration the fp32-input topk already ships
    // through these same kernels, including the out-of-order pack_tile<true> the merge loops use.
    // UInt32-format DFBs corrupt the high halves under pack_tile<true> on this path (silicon-observed;
    // the same mechanism corrupts the fp32 path's UInt32 index tiles — see issue #53466).
    const tt::DataFormat packed_cb_data_format = tt::DataFormat::Float32;
    const std::uint32_t packed_tile_size = tile_size(packed_cb_data_format);
    // Intermediate/transport formats: packed keys when fused, the split value/index pair otherwise.
    const tt::DataFormat interm_value_cb_data_format =
        fused_stable_keys ? packed_cb_data_format : compute_cb_data_format;
    const std::uint32_t interm_value_tile_size =
        fused_stable_keys ? packed_tile_size : tile_size(compute_cb_data_format);

    // Core grid and tile size calculations
    const auto first_core_range = args.sub_core_grids.ranges().at(0);
    const auto first_core_range_set = CoreRangeSet(first_core_range);

    const std::uint32_t input_tile_size = tile_size(input_cb_data_format);
    const std::uint32_t value_tile_size = tile_size(value_cb_data_format);
    const std::uint32_t index_tile_size = tile_size(index_cb_data_format);
    const std::uint32_t compute_tile_size = tile_size(compute_cb_data_format);

    const auto& device = input_tensor.device();

    const auto input_shape = input_tensor.padded_shape();
    const std::uint32_t tile_height = input_tensor.tensor_spec().tile().get_height();
    const std::uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
    const std::uint32_t Ht = (input_shape[0] * input_shape[1] * input_shape[2]) / tile_height;
    // The local cores split the row padded to a power-of-two width; the reader fills the tiles past its end.
    const std::uint32_t multicore_width = topk_multicore_width(input_shape[args.dim], tile_width);

    // Determine optimal core configuration based on input dimensions, K value, and memory constraints
    const auto [num_cores, local_topk_input_size, rem, final_topk_input_size, selected_x, selected_y] = cores_utilized(
        multicore_width,            // Total width dimension, padded
        64,                         // Minimum elements per core (LLK requirement)
        multicore_width / 2,        // Maximum elements per core (load balancing)
        args.k,                     // TopK value
        first_core_range,           // Available core grid
        device.l1_size_per_core(),  // L1 memory per core
        value_tile_size,            // Value tile memory footprint
        index_tile_size,            // Index tile memory footprint
        tile_width);

    constexpr bool select_cores_row_wise = false;

    // Configure local processing cores (handle width chunks)
    auto local_cores_range =
        select_contiguous_range_from_corerangeset(first_core_range_set, selected_x - 1, selected_y - 1);
    TT_FATAL(local_cores_range.has_value(), "Failed to select local cores range");

    auto local_cores_range_set = CoreRangeSet(local_cores_range.value());
    auto local_cores =
        corerange_to_cores(local_cores_range_set, local_cores_range_set.num_cores(), select_cores_row_wise);

    // Configure final aggregation core (handles global TopK computation)
    auto final_cores_range_set =
        select_from_corerangeset(first_core_range_set, selected_y, selected_y, select_cores_row_wise);
    auto final_core = corerange_to_cores(final_cores_range_set, 1u, select_cores_row_wise).at(0);

    // Combined core set for the semaphores
    auto all_cores_range_set = local_cores_range_set;
    all_cores_range_set = all_cores_range_set.merge(final_cores_range_set);

    validate_reduce_op_program_grid(
        "TopK multi-core",
        all_cores_range_set,
        device.compute_with_storage_grid_size(),
        &first_core_range_set,
        false,
        {});

    // Calculate processing dimensions in tile units
    const std::uint32_t Wt_local = local_topk_input_size / tile_width;  // Width tiles per local core
    const std::uint32_t Wt_final = final_topk_input_size / tile_width;  // Total width tiles for final core
    const std::uint32_t Kt =
        args.k % tile_width == 0 ? args.k / tile_width : (args.k / tile_width) + 1;  // TopK in tiles

    const std::uint32_t num_cb_unit = 2;                // Base buffering unit
    const std::uint32_t cb_in_units = 2 * num_cb_unit;  // 4 units total for double-buffered input

    // Program-scope resource names. The kernel-side tokens come from each binding's accessor_name,
    // which is local to the kernel declaring it: the local and final cores' kernels give their
    // counterpart DFBs the same accessor names.
    const KernelSpecName READER_LOCAL{"reader_local"};
    const KernelSpecName READER_FINAL{"reader_final"};
    const KernelSpecName WRITER_LOCAL{"writer_local"};
    const KernelSpecName WRITER_FINAL{"writer_final"};
    const KernelSpecName COMPUTE_LOCAL{"compute_local"};
    const KernelSpecName COMPUTE_FINAL{"compute_final"};

    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName INDEX_DFB{"index"};
    const DFBSpecName GATHERED_VALUES_DFB{"gathered_values"};
    const DFBSpecName GATHERED_INDICES_DFB{"gathered_indices"};
    const DFBSpecName LOCAL_OUTPUT_IND_DFB{"local_output_ind"};
    const DFBSpecName FINAL_OUTPUT_IND_DFB{"final_output_ind"};
    const DFBSpecName INPUT_TRANSPOSED_DFB{"input_transposed"};
    const DFBSpecName INDEX_TRANSPOSED_DFB{"index_transposed"};
    const DFBSpecName LOCAL_VALUES_DFB{"local_values"};
    const DFBSpecName FINAL_VALUES_OUT_DFB{"final_values_out"};
    const DFBSpecName FINAL_VALUES_DFB{"final_values"};
    const DFBSpecName FINAL_INDICES_DFB{"final_indices"};

    const SemaphoreSpecName SENDER_SEM{"sender"};
    const SemaphoreSpecName RECEIVER_SEM{"receiver"};

    const ScratchpadSpecName PAD_TILE_SCRATCHPAD{"pad_tile"};

    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName INPUT_INDICES_TENSOR{"input_indices"};
    const TensorParamName VALUES_TENSOR{"values"};
    const TensorParamName INDEX_TENSOR{"index"};
    const TensorParamName GATHERED_VALUES_TENSOR{"gathered_values"};
    const TensorParamName GATHERED_INDICES_TENSOR{"gathered_indices"};

    ProgramSpec spec;
    spec.name = "topk_multi_core";

    // ==================================================================================
    // DATAFLOW BUFFERS
    // Local cores: input, index, local_output_ind, input_transposed, index_transposed, local_values.
    // Final core: gathered_values/gathered_indices (borrowed from the gather tensors), final_output_ind,
    // final_values_out, final_values, final_indices.
    // ==================================================================================
    // Input values (double-buffered for continuous DRAM streaming)
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_DFB,
        .entry_size = input_tile_size,
        .num_entries = cb_in_units,
        .data_format_metadata = input_cb_data_format,
    });

    // Input indices (double-buffered, generated on-demand or read from DRAM)
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INDEX_DFB,
        .entry_size = index_tile_size,
        .num_entries = cb_in_units,
        .data_format_metadata = index_cb_data_format,
    });

    // Gathered values (aggregation buffer for final core).
    // Uses compute_cb_data_format (bf16 when input is bfp8/bfp4): the local cores write
    // tiles in transposed layout where each tile row mixes values from different H positions
    // (e.g. [normal_H0, INF_H1, ..., INF_H31]). If stored as bfp8 the shared-exponent
    // block is dominated by INF, zeroing out H=0's value. Keeping bf16 here and in
    // local_values avoids that precision loss for the inter-core transfer.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = GATHERED_VALUES_DFB,
        .entry_size = interm_value_tile_size,
        .num_entries = Wt_final,
        .data_format_metadata = interm_value_cb_data_format,
        .borrowed_from = GATHERED_VALUES_TENSOR,
    });

    // Gathered indices (aggregation buffer for final core).
    // Fused-key mode: indices ride inside the packed value tiles — no index gather is needed, and
    // this DFB becomes a small final-core staging buffer for the defused (column-layout) bf16
    // value tiles between the defuse split and the 16-bit transpose back to row layout.
    if (!fused_stable_keys) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = GATHERED_INDICES_DFB,
            .entry_size = index_tile_size,
            .num_entries = Wt_final,
            .data_format_metadata = index_cb_data_format,
            .borrowed_from = GATHERED_INDICES_TENSOR,
        });
    } else {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = GATHERED_INDICES_DFB,
            .entry_size = compute_tile_size,
            .num_entries = Kt,
            .data_format_metadata = compute_cb_data_format,
        });
    }

    // Local TopK indices output (local cores → writer → final core).
    // Fused-key mode: local cores emit packed keys only, so this DFB exists only on the final core
    // (where the defuse produces the u16 index output for the final writer).
    if (!fused_stable_keys) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = LOCAL_OUTPUT_IND_DFB,
            .entry_size = index_tile_size,
            .num_entries = num_cb_unit,
            .data_format_metadata = index_cb_data_format,
        });
    }
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = FINAL_OUTPUT_IND_DFB,
        .entry_size = index_tile_size,
        .num_entries = num_cb_unit,
        .data_format_metadata = index_cb_data_format,
    });

    // Transposed values (single-buffered for in-place bitonic operations)
    // Holds all Wt_local tiles for complete width chunk processing.
    // Uses bf16 when input is bfp8/bfp4 to avoid precision loss from shared-exponent
    // grouping during the sort (inf in one slot zeroes out its block-mates).
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_TRANSPOSED_DFB,
        .entry_size = interm_value_tile_size,
        .num_entries = Wt_local,
        .data_format_metadata = interm_value_cb_data_format,
    });

    // Transposed indices (single-buffered for in-place bitonic operations).
    // Fused-key mode: indices never travel after the fuse — no workspace DFB.
    if (!fused_stable_keys) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = INDEX_TRANSPOSED_DFB,
            .entry_size = index_tile_size,
            .num_entries = Wt_local,
            .data_format_metadata = index_cb_data_format,
        });
    }

    // Local TopK values output — split format between local and final cores.
    //
    // Local cores (bf16): the sorted Kt tile in transposed layout has rows of the form
    // [normal_H0, INF_H1, ..., INF_H31]. Packing such a row to bfp8 makes the
    // shared-exponent INF-dominated, reducing H=0's value to 0. Using bf16 here
    // preserves all values through the NoC transfer to the final core's gathered values
    // (also bf16, same tile size, so the raw-byte NoC copy is format-consistent).
    //
    // Final core (bfp8): after the final merge and transpose-back, the tile rows are
    // per-H-row (H=0 row has only normal values, no INF mixing), so bfp8 quantisation
    // is safe. bfp8 also matches the output tensor dtype for the DRAM write.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = LOCAL_VALUES_DFB,
        .entry_size = interm_value_tile_size,
        .num_entries = num_cb_unit,
        .data_format_metadata = interm_value_cb_data_format,
    });

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = FINAL_VALUES_OUT_DFB,
        .entry_size = value_tile_size,
        .num_entries = num_cb_unit,
        .data_format_metadata = value_cb_data_format,
    });

    // Final values (staging buffer for final compute output).
    // Uses bf16 when input is bfp8/bfp4 so that the final bitonic merge operates at
    // higher precision (same rationale as input_transposed above).
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = FINAL_VALUES_DFB,
        .entry_size = interm_value_tile_size,
        .num_entries = Wt_final,
        .data_format_metadata = interm_value_cb_data_format,
    });

    // Final indices (staging buffer for final compute output).
    // Fused-key mode: the merge tree operates on packed keys — the Wt-sized index workspace
    // shrinks to a Kt-sized staging buffer for the defused (column-layout) u16 index tiles.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = FINAL_INDICES_DFB,
        .entry_size = index_tile_size,
        .num_entries = fused_stable_keys ? Kt : Wt_final,
        .data_format_metadata = index_cb_data_format,
    });

    // Semaphore-based flow control for coordinating data transfer between local and final cores
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = SENDER_SEM, .target_nodes = all_cores_range_set});
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = RECEIVER_SEM, .target_nodes = all_cores_range_set});

    // Tensor parameters
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT_TENSOR, .spec = input_tensor.tensor_spec()});
    if (tensor_args.indices.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = INPUT_INDICES_TENSOR, .spec = tensor_args.indices->mesh_tensor().tensor_spec()});
    }
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = VALUES_TENSOR, .spec = value_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INDEX_TENSOR, .spec = index_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = GATHERED_VALUES_TENSOR, .spec = gathered_values_tensor.tensor_spec()});
    if (!fused_stable_keys) {
        TT_FATAL(
            std::get<3>(output_tensors).has_value(),
            "TopK multi-core factory needs the gathered indices tensor from create_output_tensors");
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = GATHERED_INDICES_TENSOR, .spec = std::get<3>(output_tensors)->mesh_tensor().tensor_spec()});
    }

    // Local reader - Data Input and Index Generation/Reading
    // Responsibility: Stream input tensor data from DRAM to local cores
    // Two variants: generate indices on-demand or read pre-existing index tensor
    Group<TensorBinding> reader_local_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}};
    if (tensor_args.indices.has_value()) {
        reader_local_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = INPUT_INDICES_TENSOR, .accessor_name = "indices"});
    }
    KernelSpec reader_local{
        .unique_id = READER_LOCAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/reader_create_index_local_topk.cpp",
        .compiler_options =
            {
                .defines = {{"GENERATE_INDICES", tensor_args.indices.has_value() ? "0" : "1"}},
            },
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,  // Input values destination
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INDEX_DFB,  // Input indices destination
                    .accessor_name = "index",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = reader_local_tensor_bindings,
        .compile_time_args =
            {
                {"Ht", Ht},                            // Height tiles in tensor
                {"Wt_local", Wt_local},                // Width tiles per local core
                {"Wt", input_shape[-1] / tile_width},  // Total width tiles (Wt)
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_ht", "start_wt", "is32_bit_data"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    for (const auto& [name, value] : topk_width_padding_defines(
             tensor_args.input, args.largest, (multicore_width - input_shape[args.dim]) / tile_width)) {
        reader_local.compiler_options.defines.emplace(name, value);
        if (name == "TOPK_PAD_TILES") {
            // The reader fills one pad tile here and copies each pad tile from it.
            spec.scratchpads.push_back(
                ScratchpadSpec{.unique_id = PAD_TILE_SCRATCHPAD, .size_per_node = input_tile_size});
            reader_local.scratchpad_bindings.push_back(KernelSpec::ScratchpadBinding{
                .scratchpad_spec_name = PAD_TILE_SCRATCHPAD, .accessor_name = "pad_tile"});
        }
    }

    // Dataflow kernels only: in fused mode the index DFBs are not bound on the cores these run on
    // (output_ind lives on the final core alone), so the guard has to remove the DataflowBuffer
    // declarations, not just skip a branch. The compute kernels take the flag as a compile-time arg.
    KernelSpec::CompilerOptions::Defines fused_defines;
    if (fused_stable_keys) {
        fused_defines.emplace("TOPK_FUSED_STABLE_KEYS", "1");
    }

    // Final reader - Local TopK Results Aggregation Coordinator
    // Responsibility: Coordinate reception of TopK results from all local cores
    // Uses semaphore protocol to synchronize with multiple sender cores
    CoreCoord local_cores_physical_start = device.worker_core_from_logical_core(local_cores.at(0));
    CoreCoord local_cores_physical_end = device.worker_core_from_logical_core(local_cores.at(num_cores - 2u));
    KernelSpec reader_final{
        .unique_id = READER_FINAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/reader_final_topk.cpp",
        .compiler_options = {.defines = fused_defines},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = GATHERED_VALUES_DFB,  // Final TopK values destination
                    .accessor_name = "final_values",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .semaphore_bindings =
            {
                SemaphoreBinding{.semaphore_spec_name = RECEIVER_SEM, .accessor_name = "receiver"},
                SemaphoreBinding{.semaphore_spec_name = SENDER_SEM, .accessor_name = "sender"},
            },
        .compile_time_args =
            {
                {"noc_start_x", static_cast<std::uint32_t>(local_cores_physical_start.x)},  // NoC coordinates of
                {"noc_start_y", static_cast<std::uint32_t>(local_cores_physical_start.y)},  // local core range
                {"noc_end_x", static_cast<std::uint32_t>(local_cores_physical_end.x)},
                {"noc_end_y", static_cast<std::uint32_t>(local_cores_physical_end.y)},
                {"Ht", Ht},                                                // Height tiles to process
                {"Wt_final", Wt_final},                                    // Total aggregated width tiles
                {"num_dests", static_cast<std::uint32_t>(num_cores - 1)},  // Number of local cores sending data
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (!fused_stable_keys) {
        reader_final.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GATHERED_INDICES_DFB,  // Final TopK indices destination
            .accessor_name = "final_indices",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    }

    // Local writer - Local TopK Results Transmission
    // Responsibility: Send local TopK results from each core to final aggregation core
    // Implements sender side of semaphore-based synchronization protocol
    const CoreCoord final_cores_physical = device.worker_core_from_logical_core(final_core);
    KernelSpec writer_local{
        .unique_id = WRITER_LOCAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/writer_local_topk.cpp",
        .compiler_options = {.defines = fused_defines},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = LOCAL_VALUES_DFB,  // Local TopK values source
                    .accessor_name = "values",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .semaphore_bindings =
            {
                SemaphoreBinding{.semaphore_spec_name = RECEIVER_SEM, .accessor_name = "receiver"},
                SemaphoreBinding{.semaphore_spec_name = SENDER_SEM, .accessor_name = "sender"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = GATHERED_VALUES_TENSOR, .accessor_name = "final_values"},
            },
        .compile_time_args =
            {
                {"noc_final_x", static_cast<std::uint32_t>(final_cores_physical.x)},  // Target final core NoC
                {"noc_final_y", static_cast<std::uint32_t>(final_cores_physical.y)},  // coordinates
                {"Ht", Ht},                                                           // Height tiles to send
                {"K", args.k},                                                        // TopK value
                {"Kt", Kt},                                                           // TopK in tile units
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_wt"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (!fused_stable_keys) {
        writer_local.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = LOCAL_OUTPUT_IND_DFB,  // Local TopK indices source
            .accessor_name = "indices",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        writer_local.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = GATHERED_INDICES_TENSOR, .accessor_name = "final_indices"});
    }

    // Final writer - Global TopK Results Output to DRAM
    // Responsibility: Write final globally optimal TopK results to output tensors
    // Handles proper interleaved tensor formatting for host consumption
    KernelSpec writer_final{
        .unique_id = WRITER_FINAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/writer_final_topk.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = FINAL_VALUES_OUT_DFB,  // Final TopK values source
                    .accessor_name = "values",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_OUTPUT_IND_DFB,  // Final TopK indices source
                    .accessor_name = "indices",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = VALUES_TENSOR, .accessor_name = "values"},
                TensorBinding{.tensor_parameter_name = INDEX_TENSOR, .accessor_name = "indices"},
            },
        .compile_time_args =
            {
                {"Ht", Ht},  // Height tiles to write
                {"Kt", Kt},  // TopK tiles per height row
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (args.prefetcher_signal_addr.has_value()) {
        // Only the final core writes the outputs, so its writer raises the signal once.
        writer_final.compiler_options.defines.emplace(
            "TOPK_PREFETCHER_SIGNAL_ADDR", std::to_string(args.prefetcher_signal_addr.value()));
    }

    // Compile-time args shared by both compute kernels except Wt/logWt (local chunk vs. aggregated width)
    const auto compute_args = [&](std::uint32_t Wt) -> KernelSpec::CompileTimeArgs {
        return {
            {"Ht", Ht},                                                     // Height tiles to process
            {"Wt", Wt},                                                     // Width tiles to sort/merge
            {"K", args.k},                                                  // TopK value
            {"Kt", Kt},                                                     // TopK in tile units
            {"logk", static_cast<std::uint32_t>(std::log2(args.k))},        // log2(K) for bitonic network depth
            {"logWt", static_cast<std::uint32_t>(std::log2(Wt))},           // log2(width) for merge iterations
            {"largest", static_cast<std::uint32_t>(args.largest)},          // Sort direction (largest=1)
            {"sorted", static_cast<std::uint32_t>(args.sorted)},            // Output sorting requirement
            {"stable_sort", static_cast<std::uint32_t>(stable)},            // Ties keep the lowest index
            {"fused_keys", static_cast<std::uint32_t>(fused_stable_keys)},  // Fused packed [bf16|u16] keys
        };
    };

    // fp32: unpack the value-holding DFBs straight to fp32 dest (32-bit dest) so the sort's
    // default SFPLOAD mode resolves to FP32 and reads full-precision values. Fused keys: packed
    // 32-bit keys must unpack straight to DEST: the default path goes through the 16-bit source
    // registers and truncates 32-bit datums. An omitted DFB unpacks to source.
    ComputeHardwareConfig::ComputeUnpackModes unpack_local;
    ComputeHardwareConfig::ComputeUnpackModes unpack_final;
    if (has_fp32_values) {
        unpack_local = {
            {INPUT_DFB, UnpackMode::UnpackToDest},
            {INPUT_TRANSPOSED_DFB, UnpackMode::UnpackToDest},
        };
    } else if (fused_stable_keys) {
        unpack_local = {{INPUT_TRANSPOSED_DFB, UnpackMode::UnpackToDest}};
    }
    if (has_fp32_values || fused_stable_keys) {
        unpack_final = {
            {GATHERED_VALUES_DFB, UnpackMode::UnpackToDest},
            {FINAL_VALUES_DFB, UnpackMode::UnpackToDest},
        };
    }

    // Local compute - Local Width Chunk Bitonic Sorting
    // Responsibility: Perform bitonic sort on assigned width chunk to extract local TopK
    // Uses iterative divide-and-conquer with log(Wt_local) merge phases
    // The workspace DFBs are touched by the compute kernel alone, which both fills and drains each
    // of them, so each is bound at both endpoints under one accessor name.
    KernelSpec compute_local{
        .unique_id = COMPUTE_LOCAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk_local.cpp",
        // A compute kernel's legacy default optimization level is O3, while the Metal 2.0
        // default is O2 for every kernel kind, so it has to be stated to keep the level.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,  // Input values stream
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INDEX_DFB,  // Input indices stream
                    .accessor_name = "index",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INPUT_TRANSPOSED_DFB,  // Transposed values workspace
                    .accessor_name = "input_transposed",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INPUT_TRANSPOSED_DFB,
                    .accessor_name = "input_transposed",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = LOCAL_VALUES_DFB,  // Local TopK values output
                    .accessor_name = "values",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args = compute_args(Wt_local),
        .runtime_arg_schema = {.runtime_arg_names = {"direction_init"}},
        // 32-bit indices require the full-width DST registers so the index values survive the
        // transpose/sort datapath without truncation. Fused keys are 32-bit words and need 32-bit
        // DEST for the same reason (and for the exact bf16->fp32 value widening the fuse relies on).
        // double_buffer_dest is the inverse of the legacy dst_full_sync_en flag.
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = has_fp32_values || has_32bit_index || fused_stable_keys,
                .double_buffer_dest = true,
                .unpack_modes = std::move(unpack_local),
            },
    };
    if (!fused_stable_keys) {
        compute_local.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INDEX_TRANSPOSED_DFB,  // Transposed indices workspace
            .accessor_name = "index_transposed",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        compute_local.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INDEX_TRANSPOSED_DFB,
            .accessor_name = "index_transposed",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        compute_local.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = LOCAL_OUTPUT_IND_DFB,  // Local TopK indices output
            .accessor_name = "output_ind",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    }

    // Final compute - Global TopK Bitonic Merge
    // Responsibility: Perform final bitonic merge of all local TopK results
    // Produces globally optimal TopK from aggregated local results
    KernelSpec compute_final{
        .unique_id = COMPUTE_FINAL,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk_final.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = GATHERED_VALUES_DFB,  // Aggregated local TopK values
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_VALUES_DFB,  // Final processing workspace values
                    .accessor_name = "input_transposed",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_VALUES_DFB,
                    .accessor_name = "input_transposed",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_INDICES_DFB,  // Final processing workspace indices
                    .accessor_name = "index_transposed",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_INDICES_DFB,
                    .accessor_name = "index_transposed",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_VALUES_OUT_DFB,  // Global TopK values output
                    .accessor_name = "values",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = FINAL_OUTPUT_IND_DFB,  // Global TopK indices output
                    .accessor_name = "output_ind",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args = compute_args(Wt_final),
        // 32-bit indices require the full-width DST registers so the index values survive the
        // merge datapath without truncation. Fused keys are 32-bit words and need 32-bit DEST.
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = has_fp32_values || has_32bit_index || fused_stable_keys,
                .double_buffer_dest = true,
                .unpack_modes = std::move(unpack_final),
            },
    };
    // Aggregated local TopK indices; in fused mode the staging DFB for the defused values, which
    // this kernel both fills and drains.
    compute_final.dfb_bindings.push_back(DFBBinding{
        .dfb_spec_name = GATHERED_INDICES_DFB,
        .accessor_name = "index",
        .endpoint_type = DFBEndpointType::CONSUMER,
    });
    if (fused_stable_keys) {
        compute_final.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GATHERED_INDICES_DFB,
            .accessor_name = "index",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    }

    spec.kernels.push_back(std::move(reader_local));
    spec.kernels.push_back(std::move(reader_final));
    spec.kernels.push_back(std::move(writer_local));
    spec.kernels.push_back(std::move(writer_final));
    spec.kernels.push_back(std::move(compute_local));
    spec.kernels.push_back(std::move(compute_final));

    spec.work_units.push_back(WorkUnitSpec{
        .name = "local",
        .kernels = {READER_LOCAL, WRITER_LOCAL, COMPUTE_LOCAL},
        .target_nodes = local_cores_range_set});
    spec.work_units.push_back(WorkUnitSpec{
        .name = "final",
        .kernels = {READER_FINAL, WRITER_FINAL, COMPUTE_FINAL},
        .target_nodes = final_cores_range_set});

    ProgramRunArgs run_args;
    KernelRunArgs reader_local_run_args{.kernel = READER_LOCAL};
    KernelRunArgs writer_local_run_args{.kernel = WRITER_LOCAL};
    KernelRunArgs compute_local_run_args{.kernel = COMPUTE_LOCAL};

    std::uint32_t core_id = 0;       // Width offset counter for core assignment
    bool ascending = !args.largest;  // Initial sort direction for bitonic properties

    // Configure runtime arguments for each local processing core
    for (auto core : local_cores) {
        // Local reader: height offset (no height parallelism currently), this core's width chunk, 32-bit data flag
        AddRuntimeArgsForNode(
            reader_local_run_args.runtime_arg_values,
            core,
            {{"start_ht", 0u},
             {"start_wt", core_id * Wt_local},
             {"is32_bit_data", static_cast<std::uint32_t>(has_32bit_index)}});

        // Local writer: width position for placement in final aggregation buffer
        AddRuntimeArgsForNode(writer_local_run_args.runtime_arg_values, core, {{"start_wt", core_id}});

        // Local compute: sort direction for bitonic properties
        AddRuntimeArgsForNode(
            compute_local_run_args.runtime_arg_values,
            core,
            {{"direction_init", static_cast<std::uint32_t>(ascending)}});

        core_id++;               // Advance to next width chunk
        ascending = !ascending;  // Alternate sort direction for bitonic sequence
    }

    run_args.kernel_run_args.push_back(std::move(reader_local_run_args));
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = READER_FINAL});
    run_args.kernel_run_args.push_back(std::move(writer_local_run_args));
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = WRITER_FINAL});
    run_args.kernel_run_args.push_back(std::move(compute_local_run_args));
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = COMPUTE_FINAL});

    run_args.tensor_args.emplace(INPUT_TENSOR, input_tensor);
    if (tensor_args.indices.has_value()) {
        run_args.tensor_args.emplace(INPUT_INDICES_TENSOR, tensor_args.indices->mesh_tensor());
    }
    run_args.tensor_args.emplace(VALUES_TENSOR, value_tensor);
    run_args.tensor_args.emplace(INDEX_TENSOR, index_tensor);
    run_args.tensor_args.emplace(GATHERED_VALUES_TENSOR, gathered_values_tensor);
    if (!fused_stable_keys) {
        run_args.tensor_args.emplace(GATHERED_INDICES_TENSOR, std::get<3>(output_tensors)->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
