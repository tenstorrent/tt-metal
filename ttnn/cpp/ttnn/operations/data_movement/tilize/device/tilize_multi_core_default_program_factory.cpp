// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include "tilize_multi_core_default_program_factory.hpp"
#include "ttnn/operations/data_movement/tilize/device/tilize_device_operation.hpp"

#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/llk2_datamove_select.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

uint32_t TilizeMultiCoreDefaultProgramFactory::num_reader_threads(
    const TilizeParams& operation_attributes, const TilizeInputs& tensor_args) {
    const auto& a = tensor_args.input_tensor;
    auto* device = a.device();
    if (device->arch() != tt::ARCH::QUASAR) {
        return 1;
    }
    // Every DM kernel a program launches delays the start of all of them, so a second reader pays only when a
    // core holds min_blocks_per_core_for_second_reader blocks or more. Each reader keeps one block of reads in
    // flight, and the reads of all clusters share the NoC and, for a DRAM input, the DRAM links. Once those are
    // busy a second block in flight only delays the block the compute kernel is waiting for, so a wide block
    // keeps one reader, and a DRAM input does so from a smaller block on. With two readers the compute kernel is
    // the limit, and a third or fourth reader adds only its start-up.
    constexpr uint32_t min_blocks_per_core_for_second_reader = 4;
    constexpr uint32_t max_block_bytes_for_second_reader = 64 * 1024;
    constexpr uint32_t max_block_tiles_for_second_reader_from_dram = 2;

    const auto& tile = operation_attributes.tile;
    const uint64_t tiles_per_block = tt::div_up(a.logical_shape()[-1], tile.get_width());
    const uint64_t input_block_bytes =
        tiles_per_block * tile.get_tile_size(datatype_to_dataformat_converter(a.dtype()));
    const bool block_allows_second_reader = a.memory_config().buffer_type() == BufferType::DRAM
                                                ? tiles_per_block <= max_block_tiles_for_second_reader_from_dram
                                                : input_block_bytes <= max_block_bytes_for_second_reader;
    if (!block_allows_second_reader) {
        return 1;
    }

    const auto output_spec = TilizeDeviceOperation::compute_output_specs(operation_attributes, tensor_args);
    const uint64_t num_tiles = output_spec.compute_packed_buffer_size_bytes() / output_spec.compute_page_size_bytes();
    const auto grid = device->compute_with_storage_grid_size();
    const size_t grid_area = operation_attributes.sub_core_grids.has_value()
                                 ? operation_attributes.sub_core_grids->num_cores()
                                 : grid.x * grid.y;
    const uint32_t blocks_per_core =
        std::get<1>(ttnn::compute_ncores(grid_area, tt::div_up(num_tiles, tiles_per_block)));
    if (blocks_per_core < min_blocks_per_core_for_second_reader) {
        return 1;
    }

    // L1 is asked last, so that the answer, and with it the program hash, does not change with L1 for a program
    // that keeps one reader anyway. Each reader's block is reserved in the input ring: two input blocks in flight
    // and the one-block output ring.
    const uint64_t output_block_bytes =
        tiles_per_block * tile.get_tile_size(datatype_to_dataformat_converter(operation_attributes.output_dtype));
    return 2 * input_block_bytes + output_block_bytes <= ttnn::operations::core::usable_program_l1_capacity(device) ? 2
                                                                                                                    : 1;
}

ttnn::device_operation::ProgramArtifacts TilizeMultiCoreDefaultProgramFactory::create_program_artifacts(
    const TilizeParams& operation_attributes, const TilizeInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& a = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;
    const auto& sub_core_grids = operation_attributes.sub_core_grids;
    const uint32_t tile_width = operation_attributes.tile.get_width();
    const uint32_t tile_height = operation_attributes.tile.get_height();

    tt::DataFormat input_data_format = datatype_to_dataformat_converter(a.dtype());
    uint32_t input_single_tile_size = operation_attributes.tile.get_tile_size(input_data_format);
    tt::DataFormat output_data_format = datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = operation_attributes.tile.get_tile_size(output_data_format);
    bool fp32_llk_acc = a.dtype() == DataType::FLOAT32 || a.dtype() == DataType::FP8_E4M3 ||
                        output.dtype() == DataType::FP8_E4M3 || output.dtype() == DataType::BFLOAT8_B ||
                        a.dtype() == DataType::UINT8;

    const auto* src0_buffer = &a.mesh_buffer();
    const auto* dst_buffer = &output.mesh_buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    auto logical_shape = a.logical_shape();
    uint32_t logical_width = logical_shape[-1];
    uint32_t ntiles_per_block = tt::div_up(logical_width, tile_width);
    uint32_t ntiles = dst_buffer->num_pages();
    uint32_t nblocks = tt::div_up(ntiles, ntiles_per_block);
    auto* device = a.device();
    auto grid_size = device->compute_with_storage_grid_size();
    CoreRange default_cores({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    CoreRangeSet default_grid(default_cores);
    CoreRangeSet available_grid = sub_core_grids.has_value() ? sub_core_grids.value() : default_grid;

    auto [ncores, all_cores, core_range, core_range_cliff, nblocks_per_core, nblocks_per_core_cliff] =
        ttnn::split_blocks_for_tilize(available_grid, nblocks);

    // Reader compile-time args (sharded input can span multiple pages per row).
    uint32_t page_size = src0_buffer->page_size();
    uint32_t num_pages_in_row = 1;
    uint32_t size_of_valid_data_in_last_page_in_row = page_size;
    if (a.is_sharded()) {
        uint32_t shard_width =
            a.shard_spec().has_value() ? a.shard_spec().value().shape[1] : a.nd_shard_spec().value().shard_shape[-1];
        num_pages_in_row = tt::div_up(logical_width,
                                      shard_width);  // Compute number of pages in one tensor row.
        uint32_t padding_size =
            (num_pages_in_row * page_size) -
            (a.logical_shape()[-1] * a.element_size());  // Compute padding size for the last page in the row.
        size_of_valid_data_in_last_page_in_row = page_size - padding_size;
    }

    // ---- Metal 2.0 spec resource names (function-local) ----
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_FULL{"compute_full"};
    const KernelSpecName COMPUTE_CLIFF{"compute_cliff"};

    // ---- Dataflow buffers (local staging) ----
    // On Quasar the tile_height * num_pages_in_row stick reads of every tile-row block can be shared by two reader
    // harts, each filling whole blocks (BLOCKED pattern, one block per thread in flight, each thread on its own NoC
    // transaction ID), and the writer can take one barrier per block instead of one flush per tile. Whether either
    // pays depends on the work per core, on the block, and on where the tensors live; num_reader_threads() holds
    // the rule for the readers. One reader's rings are the size of the WH/BH ones.
    //
    // Batched writer: its barrier waits for the write acknowledgements, a short wait for an L1 output and a round
    // trip over a DRAM link otherwise, while the per-tile writer only waits for each tile to leave L1. One barrier
    // per block therefore pays from 8 tiles per block, and into L1 already from 2 when the block does not have
    // to wait for a single reader.
    //
    // A block that gets one reader and the per-tile writer runs the kernels WH/BH run, which keep one hart each
    // and the one-block ring. One reader with the batched writer still runs the Quasar reader, with one thread.
    const uint32_t reader_threads = num_reader_threads(operation_attributes, tensor_args);
    bool batched_writer = false;
    if (device->arch() == tt::ARCH::QUASAR) {
        const bool output_in_dram = output.memory_config().buffer_type() == BufferType::DRAM;
        batched_writer = ntiles_per_block >= ((output_in_dram || reader_threads == 1) ? 8u : 2u);
    }
    const bool quasar_reader = reader_threads > 1 || batched_writer;
    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = ntiles_per_block * reader_threads,
        .data_format_metadata = input_data_format,
        .tile_format_metadata = operation_attributes.tile,
    };
    // The batched writer lays a batch out by stepping one address from the ring's read pointer, so the output ring
    // must stay a whole number of batches; it is one block, and the batch is one block.
    DataflowBufferSpec output_dfb{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = ntiles_per_block,
        .data_format_metadata = output_data_format,
        .tile_format_metadata = operation_attributes.tile,
    };

    TensorParameter input_param{.unique_id = INPUT, .spec = a.tensor_spec()};
    TensorParameter output_param{.unique_id = OUTPUT, .spec = output.tensor_spec()};

    KernelSpec reader{
        .unique_id = READER,
        .source = quasar_reader ? "ttnn/cpp/ttnn/operations/data_movement/tilize/device/kernels/dataflow/"
                                    "reader_unary_stick_layout_split_rows_multicore_threads.cpp"
                                  : "ttnn/cpp/ttnn/operations/data_movement/tilize/device/kernels/dataflow/"
                                    "reader_unary_stick_layout_split_rows_multicore.cpp",
        .num_threads = reader_threads,
        .dfb_bindings =
            {quasar_reader ? BlockedProducerOf(INPUT_DFB, "in", ntiles_per_block)
                             : DFBBinding{
                                   .dfb_spec_name = INPUT_DFB,
                                   .accessor_name = "in",
                                   .endpoint_type = DFBEndpointType::PRODUCER,
                               }},
        .tensor_bindings = {TensorBinding{
            .tensor_parameter_name = INPUT,
            .accessor_name = "src",
        }},
        .compile_time_args =
            {{"tile_height", tile_height},
             {"num_pages_in_row", num_pages_in_row},
             {"size_of_valid_data_in_last_page_in_row", size_of_valid_data_in_last_page_in_row}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"num_rows", "num_tiles_per_block", "block_width_size", "num_full_blocks_in_row", "start_page_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = batched_writer ? "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                   "writer_unary_interleaved_start_id_batched.cpp"
                                 : "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                   "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{
            .tensor_parameter_name = OUTPUT,
            .accessor_name = "dst",
        }},
        .compile_time_args = batched_writer ? KernelSpec::CompileTimeArgs{{"pages_per_batch", ntiles_per_block}}
                                            : KernelSpec::CompileTimeArgs{},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    auto make_compute = [&](const KernelSpecName& id, uint32_t nblocks_per_core_arg) {
        ComputeHardwareConfig compute_cfg;
        compute_cfg.enable_32_bit_dest = fp32_llk_acc;
        // UInt8 uses 32-bit dest as integer (not float): do not enable FP32 unpack-to-dest mode.
        if (fp32_llk_acc && a.dtype() != DataType::UINT8) {
            compute_cfg.unpack_modes.emplace(INPUT_DFB, UnpackMode::UnpackToDest);
        }
        // Quasar gets only the common fields set above; WH/BH use compute_cfg as is.
        ComputeHardwareConfig compute_hw = compute_cfg;
        if (device->arch() == tt::ARCH::QUASAR) {
            ComputeHardwareConfig compute_cfg_gen2;
            compute_cfg_gen2.enable_32_bit_dest = compute_cfg.enable_32_bit_dest;
            compute_cfg_gen2.unpack_modes = compute_cfg.unpack_modes;  // TODO(#52269): copied from WH/BH
            // Quasar unpacks Int32 only into DEST.
            if (a.dtype() == DataType::INT32) {
                compute_cfg_gen2.enable_32_bit_dest = true;
                compute_cfg_gen2.unpack_modes.insert({INPUT_DFB, UnpackMode::UnpackToDest});
            }
            compute_hw = compute_cfg_gen2;
        }
        return KernelSpec{
            .unique_id = id,
            .source = "ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = INPUT_DFB,
                     .accessor_name = "in",
                     .endpoint_type = DFBEndpointType::CONSUMER,
                 },
                 DFBBinding{
                     .dfb_spec_name = OUTPUT_DFB,
                     .accessor_name = "out",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                 }},
            .compile_time_args =
                {{"per_core_block_cnt", nblocks_per_core_arg}, {"per_core_block_tile_cnt", ntiles_per_block}},
            .hw_config = std::move(compute_hw),
        };
    };

    const bool has_full = !core_range.ranges().empty();
    const bool has_cliff = !core_range_cliff.empty();

    Group<KernelSpec> kernels;
    kernels.push_back(reader);
    kernels.push_back(writer);
    if (has_full) {
        kernels.push_back(make_compute(COMPUTE_FULL, nblocks_per_core));
    }
    if (has_cliff) {
        kernels.push_back(make_compute(COMPUTE_CLIFF, nblocks_per_core_cliff));
    }

    // Reader/writer span all_cores; each compute instance runs on its (disjoint) node group, so each
    // node's INPUT/OUTPUT DFB instance still sees exactly one producer and one consumer (ordinary 1:1).
    Group<WorkUnitSpec> work_units;
    if (has_full) {
        work_units.push_back(WorkUnitSpec{
            .name = "tilize_full",
            .kernels = {READER, WRITER, COMPUTE_FULL},
            .target_nodes = core_range,
        });
    }
    if (has_cliff) {
        work_units.push_back(WorkUnitSpec{
            .name = "tilize_cliff",
            .kernels = {READER, WRITER, COMPUTE_CLIFF},
            .target_nodes = core_range_cliff,
        });
    }

    ProgramSpec spec{
        .name = "tilize_multi_core",
        .kernels = std::move(kernels),
        .dataflow_buffers = {input_dfb, output_dfb},
        .tensor_parameters = {input_param, output_param},
        .work_units = std::move(work_units),
    };

    // ---- Run args (per-node, in the legacy core order) ----
    ProgramRunArgs run_args;
    KernelRunArgs reader_ra{.kernel = READER};
    KernelRunArgs writer_ra{.kernel = WRITER};

    const bool cliff = has_cliff;
    uint32_t ncores_full = ncores - (cliff ? 1 : 0);
    uint32_t tile_start_id = 0;
    uint32_t page_start_id = 0;
    const auto& cores = corerange_to_cores(available_grid);
    for (uint32_t i = 0; i < ncores_full; ++i) {
        const CoreCoord& core = cores[i];
        AddRuntimeArgsForNode(
            reader_ra.runtime_arg_values,
            core,
            {{"num_rows", nblocks_per_core * tile_height},
             {"num_tiles_per_block", ntiles_per_block},
             {"block_width_size", page_size},
             {"num_full_blocks_in_row", uint32_t{1}},
             {"start_page_id", page_start_id}});
        AddRuntimeArgsForNode(
            writer_ra.runtime_arg_values,
            core,
            {{"num_pages", ntiles_per_block * nblocks_per_core}, {"start_id", tile_start_id}});

        tile_start_id += ntiles_per_block * nblocks_per_core;
        page_start_id += tile_height * nblocks_per_core * num_pages_in_row;
    }
    if (cliff) {
        const CoreCoord& core = cores[ncores_full];
        AddRuntimeArgsForNode(
            reader_ra.runtime_arg_values,
            core,
            {{"num_rows", nblocks_per_core_cliff * tile_height},
             {"num_tiles_per_block", ntiles_per_block},
             {"block_width_size", page_size},
             {"num_full_blocks_in_row", uint32_t{1}},
             {"start_page_id", page_start_id}});
        AddRuntimeArgsForNode(
            writer_ra.runtime_arg_values,
            core,
            {{"num_pages", ntiles_per_block * nblocks_per_core_cliff}, {"start_id", tile_start_id}});
    }

    run_args.kernel_run_args = {std::move(reader_ra), std::move(writer_ra)};
    run_args.tensor_args = {{INPUT, a.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};

    // LLK 2.0: with the switch on, the ported compute kernels of this program are their 2.0 twins.
    ttnn::operations::llk2_datamove::select_compute_kernels(
        spec, "TilizeDeviceOperation", operation_attributes.llk2, tensor_args.input_tensor.device()->arch());
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs TilizeMultiCoreDefaultProgramFactory::override_runtime_arguments(
    const TilizeParams& /*operation_attributes*/,
    const TilizeInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Every shape-derived arg is baked; only the input/output buffer addresses move on a cache hit
    // (this replaces the legacy patch_tilize_kernel_slot0 slot-0 re-point).
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    ProgramRunArgs params;
    params.tensor_args = {{INPUT, tensor_args.input_tensor.mesh_tensor()}, {OUTPUT, tensor_return_value.mesh_tensor()}};
    return params;
}

}  // namespace ttnn::prim
