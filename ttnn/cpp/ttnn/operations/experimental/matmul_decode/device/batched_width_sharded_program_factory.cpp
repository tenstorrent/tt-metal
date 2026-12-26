// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_decode_device_operation.hpp"
#include "tt-metalium/data_formats/tile_constants.hpp"
#include "tt-metalium/vocabulary/core_coord.hpp"
#include "tt-metalium/vocabulary/shape.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <optional>
#include <string>
#include <vector>

namespace ttnn::operations::experimental::matmul_decode {

using namespace tt;
using namespace tt::tt_metal;

// Batched width-sharded: weights folded along batch and N; block-diagonal, no cross-core reduction.
ttnn::device_operation::ProgramArtifacts MatmulDecodeDeviceOperation::BatchedWidthSharded::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;
    auto& output_tensor = tensor_return_value;

    const tt::DataFormat in0_data_format = datatype_to_dataformat_converter(input_tensor_a.dtype());
    const tt::DataFormat in1_data_format = datatype_to_dataformat_converter(input_tensor_b.dtype());
    const tt::DataFormat out_data_format = datatype_to_dataformat_converter(output_tensor.dtype());

    const auto& inputA_tile = input_tensor_a.tensor_spec().tile();
    const auto& inputB_tile = input_tensor_b.tensor_spec().tile();
    const auto& output_tile = output_tensor.tensor_spec().tile();
    const uint32_t in0_tile_size = inputA_tile.get_tile_size(in0_data_format);
    const uint32_t in1_tile_size = inputB_tile.get_tile_size(in1_data_format);
    const uint32_t out_tile_size = output_tile.get_tile_size(out_data_format);

    const uint32_t inputA_tile_height = inputA_tile.get_height();
    const uint32_t inputA_tile_width = inputA_tile.get_width();
    const uint32_t inputB_tile_height = inputB_tile.get_height();
    const uint32_t inputB_tile_width = inputB_tile.get_width();
    const uint32_t output_tile_height = output_tile.get_height();
    const uint32_t output_tile_width = output_tile.get_width();

    TT_FATAL(
        inputA_tile_height == output_tile_height,
        "Input tensor A tile height {} and output tile height {} must be equal",
        inputA_tile_height,
        output_tile_height);
    TT_FATAL(
        inputB_tile_height == tt::constants::TILE_HEIGHT,
        "Input tensor B tile height {} must be 32",
        inputB_tile_height);
    TT_FATAL(
        inputA_tile_width == tt::constants::TILE_WIDTH,
        "Input tensor A tile width {} must be equal to the tile width 32",
        inputA_tile_width);
    TT_FATAL(
        inputB_tile_width == tt::constants::TILE_WIDTH,
        "Input tensor B tile width {} must be equal to the tile width 32",
        inputB_tile_width);
    TT_FATAL(
        output_tile_width == tt::constants::TILE_WIDTH,
        "Output tensor tile width {} must be equal to the tile width 32",
        output_tile_width);

    const uint32_t batch = operation_attributes.batch;
    const uint32_t b_blocks = operation_attributes.b_blocks;
    const uint32_t n_blocks = operation_attributes.n_blocks;
    const uint32_t Bc = batch / b_blocks;                   // batches per core
    const uint32_t Nc = operation_attributes.N / n_blocks;  // N per core

    const uint32_t M_tiles = div_up(operation_attributes.M, inputA_tile_height);
    const uint32_t K_tiles = div_up(operation_attributes.K, tt::constants::TILE_HEIGHT);
    const uint32_t Nc_tiles = div_up(Nc, tt::constants::TILE_WIDTH);

    TT_FATAL(
        M_tiles <= 8,
        "batched matmul_decode requires out_block_h (= M_tiles) <= 8 so it fits in DST, but got M_tiles={} (M={}, "
        "inputA_tile_height={})",
        M_tiles,
        operation_attributes.M,
        inputA_tile_height);

    const std::array<uint32_t, 2> inputA_shard_shape = input_tensor_a.memory_config().shard_spec().value().shape;
    TT_FATAL(
        inputA_shard_shape[1] % tt::constants::TILE_WIDTH == 0,
        "Input tensor A shard width {} must be divisible by the tile width {}",
        inputA_shard_shape[1],
        tt::constants::TILE_WIDTH);
    const uint32_t inA_K_tiles_per_core = inputA_shard_shape[1] / tt::constants::TILE_WIDTH;

    const std::array<uint32_t, 2> inputB_shard_shape = input_tensor_b.memory_config().shard_spec().value().shape;
    const uint32_t b_shard_K_tiles = inputB_shard_shape[0] / tt::constants::TILE_HEIGHT;  // = Bc * K_tiles

    const auto inputA_core_range_set = input_tensor_a.memory_config().shard_spec().value().grid;
    const auto inputB_core_range_set = input_tensor_b.memory_config().shard_spec().value().grid;

    const uint32_t num_B_cores = inputB_core_range_set.num_cores();
    TT_FATAL(
        num_B_cores == b_blocks * n_blocks,
        "batched matmul_decode expects B sharded across b_blocks * n_blocks = {} * {} = {} cores, but got {}",
        b_blocks,
        n_blocks,
        b_blocks * n_blocks,
        num_B_cores);

    log_debug(
        tt::LogOp,
        "MatmulDecode(batched): batch={}, b_blocks={}, n_blocks={}, Bc={}, Nc={}, M_tiles={}, K_tiles={}, "
        "Nc_tiles={}, num_B_cores={}",
        batch,
        b_blocks,
        n_blocks,
        Bc,
        Nc,
        M_tiles,
        K_tiles,
        Nc_tiles,
        num_B_cores);

    const uint32_t N_tiles = div_up(operation_attributes.N, tt::constants::TILE_WIDTH);

    const uint32_t out_block_num_tiles = Bc * M_tiles * Nc_tiles;
    const uint32_t full_in0_num_tiles = Bc * M_tiles * K_tiles;
    const uint32_t block_slice_tiles = Bc * M_tiles * inA_K_tiles_per_core;
    const uint32_t in1_num_tiles = b_shard_K_tiles * Nc_tiles;
    const uint32_t num_senders = inputA_core_range_set.num_cores();

    const TensorParamName INPUT_A{"input_a"};
    const TensorParamName INPUT_B{"input_b"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName IN1{"in1"};            // this core's weight block (resident)
    const DFBSpecName OUT{"out"};            // this core's output block (compute -> writer)
    const DFBSpecName FULL_IN0{"full_in0"};  // gathered full A
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/matmul_decode/device/kernels/";

    ProgramSpec spec;
    spec.name = "matmul_decode_batched_width_sharded";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_A, .spec = input_tensor_a.tensor_spec()},
        TensorParameter{.unique_id = INPUT_B, .spec = input_tensor_b.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
    };
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = IN1,
            .entry_size = in1_tile_size,
            .num_entries = in1_num_tiles,
            .data_format_metadata = in1_data_format,
            .tile_format_metadata = inputB_tile,
            .borrowed_from = INPUT_B,
        },
        DataflowBufferSpec{
            .unique_id = OUT,
            .entry_size = out_tile_size,
            .num_entries = out_block_num_tiles,
            .data_format_metadata = out_data_format,
            .tile_format_metadata = output_tile,
        },
        DataflowBufferSpec{
            .unique_id = FULL_IN0,
            .entry_size = in0_tile_size,
            .num_entries = full_in0_num_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = inputA_tile,
        },
    };

    // The reader gathers its batch block's rows of every A shard by shard id: the senders in K order.
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_dir + "dataflow/reader_batched_width_sharded.cpp",
        .dfb_bindings = {ProducerOf(IN1, "in1"), ProducerOf(FULL_IN0, "full_in0")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_A, .accessor_name = "in0"}},
        .compile_time_args =
            {{"block_slice_tiles", block_slice_tiles},
             {"tile_size_bytes", in0_tile_size},
             {"num_senders", num_senders},
             {"in1_num_tiles", in1_num_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"b_idx"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1}},
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = kernel_dir + "dataflow/writer_batched_width_sharded.cpp",
        .dfb_bindings = {ConsumerOf(OUT, "out")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "out"}},
        .compile_time_args = {{"Bc", Bc}, {"M_tiles", M_tiles}, {"Nc_tiles", Nc_tiles}, {"N_tiles", N_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"b_idx", "n_idx"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}},
    };

    // Legacy compute kernels compile at -O3.
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kernel_dir + "compute/compute_batched_width_sharded.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {ConsumerOf(FULL_IN0, "full_in0"), ConsumerOf(IN1, "in1"), ProducerOf(OUT, "out")},
        .compile_time_args =
            {{"M_tiles", M_tiles},
             {"K_tiles", K_tiles},
             {"Nc_tiles", Nc_tiles},
             {"Bc", Bc},
             {"inA_K_tiles_per_core", inA_K_tiles_per_core}},
        .hw_config = ComputeHardwareConfig{},
    };

    ProgramRunArgs run_args;
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    const std::vector<CoreCoord> b_cores = corerange_to_cores(inputB_core_range_set, std::nullopt, true);
    for (uint32_t idx = 0; idx < b_cores.size(); idx++) {
        const uint32_t b_idx = idx / n_blocks;
        const uint32_t n_idx = idx % n_blocks;
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, b_cores[idx], {{"b_idx", b_idx}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, b_cores[idx], {{"b_idx", b_idx}, {"n_idx", n_idx}});
    }
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));
    spec.work_units = {WorkUnitSpec{
        .name = "matmul_decode_batched", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = inputB_core_range_set}};

    run_args.tensor_args = {
        {INPUT_A, input_tensor_a.mesh_tensor()},
        {INPUT_B, input_tensor_b.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
    };
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::matmul_decode
