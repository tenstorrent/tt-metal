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

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ttnn::operations::experimental::matmul_decode {

using namespace tt;
using namespace tt::tt_metal;

// Full width-sharded: B/output are width(N)-sharded; reader gathers full A onto every core.
ttnn::device_operation::ProgramArtifacts MatmulDecodeDeviceOperation::FullWidthSharded::create_program_artifacts(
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

    log_debug(
        tt::LogOp,
        "MatmulDecode: in0_tile_size: {}, in1_tile_size: {}, out_tile_size: {}",
        in0_tile_size,
        in1_tile_size,
        out_tile_size);

    const uint32_t inputA_tile_height = inputA_tile.get_height();
    const uint32_t inputA_tile_width = inputA_tile.get_width();
    const uint32_t inputB_tile_height = inputB_tile.get_height();
    const uint32_t inputB_tile_width = inputB_tile.get_width();
    const uint32_t output_tile_height = output_tile.get_height();
    const uint32_t output_tile_width = output_tile.get_width();

    TT_FATAL(
        inputA_tile_height == output_tile_height,
        "Input tensor A {} and output tile height {} must be equal",
        inputA_tile_height,
        output_tile_height);

    TT_FATAL(
        inputB_tile_height == tt::constants::TILE_HEIGHT,
        "Input tensor B {} tile height must be 32",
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

    log_debug(tt::LogOp, "MatmulDecode: inputA_tile: {}", inputA_tile);

    uint32_t M_tiles = div_up(operation_attributes.M, inputA_tile_height);
    uint32_t K_tiles = div_up(operation_attributes.K, tt::constants::TILE_HEIGHT);

    MeshDevice* device = input_tensor_a.device();
    auto inputA_core_range_set = input_tensor_a.memory_config().shard_spec().value().grid;
    auto inputB_core_range_set = input_tensor_b.memory_config().shard_spec().value().grid;
    auto output_core_range_set = output_tensor.memory_config().shard_spec().value().grid;
    TT_FATAL(
        inputB_core_range_set == output_core_range_set,
        "Input tensor A and output tensor must have the same core range set");

    auto all_compute_cores = inputA_core_range_set.merge(output_core_range_set);
    auto all_compute_cores_with_bbox = tt::tt_metal::CoreRangeSet(all_compute_cores.bounding_box());

    log_debug(tt::LogOp, "MatmulDecode: all_compute_cores: {}", all_compute_cores_with_bbox.str());

    std::array<uint32_t, 2> inputA_shard_shape = input_tensor_a.memory_config().shard_spec().value().shape;

    TT_FATAL(
        inputA_shard_shape[0] == (M_tiles * inputA_tile_height),
        "Input tensor A shard shape {} [0] must be equal to M_tiles {} * tile height {}",
        inputA_shard_shape[0],
        M_tiles,
        inputA_tile_height);
    TT_FATAL(
        inputA_shard_shape[1] % tt::constants::TILE_WIDTH == 0,
        "Input tensor A must have a width that is divisible by the tile width");
    uint32_t inA_K_tiles_per_core = inputA_shard_shape[1] / tt::constants::TILE_WIDTH;

    std::array<uint32_t, 2> inputB_shard_shape = input_tensor_b.memory_config().shard_spec().value().shape;
    TT_FATAL(
        inputB_shard_shape[0] == (K_tiles * tt::constants::TILE_HEIGHT),
        "Input tensor B shard shape {} [0] must be equal to K_tiles {} * tile height {}",
        inputB_shard_shape[0],
        K_tiles,
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        inputB_shard_shape[1] % tt::constants::TILE_WIDTH == 0,
        "Input tensor B must have a width that is divisible by the tile width");
    uint32_t inB_N_tiles_per_core = inputB_shard_shape[1] / tt::constants::TILE_WIDTH;

    const TensorParamName INPUT_A{"input_a"};
    const TensorParamName INPUT_B{"input_b"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName IN1{"in1"};
    const DFBSpecName OUT{"out"};
    const DFBSpecName FULL_IN0{"full_in0"};
    const SemaphoreSpecName STAGE_SEM{"stage"};
    const SemaphoreSpecName DONE_SEM{"done"};
    const KernelSpecName READER_NOC0{"reader_noc0"};
    const KernelSpecName READER_NOC1{"reader_noc1"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName COMPUTE_IDLE{"compute_idle"};

    ProgramSpec spec;
    spec.name = "matmul_decode_full_width_sharded";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_A, .spec = input_tensor_a.tensor_spec()},
        TensorParameter{.unique_id = INPUT_B, .spec = input_tensor_b.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
    };
    // Tiny tiles can give in0/in1/out different geometries; each DFB carries its own tile format.
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = IN1,
            .entry_size = in1_tile_size,
            .num_entries = K_tiles * inB_N_tiles_per_core,
            .data_format_metadata = in1_data_format,
            .tile_format_metadata = inputB_tile,
            .borrowed_from = INPUT_B,
        },
        DataflowBufferSpec{
            .unique_id = OUT,
            .entry_size = out_tile_size,
            .num_entries = M_tiles * inB_N_tiles_per_core,
            .data_format_metadata = out_data_format,
            .tile_format_metadata = output_tile,
            .borrowed_from = OUTPUT,
        },
        // The hubs multicast into full_in0 at their own address: one DFB over the rectangle has one address.
        DataflowBufferSpec{
            .unique_id = FULL_IN0,
            .entry_size = in0_tile_size,
            .num_entries = M_tiles * K_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = inputA_tile,
        },
    };
    // stage: senders bump owning hub after slice write; done: each hub bumps all cores after its mcast half.
    const uint32_t num_senders = inputA_core_range_set.num_cores();
    log_debug(tt::LogOp, "MatmulDecode: num_senders: {}", num_senders);
    spec.semaphores = {
        SemaphoreSpec{.unique_id = STAGE_SEM, .target_nodes = all_compute_cores_with_bbox},
        SemaphoreSpec{.unique_id = DONE_SEM, .target_nodes = all_compute_cores_with_bbox},
    };

    const CoreRange mcast_bbox = all_compute_cores_with_bbox.bounding_box();
    const CoreCoord hub0_logical = mcast_bbox.start_coord;
    const CoreCoord hub1_logical = mcast_bbox.end_coord;
    const CoreCoord mcast_start_phys = device->worker_core_from_logical_core(hub0_logical);
    const CoreCoord mcast_end_phys = device->worker_core_from_logical_core(hub1_logical);
    const uint32_t num_receivers = all_compute_cores_with_bbox.num_cores();
    const uint32_t shard_num_tiles = M_tiles * inA_K_tiles_per_core;
    const uint32_t split_H = num_senders / 2;

    TT_FATAL(
        num_receivers >= 2 && hub0_logical != hub1_logical,
        "full_width_sharded matmul_decode two-hub broadcast requires a compute rectangle of at least 2 cores");

    const KernelSpec::CompileTimeArgs reader_compile_time_args = {
        {"shard_num_tiles", shard_num_tiles},
        {"tile_size_bytes", in0_tile_size},
        {"num_senders", num_senders},
        {"num_receivers", num_receivers},
        {"mcast_x_start", static_cast<uint32_t>(mcast_start_phys.x)},
        {"mcast_y_start", static_cast<uint32_t>(mcast_start_phys.y)},
        {"mcast_x_end", static_cast<uint32_t>(mcast_end_phys.x)},
        {"mcast_y_end", static_cast<uint32_t>(mcast_end_phys.y)},
        {"hub0_noc_x", static_cast<uint32_t>(mcast_start_phys.x)},
        {"hub0_noc_y", static_cast<uint32_t>(mcast_start_phys.y)},
        {"hub1_noc_x", static_cast<uint32_t>(mcast_end_phys.x)},
        {"hub1_noc_y", static_cast<uint32_t>(mcast_end_phys.y)},
        {"split_H", split_H},
        {"in1_num_tiles", K_tiles * inB_N_tiles_per_core},
    };

    const std::vector<CoreCoord> sender_cores = corerange_to_cores(inputA_core_range_set, std::nullopt, true);
    std::map<CoreCoord, uint32_t> sender_id_by_core;
    for (uint32_t id = 0; id < sender_cores.size(); id++) {
        sender_id_by_core[sender_cores[id]] = id;
    }

    auto role_of = [&](const CoreCoord& core) -> HubRole {
        if (core == hub0_logical) {
            return HubRole::Hub0;
        }
        if (core == hub1_logical) {
            return HubRole::Hub1;
        }
        return HubRole::Plain;
    };

    TT_FATAL(
        M_tiles <= 8,
        "full_width_sharded matmul_decode requires out_block_h (= M_tiles) <= 8 so it fits in DST, but got M_tiles={} "
        "(M={}, inputA_tile_height={})",
        M_tiles,
        operation_attributes.M,
        inputA_tile_height);

    log_debug(
        tt::LogOp,
        "MatmulDecode: M_tiles: {}, K_tiles: {}, inB_N_tiles_per_core: {}, inA_K_tiles_per_core: {}",
        M_tiles,
        K_tiles,
        inB_N_tiles_per_core,
        inA_K_tiles_per_core);

    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/matmul_decode/device/kernels/";
    ProgramRunArgs run_args;

    // Pick NOC by traffic direction: hub0 mcasts on NOC0, hub1 on NOC1; senders use the NOC toward their hub.
    KernelRunArgs reader_noc0_run_args{.kernel = READER_NOC0};
    KernelRunArgs reader_noc1_run_args{.kernel = READER_NOC1};
    // A node's kernels: its reader, and the compute (a node off the output grid only drains the gathered A).
    std::map<std::vector<KernelSpecName>, std::vector<CoreRange>> nodes_by_kernels;
    for (const auto& core : corerange_to_cores(all_compute_cores_with_bbox, std::nullopt, true)) {
        const HubRole role = role_of(core);
        const auto it = sender_id_by_core.find(core);
        const bool is_sender = it != sender_id_by_core.end();
        const uint32_t sender_id = is_sender ? it->second : 0;
        const bool on_noc0 = role == HubRole::Hub0 || (role == HubRole::Plain && is_sender && sender_id >= split_H);
        AddRuntimeArgsForNode(
            (on_noc0 ? reader_noc0_run_args : reader_noc1_run_args).runtime_arg_values,
            core,
            {{"is_sender", static_cast<uint32_t>(is_sender)},
             {"sender_id", sender_id},
             {"role", static_cast<uint32_t>(role)}});
        const bool is_output_core = output_core_range_set.contains(core);
        nodes_by_kernels[{on_noc0 ? READER_NOC0 : READER_NOC1, is_output_core ? COMPUTE : COMPUTE_IDLE}].emplace_back(
            core, core);
    }

    auto add_reader = [&](const KernelSpecName& name, NOC noc, KernelRunArgs& reader_run_args) {
        if (reader_run_args.runtime_arg_values.empty()) {
            return;
        }
        spec.kernels.push_back(KernelSpec{
            .unique_id = name,
            .source = kernel_dir + "dataflow/reader_full_width_sharded.cpp",
            .dfb_bindings = {ProducerOf(IN1, "in1"), ProducerOf(FULL_IN0, "full_in0")},
            .semaphore_bindings =
                {SemaphoreBinding{.semaphore_spec_name = STAGE_SEM, .accessor_name = "stage"},
                 SemaphoreBinding{.semaphore_spec_name = DONE_SEM, .accessor_name = "done"}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_A, .accessor_name = "in0"}},
            .compile_time_args = reader_compile_time_args,
            .runtime_arg_schema = {.runtime_arg_names = {"is_sender", "sender_id", "role"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_1, .noc = noc}},
        });
        run_args.kernel_run_args.push_back(std::move(reader_run_args));
    };
    add_reader(READER_NOC0, NOC::NOC_0, reader_noc0_run_args);
    add_reader(READER_NOC1, NOC::NOC_1, reader_noc1_run_args);

    // Legacy compute kernels compile at -O3. compute binds out as producer and consumer: nothing else drains it.
    const KernelSpec::CompileTimeArgs compute_compile_time_args = {
        {"M_tiles", M_tiles},
        {"K_tiles", K_tiles},
        {"N_tiles_per_core", inB_N_tiles_per_core},
        {"inA_K_tiles_per_core", inA_K_tiles_per_core},
    };
    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = kernel_dir + "compute/compute_full_width_sharded.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {ConsumerOf(FULL_IN0, "full_in0"), ConsumerOf(IN1, "in1"), ProducerOf(OUT, "out"), ConsumerOf(OUT, "out")},
        .compile_time_args = compute_compile_time_args,
        .hw_config = ComputeHardwareConfig{},
    });

    bool has_idle_cores = false;
    for (const auto& [kernels, ranges] : nodes_by_kernels) {
        std::string name;
        for (const auto& kernel : kernels) {
            name += (name.empty() ? "" : "+") + *kernel;
            has_idle_cores |= kernel == COMPUTE_IDLE;
        }
        spec.work_units.push_back(WorkUnitSpec{
            .name = std::move(name),
            .kernels = kernels,
            .target_nodes = CoreRangeSet(ranges),
        });
    }
    if (has_idle_cores) {
        spec.kernels.push_back(KernelSpec{
            .unique_id = COMPUTE_IDLE,
            .source = kernel_dir + "compute/compute_full_width_sharded.cpp",
            .compiler_options = {.defines = {{"DRAIN_ONLY", "1"}}, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings = {ConsumerOf(FULL_IN0, "full_in0"), ConsumerOf(IN1, "in1")},
            .compile_time_args = compute_compile_time_args,
            .hw_config = ComputeHardwareConfig{},
        });
    }

    run_args.tensor_args = {
        {INPUT_A, input_tensor_a.mesh_tensor()},
        {INPUT_B, input_tensor_b.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
    };
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::matmul_decode
