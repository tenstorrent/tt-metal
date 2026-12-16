// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <ctime>
#include <random>
#include <string>

#include "bernoulli_device_operation.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::bernoulli {

using namespace tt;
using namespace tt::tt_metal;

namespace {
std::mt19937 rng(std::time(nullptr));
// Every nonzero 32-bit seed: one seed keys the whole output, so a narrow range would repeat whole masks.
std::uniform_int_distribution<uint32_t> dist(1);
uint32_t get_random_seed() { return dist(rng); }

// Work split of the cache-miss build.
struct BernoulliWorkSplit {
    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t units_per_core_group_1 = 0;
    uint32_t units_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;
};

BernoulliWorkSplit bernoulli_work_split(const Tensor& output) {
    auto grid = output.device()->compute_with_storage_grid_size();
    uint32_t units_to_divide = output.physical_volume() / constants::TILE_HW;
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2] =
        split_work_to_cores(grid, units_to_divide);
    auto cores = grid_to_cores(num_cores, grid.x, grid.y);
    return {
        num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        units_per_core_group_1,
        units_per_core_group_2,
        std::move(cores)};
}

// Per-core work assignment: core-group selection and tile_offset accumulation.
struct BernoulliCoreWork {
    CoreCoord core;
    uint32_t units_per_core;
    uint32_t tile_offset;
};
std::vector<BernoulliCoreWork> bernoulli_core_layout(const BernoulliWorkSplit& ws) {
    std::vector<BernoulliCoreWork> layout;
    layout.reserve(ws.cores.size());
    uint32_t tile_offset = 0;
    for (const auto& core : ws.cores) {
        uint32_t units_per_core;
        if (ws.core_group_1.contains(core)) {
            units_per_core = ws.units_per_core_group_1;
        } else if (ws.core_group_2.contains(core)) {
            units_per_core = ws.units_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }
        layout.push_back({core, units_per_core, tile_offset});
        tile_offset += units_per_core;
    }
    return layout;
}

// Seed of the stream every core draws from: each value is a function of the seed and its tile and position, so
// the cores share it. Seed 0 asks for a fresh random seed on every dispatch.
uint32_t bernoulli_stream_seed(const BernoulliDeviceOperation::operation_attributes_t& attrs) {
    return attrs.seed != 0 ? attrs.seed : get_random_seed();
}
}  // namespace

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const DFBSpecName IN_DFB{"in"};
const DFBSpecName INTERMED_DFB{"intermed"};
const ScratchpadSpecName INTERMED1{"intermed1"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};

ttnn::device_operation::ProgramArtifacts BernoulliDeviceOperation::BernoulliProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    const Tensor& input = tensor_args.input;

    MeshDevice* device = output.device();
    const auto ws = bernoulli_work_split(output);
    const auto& all_cores = ws.all_cores;

    ProgramSpec spec;
    spec.name = "bernoulli";
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    // ---- Dataflow buffers ----

    constexpr uint32_t num_tiles = 2;
    auto in_data_format = datatype_to_dataformat_converter(input.dtype());
    const uint32_t in_dtype_tile_size = tile_size(in_data_format);

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_DFB,
        .entry_size = in_dtype_tile_size,
        .num_entries = num_tiles,
        .data_format_metadata = in_data_format,
    });

    const uint32_t float32_tile_size = tile_size(tt::DataFormat::Float32);

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INTERMED_DFB,
        .entry_size = float32_tile_size,
        .num_entries = num_tiles,
        .data_format_metadata = tt::DataFormat::Float32,
    });

    auto out_data_format = datatype_to_dataformat_converter(output.dtype());
    const uint32_t out_dtype_tile_size = tile_size(out_data_format);

    // The writer's staging tile for the output: writer-private, never pushed.
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = INTERMED1, .size_per_node = out_dtype_tile_size});

    // ---- Kernels ----

    const std::string kernels_dir_path = "ttnn/cpp/ttnn/operations/bernoulli/device/kernels/";

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = kernels_dir_path + "reader_bernoulli.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_id", "num_tiles"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    KernelSpec::CompilerOptions::Defines writer_defines;
    switch (input.dtype()) {
        case DataType::BFLOAT16: writer_defines.emplace("INPUT_DTYPE_BFLOAT16", "1"); break;
        case DataType::FLOAT32: writer_defines.emplace("INPUT_DTYPE_FLOAT32", "1"); break;
        default: break;
    }
    switch (output.dtype()) {
        case DataType::BFLOAT16: writer_defines.emplace("OUTPUT_DTYPE_BFLOAT16", "1"); break;
        case DataType::FLOAT32: writer_defines.emplace("OUTPUT_DTYPE_FLOAT32", "1"); break;
        default: break;
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = kernels_dir_path + "writer_bernoulli.cpp",
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN_DFB,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED_DFB,
                    .accessor_name = "intermed",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .scratchpad_bindings = {{.scratchpad_spec_name = INTERMED1, .accessor_name = "intermed1"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_id", "num_tiles"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = kernels_dir_path + "compute_bernoulli.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = INTERMED_DFB,
            .accessor_name = "intermed",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_id", "num_tiles"},
                .common_runtime_arg_names = {"seed"},
            },
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = math_fidelity,
                .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                .enable_32_bit_dest = true,  // must always be true, otherwise generated floats are in [0.4, 0.5]
                .double_buffer_dest = !dst_full_sync_en,
            },
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "bernoulli",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = all_cores,
    });

    // ---- Runtime args per core ----

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    // seed is DYNAMIC (excluded from compute_program_hash): set here for the cache-miss
    // build, re-applied on every cache hit via override_runtime_arguments().
    compute_run_args.common_runtime_arg_values = {{"seed", bernoulli_stream_seed(operation_attributes)}};

    for (const auto& [core, units_per_core, tile_offset] : bernoulli_core_layout(ws)) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});

        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs BernoulliDeviceOperation::BernoulliProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Per-dispatch state is the compute seed (hash-excluded common arg) and the input/output bindings, which the
    // override must re-supply. The per-core args derive from the hashed output spec, so the cache-miss values are
    // kept.
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    compute_run_args.common_runtime_arg_values = {{"seed", bernoulli_stream_seed(operation_attributes)}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(compute_run_args)};
    run_args.tensor_args.emplace(INPUT, tensor_args.input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    return run_args;
}

}  // namespace ttnn::operations::bernoulli
