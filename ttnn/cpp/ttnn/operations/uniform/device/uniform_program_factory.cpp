// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <ctime>
#include <limits>
#include <random>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/tensor/types.hpp"
#include "uniform_device_operation.hpp"

namespace ttnn::operations::uniform {

using namespace tt;
using namespace tt::tt_metal;

namespace {
std::mt19937 rng(std::time(nullptr));
std::uniform_int_distribution<int32_t> distribution(1, std::numeric_limits<int32_t>::max());

uint32_t get_random_seed() { return distribution(rng); }

// Work split of the cache-miss build.
struct UniformWorkSplit {
    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t units_per_core_group_1 = 0;
    uint32_t units_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;
};

UniformWorkSplit uniform_work_split(Tensor& output) {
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
struct UniformCoreWork {
    CoreCoord core;
    uint32_t units_per_core;
    uint32_t tile_offset;
};

std::vector<UniformCoreWork> uniform_core_layout(const UniformWorkSplit& ws) {
    std::vector<UniformCoreWork> layout;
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
uint32_t uniform_stream_seed(const UniformDeviceOperation::operation_attributes_t& attrs) {
    return attrs.seed != 0 ? attrs.seed : get_random_seed();
}

// Inclusive, destination-representable bounds as the bit patterns the compute
// kernel expects; shared so the miss-build and the hit-patch cannot drift.
struct UniformRange {
    uint32_t lower_bound_bits;
    uint32_t upper_bound_bits;
};

UniformRange uniform_range(const UniformDeviceOperation::operation_attributes_t& attrs) {
    return {std::bit_cast<uint32_t>(attrs.lower_bound), std::bit_cast<uint32_t>(attrs.upper_bound)};
}
}  // namespace

static constexpr const char* WRITER_KERNEL_PATH = "ttnn/cpp/ttnn/operations/uniform/device/kernels/writer_uniform.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/uniform/device/kernels/compute_uniform.cpp";

static const KernelSpecName WRITER{"writer"};
static const KernelSpecName COMPUTE{"compute"};
static const DFBSpecName OUTPUT_DFB{"out"};
static const TensorParamName OUTPUT{"output"};

ttnn::device_operation::ProgramArtifacts UniformDeviceOperation::UniformProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output) {
    MeshDevice* device = output.device();
    const auto ws = uniform_work_split(output);
    const auto& all_cores = ws.all_cores;

    DataType output_dtype = output.dtype();
    auto out_data_format = datatype_to_dataformat_converter(output_dtype);
    const uint32_t dtype_tile_size = tile_size(out_data_format);

    constexpr uint32_t output_num_tiles = 2;

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ProgramSpec spec;
    spec.name = "uniform";
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    // Keep the SFPU destination in FP32, then let the packer perform the
    // destination-format conversion while writing this DFB. In particular,
    // FP32-to-BF16 rounding is handled in hardware instead of by a scalar
    // conversion loop in the writer kernel.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUTPUT_DFB,
        .entry_size = dtype_tile_size,
        .num_entries = output_num_tiles,
        .data_format_metadata = out_data_format,
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = WRITER_KERNEL_PATH,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_id", "num_tiles"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = COMPUTE_KERNEL_PATH,
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_id", "num_tiles"},
                .common_runtime_arg_names = {"seed", "lower_bound", "upper_bound", "device_tile_offset"},
            },
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = math_fidelity,
                .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                // Retain generated values in FP32 until packing so reduced destination
                // precision cannot cross the validated inclusive bounds.
                .enable_32_bit_dest = true,
                .double_buffer_dest = !dst_full_sync_en,
            },
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "uniform",
        .kernels = {WRITER, COMPUTE},
        .target_nodes = all_cores,
    });

    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    // Seed/range bounds are DYNAMIC (excluded from compute_program_hash): set here for the
    // cache-miss build, re-applied on every cache hit by override_runtime_arguments().
    const auto [lower_bound_bits, upper_bound_bits] = uniform_range(operation_attributes);
    compute_run_args.common_runtime_arg_values = {
        {"seed", uniform_stream_seed(operation_attributes)},
        {"lower_bound", lower_bound_bits},
        {"upper_bound", upper_bound_bits},
        {"device_tile_offset", 0u}};

    for (const auto& [core, units_per_core, tile_offset] : uniform_core_layout(ws)) {
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs UniformDeviceOperation::UniformProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Per-dispatch state is the compute kernel's seed/bounds (hash-excluded common args) and the output binding,
    // which the override must re-supply. The per-core args derive from the hashed output spec, so the cache-miss
    // values are kept.
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    const auto [lower_bound_bits, upper_bound_bits] = uniform_range(operation_attributes);
    compute_run_args.common_runtime_arg_values = {
        {"seed", uniform_stream_seed(operation_attributes)},
        {"lower_bound", lower_bound_bits},
        {"upper_bound", upper_bound_bits}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(compute_run_args)};
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    return run_args;
}

}  // namespace ttnn::operations::uniform
