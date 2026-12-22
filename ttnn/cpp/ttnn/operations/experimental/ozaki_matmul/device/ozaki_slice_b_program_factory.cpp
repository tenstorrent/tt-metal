// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_program_factory.hpp"
#include "ozaki_common.hpp"

#include <algorithm>
#include <set>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t kInputCbPages = 32u;
constexpr uint32_t kOutputCbSlots = 8u;

CoreRangeSet make_core_range_set(const std::vector<CoreCoord>& cores) {
    std::set<CoreRange> ranges;
    for (const auto& core : cores) {
        ranges.insert(CoreRange(core, core));
    }
    return CoreRangeSet(ranges).merge_ranges();
}

}  // namespace

ttnn::device_operation::ProgramArtifacts OzakiSliceBProgramFactory::create_program_artifacts(
    const OzakiSliceBParams& operation_attributes, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor) {
    const auto& weight = tensor_args.weight_tensor;
    const auto& weight_logical_shape = weight.logical_shape();
    const auto& weight_padded_shape = weight.padded_shape();
    uint32_t logical_k_dim = weight_logical_shape[-2];
    uint32_t padded_k_dim = weight_padded_shape[-2];
    uint32_t padded_n_dim = weight_padded_shape[-1];
    if (operation_attributes.transpose_b) {
        logical_k_dim = weight_logical_shape[-1];
        padded_k_dim = weight_padded_shape[-1];
        padded_n_dim = weight_padded_shape[-2];
    }
    const uint32_t k_tail = logical_k_dim % TILE_HEIGHT;
    const uint32_t k_tiles = padded_k_dim / TILE_HEIGHT;
    const uint32_t n_tiles = padded_n_dim / TILE_WIDTH;
    const uint32_t total_batches =
        static_cast<uint32_t>(weight.physical_volume() / (weight_padded_shape[-2] * weight_padded_shape[-1]));
    const uint32_t total_tiles = total_batches * k_tiles * n_tiles;
    const uint32_t num_slices = operation_attributes.num_slices_b;
    const uint32_t bits_per_slice = kDefaultBitsB;

    const auto worker_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const uint32_t num_cores = static_cast<uint32_t>(worker_cores.size());

    // Single-pass per-tile Ozaki slicing: every 32x32 weight tile is sliced independently using
    // its own per-column power-of-two scale, eliminating Pass 1 DRAM re-reads and inter-core sync.
    const uint32_t num_active_cores = std::min(total_tiles, num_cores);
    std::vector<CoreCoord> active_cores(worker_cores.begin(), worker_cores.begin() + num_active_cores);
    const CoreRangeSet active_core_set = make_core_range_set(active_cores);

    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    ProgramSpec spec;
    const DFBSpecName weight_in_dfb{"weight_in"};
    const DFBSpecName slices_out_dfb{"slices_out"};
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = weight_in_dfb,
            .entry_size = fp32_tile_bytes,
            .num_entries = kInputCbPages,
            .data_format_metadata = tt::DataFormat::Float32,
        },
        DataflowBufferSpec{
            .unique_id = slices_out_dfb,
            .entry_size = bf16_tile_bytes,
            .num_entries = kOutputCbSlots * num_slices,
            .data_format_metadata = tt::DataFormat::Float16_b,
        },
    };

    const TensorParamName weight_param{"weight"};
    const TensorParamName output_param{"output"};
    const auto& weight_tensor = weight.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();
    spec.tensor_parameters = {
        TensorParameter{.unique_id = weight_param, .spec = weight_tensor.tensor_spec()},
        TensorParameter{.unique_id = output_param, .spec = output_mesh_tensor.tensor_spec()},
    };

    const std::string transpose_b_flag = operation_attributes.transpose_b ? "1" : "0";
    const KernelSpecName reader_name{"reader"};
    const KernelSpecName writer_name{"writer"};
    const KernelSpecName compute_name{"compute"};
    KernelSpec reader{
        .unique_id = reader_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_slice_b_reader.cpp",
        .dfb_bindings = {ProducerOf(weight_in_dfb, "weight_in")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = weight_param, .accessor_name = "weight"}},
        .compile_time_args = {{"k_tiles", k_tiles}, {"n_tiles", n_tiles}, {"k_tail", k_tail}},
        .runtime_arg_schema = {.runtime_arg_names = {"tile_start", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1,
                        .noc = NOC::RISCV_1_default,
                    }},
    };
    reader.compiler_options.defines.emplace("TRANSPOSE_B", transpose_b_flag);

    KernelSpec writer{
        .unique_id = writer_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_slice_b_writer.cpp",
        .dfb_bindings = {ConsumerOf(slices_out_dfb, "slices_out")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = output_param, .accessor_name = "output"}},
        .compile_time_args = {{"k_tiles", k_tiles}, {"n_tiles", n_tiles}, {"num_slices", num_slices}},
        .runtime_arg_schema = {.runtime_arg_names = {"tile_start", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    }},
    };
    writer.compiler_options.defines.emplace("TRANSPOSE_B", transpose_b_flag);

    KernelSpec compute{
        .unique_id = compute_name,
        .source = std::string(kKernelDir) + "compute/ozaki_slice_b_compute.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {ConsumerOf(weight_in_dfb, "weight_in"), ProducerOf(slices_out_dfb, "slices_out")},
        .compile_time_args = {{"num_slices", num_slices}, {"bits_per_slice", bits_per_slice}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::LoFi,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = true,
                .double_buffer_dest = false,
                .unpack_modes = {{weight_in_dfb, UnpackMode::UnpackToDest}},
            },
    };
    compute.compiler_options.defines.emplace("TRANSPOSE_B", transpose_b_flag);

    spec.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    spec.work_units = {WorkUnitSpec{
        .name = "ozaki_slice_b",
        .kernels = {reader_name, writer_name, compute_name},
        .target_nodes = active_core_set,
    }};

    KernelRunArgs reader_run_args{.kernel = reader_name};
    KernelRunArgs writer_run_args{.kernel = writer_name};
    KernelRunArgs compute_run_args{.kernel = compute_name};
    const uint32_t base_tiles_per_core = total_tiles / num_active_cores;
    const uint32_t extra_tiles = total_tiles % num_active_cores;
    uint32_t tile_cursor = 0;
    for (uint32_t core_idx = 0; core_idx < num_active_cores; ++core_idx) {
        uint32_t tiles_for_core = base_tiles_per_core;
        if (core_idx < extra_tiles) {
            tiles_for_core += 1u;
        }
        const CoreCoord core = active_cores[core_idx];
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"tile_start", tile_cursor}, {"num_tiles", tiles_for_core}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"tile_start", tile_cursor}, {"num_tiles", tiles_for_core}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_tiles", tiles_for_core}});
        tile_cursor += tiles_for_core;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(weight_param, weight_tensor);
    run_args.tensor_args.emplace(output_param, output_mesh_tensor);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
