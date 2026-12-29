// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "residual_mix_program_factory.hpp"

#include <bit>
#include <vector>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

namespace {
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const TensorParamName STREAMS{"streams"};
const TensorParamName OUT{"out"};
const TensorParamName UPDATE{"update"};
const TensorParamName SHORTCUT{"shortcut"};
const DFBSpecName SRC{"src"};
const DFBSpecName DST{"dst"};
}  // namespace

ProgramRunArgs ResidualMixProgramFactory::override_runtime_arguments(
    const ResidualMixParams& a,
    const ResidualMixInputs& in,
    ResidualMixOutputs& out,
    const std::optional<ttnn::MeshCoordinate>&) {
    ProgramRunArgs run;
    run.tensor_args = {{STREAMS, in.streams.mesh_tensor()}, {OUT, out.front().mesh_tensor()}};
    if (in.update) {
        run.tensor_args.insert({UPDATE, in.update->mesh_tensor()});
    }
    if (out.size() == 2) {
        run.tensor_args.insert({SHORTCUT, out.back().mesh_tensor()});
    }
    KernelRunArgs compute{.kernel = COMPUTE};
    // Each active coefficient triple varies by layer, independently of the compiled mode.
    std::vector<uint32_t> coefficients;
    coefficients.reserve(9);
    for (const auto* triple : {&a.first, a.second ? &*a.second : nullptr, a.read ? &*a.read : nullptr}) {
        if (triple) {
            for (float value : *triple) {
                coefficients.push_back(std::bit_cast<uint32_t>(value));
            }
        }
    }
    compute.common_runtime_array_arg_values.emplace("coefficients", coefficients);
    run.kernel_run_args.reserve(3);
    run.kernel_run_args.push_back(KernelRunArgs{.kernel = READER});
    run.kernel_run_args.push_back(std::move(compute));
    run.kernel_run_args.push_back(KernelRunArgs{.kernel = WRITER});
    return run;
}

ttnn::device_operation::ProgramArtifacts ResidualMixProgramFactory::create_program_artifacts(
    const ResidualMixParams& a, const ResidualMixInputs& in, ResidualMixOutputs& out) {
    const auto& h = in.streams;
    const uint32_t tiles = h.physical_volume() / (3 * tt::constants::TILE_HW);
    auto [count, cores, group1, group2, n1, n2] =
        split_work_to_cores(h.device()->compute_with_storage_grid_size(), tiles, true);
    const bool write = in.update.has_value();
    const bool extra_read = out.size() == 2;
    const uint32_t reads = write ? 4 : 3;
    const uint32_t writes = (write ? 3 : 1) + extra_read;
    ProgramSpec spec;
    spec.name = "residual_mix";
    spec.work_units = {{.name = "mix", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = cores}};
    constexpr uint32_t bytes = tt::tile_size(tt::DataFormat::Float16_b);
    spec.dataflow_buffers = {
        {.unique_id = SRC,
         .entry_size = bytes,
         .num_entries = 3 * reads,
         .data_format_metadata = tt::DataFormat::Float16_b},
        {.unique_id = DST,
         .entry_size = bytes,
         .num_entries = 3 * writes,
         .data_format_metadata = tt::DataFormat::Float16_b}};
    const std::filesystem::path dir = "ttnn/cpp/ttnn/operations/experimental/transformer/residual_mix/device/kernels";
    // Keep both generated accessor names available to if constexpr. Inactive accessors
    // alias the primary binding without allocating another buffer.
    KernelSpec reader{
        .unique_id = READER,
        .source = dir / "reader.cpp",
        .dfb_bindings = {ProducerOf(SRC, "src")},
        .tensor_bindings = {{STREAMS, "streams"}, {write ? UPDATE : STREAMS, "update"}},
        .compile_time_args = {{"plane_tiles", tiles}, {"tile_stride", count}, {"write_update", uint32_t(write)}},
        .runtime_arg_schema = {.runtime_arg_names = {"count", "start"}},
        .hw_config = ttnn::create_reader_datamovement_config()};
    KernelSpec writer{
        .unique_id = WRITER,
        .source = dir / "writer.cpp",
        .dfb_bindings = {ConsumerOf(DST, "dst")},
        .tensor_bindings = {{OUT, "out"}, {extra_read ? SHORTCUT : OUT, "shortcut"}},
        .compile_time_args =
            {{"plane_tiles", tiles},
             {"tile_stride", count},
             {"write_update", uint32_t(write)},
             {"extra_read", uint32_t(extra_read)}},
        .runtime_arg_schema = {.runtime_arg_names = {"count", "start"}},
        .hw_config = ttnn::create_writer_datamovement_config()};
    const uint32_t num_coefficients = 3 * (1u + a.second.has_value() + a.read.has_value());
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = dir / "compute.cpp",
        .dfb_bindings = {ConsumerOf(SRC, "src"), ProducerOf(DST, "dst")},
        .compile_time_args = {{"write_update", uint32_t(write)}, {"extra_read", uint32_t(extra_read)}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"count"},
             .common_runtime_array_args = {{.name = "coefficients", .size = num_coefficients}}},
        .hw_config = ComputeHardwareConfig{
            .fpu_math_fidelity = MathFidelity::HiFi4,
            .sfpu_precision_mode = Precision::Precise,
            .enable_32_bit_dest = true,
            // The fused read keeps three rounded outputs live while accumulating their mixture.
            .double_buffer_dest = !(write && extra_read)}};
    spec.kernels = {std::move(reader), std::move(compute), std::move(writer)};
    auto run = override_runtime_arguments(a, in, out);
    for (const auto& [name, tensor] : run.tensor_args) {
        spec.tensor_parameters.push_back({.unique_id = name, .spec = std::get<0>(tensor).get().tensor_spec()});
    }
    // Cyclic assignment spreads simultaneous reads across DRAM banks.
    uint32_t start = 0;
    for (const auto& core : corerange_to_cores(cores, count, true)) {
        const uint32_t n = group1.contains(core) ? n1 : n2;
        AddRuntimeArgsForNode(run.kernel_run_args[0].runtime_arg_values, core, {{"count", n}, {"start", start}});
        AddRuntimeArgsForNode(run.kernel_run_args[1].runtime_arg_values, core, {{"count", n}});
        AddRuntimeArgsForNode(run.kernel_run_args[2].runtime_arg_values, core, {{"count", n}, {"start", start}});
        ++start;
    }
    return {.spec = std::move(spec), .run_params = std::move(run)};
}

}  // namespace ttnn::experimental::prim
