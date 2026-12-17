// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "welford_reduce_device_operation.hpp"

#include <algorithm>
#include <bit>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts
WelfordReduceDeviceOperation::WelfordReduceProgramFactory::create_parallel_width_program(
    const WelfordReducePlan& plan, const operation_attributes_t& attributes, const Tensor& input, Tensor& output) {
    using namespace tt::tt_metal;
    const auto shards = plan.width_shards;
    // Give the extra tiles to the last shards so the partial tile shares the longer assignment.
    const auto max_tiles = tt::div_up(plan.Wt, shards);
    const auto short_shards = shards * max_tiles - plan.Wt;
    const auto last_tile_rows = plan.W - (plan.Wt - 1) * plan.tile_width;
    const auto num_cores = plan.num_work_units * shards;
    const auto& device = input.mesh_tensor().device();
    const auto grid = device.compute_with_storage_grid_size();
    const auto cores = grid_to_cores(num_cores, grid.x, grid.y, false);
    const auto all_cores = num_cores_to_corerangeset(num_cores, grid, false);
    const DFBSpecName in{"in"}, partial{"partial"}, gathered{"gathered"}, out{"out"};
    const TensorParamName src{"input"}, dst{"output"};
    const KernelSpecName reader{"reader"}, writer{"writer"}, compute{"compute_g1"};
    const SemaphoreSpecName ready{"ready"};
    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/";
    ProgramSpec spec;
    spec.name = "welford_reduce_parallel_width";
    for (const auto& [name, count] : {std::pair{in, max_tiles + 1}, {partial, 1u}, {gathered, shards}}) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = plan.input_tile_size,
            .num_entries = count,
            .data_format_metadata = tt::DataFormat::Float32});
    }
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = out,
        .entry_size = plan.output_tile_size,
        .num_entries = 1,
        .data_format_metadata = plan.output_format});
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = ready, .target_nodes = all_cores});
    spec.tensor_parameters = {
        {.unique_id = src, .spec = input.tensor_spec()}, {.unique_id = dst, .spec = output.tensor_spec()}};
    constexpr auto produce = DFBEndpointType::PRODUCER;
    constexpr auto consume = DFBEndpointType::CONSUMER;
    spec.kernels.push_back(KernelSpec{
        .unique_id = reader,
        .source = kernel_dir + "dataflow/reader_welford_width_shard.cpp",
        .dfb_bindings = {{in, "in", produce}},
        .tensor_bindings = {{src, "src"}},
        .compile_time_args = {{"max_tiles", max_tiles}, {"short_shards", short_shards}},
        .runtime_arg_schema = {.runtime_arg_names = {"row_start", "shard_start", "shard"}},
        .hw_config = ttnn::create_reader_datamovement_config()});
    spec.kernels.push_back(KernelSpec{
        .unique_id = writer,
        .source = kernel_dir + "dataflow/writer_welford_width_shard.cpp",
        .dfb_bindings = {{partial, "partial", consume}, {gathered, "gathered", produce}, {out, "out", consume}},
        .semaphore_bindings = {{ready, "ready"}},
        .tensor_bindings = {{dst, "dst"}},
        .compile_time_args = {{"shards", shards}},
        .runtime_arg_schema = {.runtime_arg_names = {"shard", "root_x", "root_y", "output_page"}},
        .hw_config = ttnn::create_writer_datamovement_config()});
    auto hw = ttnn::to_compute_hardware_config(attributes.compute_kernel_config);
    hw.double_buffer_dest = false;
    hw.sfpu_precision_mode = Precision::Precise;
    hw.unpack_modes.emplace(in, UnpackMode::UnpackToDest);
    hw.unpack_modes.emplace(gathered, UnpackMode::UnpackToDest);
    spec.kernels.push_back(KernelSpec{
        .unique_id = compute,
        .source = kernel_dir + "compute/welford_reduce_width_shard.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {{in, "in", consume},
             {partial, "partial", produce},
             {gathered, "gathered", consume},
             {out, "out", produce}},
        .compile_time_args =
            {{"max_tiles", max_tiles},
             {"short_shards", short_shards},
             {"last_tile_rows", last_tile_rows},
             {"shards", shards},
             {"is_std", plan.is_std},
             {"inv_divisor", std::bit_cast<uint32_t>(1.0f / (plan.W - uint32_t(attributes.correction)))}},
        .runtime_arg_schema = {.runtime_arg_names = {"shard"}, .common_runtime_arg_names = {"post_mul_scaler_bits"}},
        .hw_config = hw});
    spec.work_units.push_back(
        WorkUnitSpec{.name = "width_groups", .kernels = {reader, writer, compute}, .target_nodes = all_cores});
    KernelRunArgs r{.kernel = reader}, w{.kernel = writer}, c{.kernel = compute};
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto row = i / shards;
        const auto shard = i % shards;
        const auto offset = shard * max_tiles - std::min(shard, short_shards);
        const auto root = device.worker_core_from_logical_core(cores[i - shard]);
        AddRuntimeArgsForNode(
            r.runtime_arg_values,
            cores[i],
            {{"row_start", row * plan.Wt}, {"shard_start", row * plan.Wt + offset}, {"shard", shard}});
        AddRuntimeArgsForNode(
            w.runtime_arg_values,
            cores[i],
            {{"shard", shard}, {"root_x", root.x}, {"root_y", root.y}, {"output_page", row}});
        AddRuntimeArgsForNode(c.runtime_arg_values, cores[i], {{"shard", shard}});
    }
    c.common_runtime_arg_values = {{"post_mul_scaler_bits", plan.post_mul_scaler_bits}};
    ProgramRunArgs run;
    run.kernel_run_args = {std::move(r), std::move(w), std::move(c)};
    run.tensor_args.emplace(src, TensorArgument{input.mesh_tensor()});
    run.tensor_args.emplace(dst, TensorArgument{output.mesh_tensor()});
    return {.spec = std::move(spec), .run_params = std::move(run)};
}
}  // namespace ttnn::prim
