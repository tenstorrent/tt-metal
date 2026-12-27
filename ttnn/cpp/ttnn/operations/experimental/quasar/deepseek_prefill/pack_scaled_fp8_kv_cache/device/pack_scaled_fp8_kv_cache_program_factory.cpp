// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "pack_scaled_fp8_kv_cache_program_factory.hpp"

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/experimental/quasar/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp"

namespace ttnn::experimental::prim::qsr::pack_scaled_fp8_kv_cache {

namespace packed = ttnn::operations::experimental::quasar::deepseek_prefill::pack_scaled_fp8_kv_cache;

// Only the four tensors vary between two calls sharing a program-cache key (the default hash keys the whole
// spec of every input, so rows and the work split are fixed by a hit). They are tensor bindings, which the
// framework re-binds on cache hits; no override_runtime_arguments is needed.
ttnn::device_operation::ProgramArtifacts PackScaledFp8KvCacheProgramFactory::create_program_artifacts(
    const PackScaledFp8KvCacheParams&, const PackScaledFp8KvCacheInputs& args, Tensor& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const KernelSpecName PACK{"pack"};
    const ScratchpadSpecName SCRATCH{"staging"};
    const TensorParamName LATENT{"latent"};
    const TensorParamName SCALES{"scales"};
    const TensorParamName ROPE{"rope"};
    const TensorParamName OUTPUT{"output"};

    const uint32_t rows = args.latent.logical_volume() / packed::LATENT_WIDTH;

    const auto grid = args.latent.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, group_1, group_2, rows_group_1, rows_group_2] = split_work_to_cores(grid, rows);
    auto cores = corerange_to_cores(all_cores, num_cores, true);

    constexpr uint32_t scratch_bytes = packed::LATENT_WIDTH;

    KernelSpec kernel{
        .unique_id = PACK,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/pack_scaled_fp8_kv_cache/device/kernels/"
            "dataflow/pack_scaled_fp8_kv_cache.cpp"),
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = SCRATCH, .accessor_name = "staging"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = LATENT, .accessor_name = "latent"},
                TensorBinding{.tensor_parameter_name = SCALES, .accessor_name = "scales"},
                TensorBinding{.tensor_parameter_name = ROPE, .accessor_name = "rope"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .compile_time_args =
            {
                {"latent_bytes", packed::LATENT_WIDTH},
                {"scale_bytes", packed::SCALE_WIDTH * sizeof(float)},
                {"rope_bytes", packed::ROPE_WIDTH * sizeof(uint16_t)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "num_rows"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };

    KernelRunArgs kernel_run_args{.kernel = PACK};
    uint32_t start_row = 0;
    for (const auto& core : cores) {
        const uint32_t core_rows = group_1.contains(core) ? rows_group_1 : rows_group_2;
        AddRuntimeArgsForNode(
            kernel_run_args.runtime_arg_values, core, {{"start_row", start_row}, {"num_rows", core_rows}});
        start_row += core_rows;
    }

    ProgramSpec spec{
        .name = "pack_scaled_fp8_kv_cache",
        .kernels = {std::move(kernel)},
        .scratchpads = {ScratchpadSpec{.unique_id = SCRATCH, .size_per_node = scratch_bytes}},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = LATENT, .spec = args.latent.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = SCALES, .spec = args.scales.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = ROPE, .spec = args.rope.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
            },
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {PACK}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(kernel_run_args));
    run_args.tensor_args.emplace(LATENT, args.latent.mesh_tensor());
    run_args.tensor_args.emplace(SCALES, args.scales.mesh_tensor());
    run_args.tensor_args.emplace(ROPE, args.rope.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim::qsr::pack_scaled_fp8_kv_cache
