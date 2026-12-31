// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "pack_scaled_fp8_kv_cache_program_factory.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp"

namespace ttnn::experimental::prim::pack_scaled_fp8_kv_cache {

namespace packed = ttnn::operations::experimental::deepseek_prefill::pack_scaled_fp8_kv_cache;

PackScaledFp8KvCacheProgramFactory::cached_program_t PackScaledFp8KvCacheProgramFactory::create(
    const PackScaledFp8KvCacheParams&, const PackScaledFp8KvCacheInputs& args, Tensor& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& latent_tensor = args.latent.mesh_tensor();
    const auto& scale_tensor = args.scales.mesh_tensor();
    const auto rope_tensor = ttnn::as_optional_mesh_tensor(args.rope);
    const auto& output_tensor = output.mesh_tensor();
    const uint32_t rows = args.latent.logical_volume() / packed::LATENT_WIDTH;

    Program program = CreateProgram(*args.latent.device());
    const auto grid = args.latent.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, group_1, group_2, rows_group_1, rows_group_2] = split_work_to_cores(grid, rows);
    auto cores = corerange_to_cores(all_cores, num_cores, true);

    constexpr uint32_t cb_scratch = CBIndex::c_0;
    constexpr uint32_t scratch_bytes = packed::LATENT_WIDTH;
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(scratch_bytes, {{cb_scratch, DataFormat::UInt8}})
            .set_page_size(cb_scratch, scratch_bytes));

    std::vector<uint32_t> compile_args = {
        cb_scratch, packed::LATENT_WIDTH, packed::SCALE_BYTES, rope_tensor ? packed::ROPE_BYTES : 0u};
    TensorAccessorArgs(latent_tensor).append_to(compile_args);
    TensorAccessorArgs(scale_tensor).append_to(compile_args);
    TensorAccessorArgs(rope_tensor).append_to(compile_args);
    TensorAccessorArgs(output_tensor).append_to(compile_args);

    const auto kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/pack_scaled_fp8_kv_cache/device/kernels/"
        "dataflow/pack_scaled_fp8_kv_cache.cpp",
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = compile_args});

    uint32_t start_row = 0;
    for (const auto& core : cores) {
        const uint32_t core_rows = group_1.contains(core) ? rows_group_1 : rows_group_2;
        SetRuntimeArgs(
            program,
            kernel_id,
            core,
            {latent_tensor.address(),
             scale_tensor.address(),
             rope_tensor ? rope_tensor->address() : 0u,
             output_tensor.address(),
             start_row,
             core_rows});
        start_row += core_rows;
    }

    return cached_program_t{std::move(program), {kernel_id, std::move(cores)}};
}

void PackScaledFp8KvCacheProgramFactory::override_runtime_arguments(
    cached_program_t& cached,
    const PackScaledFp8KvCacheParams&,
    const PackScaledFp8KvCacheInputs& args,
    Tensor& output) {
    for (const auto& core : cached.shared_variables.cores) {
        auto& runtime_args = tt::tt_metal::GetRuntimeArgs(cached.program, cached.shared_variables.kernel_id, core);
        runtime_args[0] = args.latent.mesh_buffer().address();
        runtime_args[1] = args.scales.mesh_buffer().address();
        runtime_args[2] = args.rope ? args.rope->mesh_buffer().address() : 0u;
        runtime_args[3] = output.mesh_buffer().address();
    }
}

}  // namespace ttnn::experimental::prim::pack_scaled_fp8_kv_cache
