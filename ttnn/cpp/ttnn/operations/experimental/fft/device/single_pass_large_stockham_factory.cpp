// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeStockhamFactory — PHASE 3c: identity-passthrough build.
//
// Builds a working ProgramSpec with multi-tile state CBs, launches the
// spl_reader / spl_writer / spl_compute kernels.  The kernels today
// implement an IDENTITY pass (read input tiles into state, write state
// tiles to output; compute is a no-op) so the whole plumbing can be
// exercised end-to-end.  FFT math comes in Phase 5.

#include "single_pass_large_stockham_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <tt-metalium/experimental/metal2_host_api/program_run_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

#include "spl_program_spec.hpp"
#include "stockham_host.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace {

constexpr uint32_t log2u_spl(uint32_t n) {
    uint32_t result = 0;
    while ((1u << result) < n) {
        ++result;
    }
    return result;
}

constexpr bool is_pow2_spl(uint32_t n) { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

ttnn::device_operation::ProgramArtifacts SinglePassLargeStockhamFactory::create_program_artifacts(
    const FFTParams& operation_attributes,
    const FFTTensorArgs& tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value) {
    namespace spec = spl_spec;

    const auto& in_r = tensor_args.input_real;
    const auto& in_i = tensor_args.input_imag;
    const auto& out_r = std::get<0>(tensor_return_value);
    const auto& out_i = std::get<1>(tensor_return_value);

    const auto& shape = in_r.padded_shape();
    const uint32_t N = static_cast<uint32_t>(shape[-1]);
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }

    TT_FATAL(
        is_pow2_spl(N) && N > spec::kTileElems && N <= 8192u,
        "SinglePassLargeStockhamFactory: N={} must be pow-2 in (1024, 8192].",
        N);
    TT_FATAL(is_pow2_spl(B) && B >= 1u, "SinglePassLargeStockhamFactory: B={} must be pow-2.", B);
    TT_FATAL(
        in_r.dtype() == DataType::FLOAT32,
        "SinglePassLargeStockhamFactory: Phase 3c supports fp32 only (got {}).",
        static_cast<int>(in_r.dtype()));
    TT_FATAL(
        in_r.buffer() && in_i.buffer() && out_r.buffer() && out_i.buffer(),
        "SinglePassLargeStockhamFactory: all tensors must be on device.");

    const uint32_t num_tiles = N / spec::kTileElems;  // 2, 4 or 8
    const uint32_t log2_N = log2u_spl(N);

    // ── Grid / work distribution ────────────────────────────────────────
    auto* device = in_r.device();
    auto md = device->get_mesh_device();
    const auto grid = md->compute_with_storage_grid_size();
    const uint32_t max_cores = fft_stockham::max_cores_for_grid(grid.x, grid.y);
    const uint32_t num_cores = std::min(B, max_cores);
    TT_FATAL(
        B % num_cores == 0u,
        "SinglePassLargeStockhamFactory: batch/core split must be exact (B={}, cores={}).",
        B,
        num_cores);
    const uint32_t batch_per_core = B / num_cores;
    const auto [grid_cols, grid_rows] = fft_stockham::pick_batch_grid(num_cores, grid.x);
    const CoreRangeSet cores({CoreRange({0, 0}, {grid_cols - 1u, grid_rows - 1u})});

    // ── Kernel specs ────────────────────────────────────────────────────
    KernelSpec reader{
        .unique_id = spec::READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_reader.cpp",
        .dfb_bindings = spec::reader_bindings(),
        .tensor_bindings = {
            {.tensor_parameter_name = spec::IN_R, .accessor_name = "in_r"},
            {.tensor_parameter_name = spec::IN_I, .accessor_name = "in_i"},
            {.tensor_parameter_name = spec::TW_R, .accessor_name = "tw_r"},
            {.tensor_parameter_name = spec::TW_I, .accessor_name = "tw_i"}},
        .compile_time_args = {{"N", N}, {"num_tiles_per_row", num_tiles}, {"log2_N", log2_N}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"base_row_idx", "batch_per_core", "noc_x", "noc_y"}},
        .hw_config = ttnn::create_reader_datamovement_config(device->arch())};

    KernelSpec writer{
        .unique_id = spec::WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_writer.cpp",
        .dfb_bindings = spec::writer_bindings(),
        .tensor_bindings = {
            {.tensor_parameter_name = spec::OUT_R, .accessor_name = "out_r"},
            {.tensor_parameter_name = spec::OUT_I, .accessor_name = "out_i"}},
        .compile_time_args = {{"N", N}, {"num_tiles_per_row", num_tiles}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"base_row_idx", "batch_per_core"}},
        .hw_config = ttnn::create_writer_datamovement_config(device->arch())};

    // Phase 2e recon: allow TT_FFT_SUBTILE_SFPU=1 to switch compute kernel
    // from VectorMode::RC (full tile, baseline) to VectorMode::R (faces 0+1
    // only, matches the 512-butterfly layout in in-tile stages).  Cross-tile
    // stages keep VectorMode::RC regardless.  Flag has no effect if unset.
    uint32_t use_subtile_sfpu = 0u;
    if (const char* env = std::getenv("TT_FFT_SUBTILE_SFPU"); env && env[0] == '1') {
        use_subtile_sfpu = 1u;
    }
    KernelSpec compute = spec::make_compute(log2_N, num_tiles, use_subtile_sfpu);

    // ── Per-core runtime args ──────────────────────────────────────────
    KernelRunArgs reader_args{.kernel = spec::READER};
    KernelRunArgs writer_args{.kernel = spec::WRITER};
    KernelRunArgs compute_args{.kernel = spec::COMPUTE};
    for (uint32_t c = 0; c < num_cores; ++c) {
        const CoreCoord logical = fft_stockham::batch_logical_core(c, grid_cols);
        const uint32_t base_row = c * batch_per_core;
        // Reader uses noc_x/noc_y to issue L1↔L1 DMA via the NoC loopback
        // for the scatter/gather fast path (block_bytes >= 64).
        const auto physical = device->worker_core_from_logical_core(logical);
        AddRuntimeArgsForNode(
            reader_args.runtime_arg_values,
            logical,
            {{"base_row_idx", base_row},
             {"batch_per_core", batch_per_core},
             {"noc_x", static_cast<uint32_t>(physical.x)},
             {"noc_y", static_cast<uint32_t>(physical.y)}});
        AddRuntimeArgsForNode(
            writer_args.runtime_arg_values,
            logical,
            {{"base_row_idx", base_row}, {"batch_per_core", batch_per_core}});
        AddRuntimeArgsForNode(
            compute_args.runtime_arg_values, logical, {{"batch_per_core", batch_per_core}});
    }

    // ── ProgramSpec ────────────────────────────────────────────────────
    ProgramSpec prog_spec{
        .name = "fft_single_pass_large",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = spec::make_dataflow_buffers(num_tiles),
        .tensor_parameters =
            {{.unique_id = spec::IN_R, .spec = in_r.tensor_spec()},
             {.unique_id = spec::IN_I, .spec = in_i.tensor_spec()},
             {.unique_id = spec::OUT_R, .spec = out_r.tensor_spec()},
             {.unique_id = spec::OUT_I, .spec = out_i.tensor_spec()},
             {.unique_id = spec::TW_R, .spec = tensor_args.tw_real.tensor_spec()},
             {.unique_id = spec::TW_I, .spec = tensor_args.tw_imag.tensor_spec()}},
        .work_units = {
            {.name = "main",
             .kernels = {spec::READER, spec::WRITER, spec::COMPUTE},
             .target_nodes = cores}}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_args), std::move(writer_args), std::move(compute_args)};
    run_args.tensor_args = {
        {spec::IN_R, in_r.mesh_tensor()},
        {spec::IN_I, in_i.mesh_tensor()},
        {spec::OUT_R, out_r.mesh_tensor()},
        {spec::OUT_I, out_i.mesh_tensor()},
        {spec::TW_R, tensor_args.tw_real.mesh_tensor()},
        {spec::TW_I, tensor_args.tw_imag.mesh_tensor()}};

    (void)operation_attributes;  // precision + inverse come in a later phase
    return {.spec = std::move(prog_spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
