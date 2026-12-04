// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeRfftFactory — ProgramSpec factory for the SPL rfft path.
//
// Constructs the spl_reader_rfft + spl_compute (reused from SPL) +
// spl_writer_rfft program.  The compute kernel runs on the inner-length-N
// complex FFT (N_inner = N_logical / 2); the reader does the real-input
// pack (via STAGING_RFFT CB); the writer does the in-place unscramble
// with the outer twiddle table.
//
// Per-core work layout:
//   - batch split across cores exactly (B % num_cores == 0)
//   - each core handles batch_per_core consecutive rows
//   - all cores share the inner SPL twiddles (tw_r/tw_i) and the outer
//     unscramble twiddles (outer_tw_r/outer_tw_i) via cached DRAM tensors
//   - reader passes noc_x/noc_y runtime args for the L1↔L1 DMA fast path

#include "single_pass_large_rfft_factory.hpp"

#include <algorithm>
#include <cstdint>

#include <tt-metalium/experimental/metal2_host_api/program_run_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

#include "spl_rfft_program_spec.hpp"
#include "stockham_host.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace {

constexpr uint32_t log2u_rfft(uint32_t n) {
    uint32_t result = 0;
    while ((1u << result) < n) {
        ++result;
    }
    return result;
}

constexpr bool is_pow2_rfft(uint32_t n) { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

ttnn::device_operation::ProgramArtifacts SinglePassLargeRfftFactory::create_program_artifacts(
    const RfftParams& operation_attributes,
    const RfftTensorArgs& tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value) {
    namespace spec = spl_rfft_spec;

    const auto& in_r = tensor_args.input_real;  // shape (B, N_logical)
    const auto& out_r = std::get<0>(tensor_return_value);  // shape (B, N_inner)
    const auto& out_i = std::get<1>(tensor_return_value);

    const auto& shape = in_r.padded_shape();
    const uint32_t N_logical = static_cast<uint32_t>(shape[-1]);
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }

    // Phase 2c-2 scope: N_logical ∈ {4096, 8192}.  The SFPU unscramble
    // compute kernel uses an `sfpu_binop_push_at` / `cmul_at` /
    // `combine_and_scale_pack_at` primitive set that loops over
    // HALF_TILES ∈ {1, 2} with indexed copy_tile/pack_tile.  Widening
    // to HALF_TILES > 2 (N_logical ≥ 16384) requires auditing CB entry
    // counts and probably double-buffering Z_K/Z_MK/UNSCR — see notes/07.
    TT_FATAL(
        is_pow2_rfft(N_logical) && (N_logical == 4096u || N_logical == 8192u),
        "SinglePassLargeRfftFactory: N_logical={} must be in {{4096, 8192}} (Phase 2c-2 scope). "
        "Widening to N_logical ≥ 16384 is tracked as Phase 2c-3.",
        N_logical);
    TT_FATAL(is_pow2_rfft(B) && B >= 1u, "SinglePassLargeRfftFactory: B={} must be pow-2.", B);
    TT_FATAL(
        in_r.dtype() == DataType::FLOAT32,
        "SinglePassLargeRfftFactory: fp32 only (got {}).",
        static_cast<int>(in_r.dtype()));
    TT_FATAL(
        in_r.buffer() && out_r.buffer() && out_i.buffer(),
        "SinglePassLargeRfftFactory: all tensors must be on device.");

    const uint32_t N_inner = N_logical / 2u;
    const uint32_t num_tiles_inner = N_inner / spec::kTileElems;  // 1, 2 or 4
    const uint32_t log2_N_inner = log2u_rfft(N_inner);

    // ── Grid / work distribution ────────────────────────────────────────
    auto* device = in_r.device();
    auto md = device->get_mesh_device();
    const auto grid = md->compute_with_storage_grid_size();
    const uint32_t max_cores = fft_stockham::max_cores_for_grid(grid.x, grid.y);
    const uint32_t num_cores = std::min(B, max_cores);
    TT_FATAL(
        B % num_cores == 0u,
        "SinglePassLargeRfftFactory: batch/core split must be exact (B={}, cores={}).",
        B,
        num_cores);
    const uint32_t batch_per_core = B / num_cores;
    const auto [grid_cols, grid_rows] = fft_stockham::pick_batch_grid(num_cores, grid.x);
    const CoreRangeSet cores({CoreRange({0, 0}, {grid_cols - 1u, grid_rows - 1u})});

    // ── Kernel specs ────────────────────────────────────────────────────
    KernelSpec reader{
        .unique_id = spec::READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_reader_rfft.cpp",
        .dfb_bindings = spec::reader_bindings(),
        .tensor_bindings =
            {{.tensor_parameter_name = spec::IN_REAL, .accessor_name = "in_r"},
             {.tensor_parameter_name = spec::TW_R, .accessor_name = "tw_r"},
             {.tensor_parameter_name = spec::TW_I, .accessor_name = "tw_i"}},
        .compile_time_args =
            {{"N", N_inner}, {"num_tiles_per_row", num_tiles_inner}, {"log2_N", log2_N_inner}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"base_row_idx", "batch_per_core", "noc_x", "noc_y"}},
        .hw_config = ttnn::create_reader_datamovement_config(device->arch())};

    KernelSpec writer{
        .unique_id = spec::WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_writer_rfft.cpp",
        .dfb_bindings = spec::writer_bindings(),
        .tensor_bindings =
            {{.tensor_parameter_name = spec::OUT_R, .accessor_name = "out_r"},
             {.tensor_parameter_name = spec::OUT_I, .accessor_name = "out_i"},
             {.tensor_parameter_name = spec::OUTER_TW_R, .accessor_name = "outer_tw_r"},
             {.tensor_parameter_name = spec::OUTER_TW_I, .accessor_name = "outer_tw_i"}},
        .compile_time_args = {{"N", N_inner}, {"num_tiles_per_row", num_tiles_inner}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"base_row_idx", "batch_per_core", "noc_x", "noc_y"}},
        .hw_config = ttnn::create_writer_datamovement_config(device->arch())};

    KernelSpec compute = spec::make_compute(log2_N_inner, num_tiles_inner);

    // ── Per-core runtime args ──────────────────────────────────────────
    KernelRunArgs reader_args{.kernel = spec::READER};
    KernelRunArgs writer_args{.kernel = spec::WRITER};
    KernelRunArgs compute_args{.kernel = spec::COMPUTE};
    for (uint32_t c = 0; c < num_cores; ++c) {
        const CoreCoord logical = fft_stockham::batch_logical_core(c, grid_cols);
        const uint32_t base_row = c * batch_per_core;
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
            {{"base_row_idx", base_row},
             {"batch_per_core", batch_per_core},
             {"noc_x", static_cast<uint32_t>(physical.x)},
             {"noc_y", static_cast<uint32_t>(physical.y)}});
        AddRuntimeArgsForNode(
            compute_args.runtime_arg_values, logical, {{"batch_per_core", batch_per_core}});
    }

    // ── ProgramSpec ────────────────────────────────────────────────────
    ProgramSpec prog_spec{
        .name = "fft_single_pass_large_rfft",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = spec::make_dataflow_buffers(num_tiles_inner),
        .tensor_parameters =
            {{.unique_id = spec::IN_REAL, .spec = in_r.tensor_spec()},
             {.unique_id = spec::OUT_R, .spec = out_r.tensor_spec()},
             {.unique_id = spec::OUT_I, .spec = out_i.tensor_spec()},
             {.unique_id = spec::TW_R, .spec = tensor_args.tw_real.tensor_spec()},
             {.unique_id = spec::TW_I, .spec = tensor_args.tw_imag.tensor_spec()},
             {.unique_id = spec::OUTER_TW_R, .spec = tensor_args.outer_tw_real.tensor_spec()},
             {.unique_id = spec::OUTER_TW_I, .spec = tensor_args.outer_tw_imag.tensor_spec()}},
        .work_units = {
            {.name = "main",
             .kernels = {spec::READER, spec::WRITER, spec::COMPUTE},
             .target_nodes = cores}}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_args), std::move(writer_args), std::move(compute_args)};
    run_args.tensor_args = {
        {spec::IN_REAL, in_r.mesh_tensor()},
        {spec::OUT_R, out_r.mesh_tensor()},
        {spec::OUT_I, out_i.mesh_tensor()},
        {spec::TW_R, tensor_args.tw_real.mesh_tensor()},
        {spec::TW_I, tensor_args.tw_imag.mesh_tensor()},
        {spec::OUTER_TW_R, tensor_args.outer_tw_real.mesh_tensor()},
        {spec::OUTER_TW_I, tensor_args.outer_tw_imag.mesh_tensor()}};

    (void)operation_attributes;  // precision selector reserved for future use
    return {.spec = std::move(prog_spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
