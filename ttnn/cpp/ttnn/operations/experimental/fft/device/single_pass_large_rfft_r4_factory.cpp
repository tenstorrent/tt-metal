// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeRfftR4Factory — Phase 2f-D rfft-r4 BH-only factory.
//
// Builds: spl_rfft_r4_reader (hybrid r4+rfft reader),
//         spl_writer_rfft    (EXISTING — unchanged),
//         spl_rfft_r4_compute (PASS A r4 + PASS A.5 r2 cleanup + PASS B unscramble).
//
// Mirrors SinglePassLargeR4Factory for r4 twiddle generation (w_half,
// w_quarter, w_q_nj + r2 cleanup for odd LOG2_N_inner) and
// SinglePassLargeRfftFactory for outer unscramble twiddles.
//
// The caller's tw_real/tw_imag (r2 SPL twiddles) are IGNORED here —
// the r4 twiddles are built locally and released into op_owned_tensors.

#include "single_pass_large_rfft_r4_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/program_run_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>

#include "spl_rfft_r4_program_spec.hpp"
#include "stockham_host.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace {

constexpr uint32_t log2u_rfft_r4(uint32_t n) {
    uint32_t result = 0;
    while ((1u << result) < n) {
        ++result;
    }
    return result;
}

constexpr bool is_pow2_rfft_r4(uint32_t n) { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

ttnn::device_operation::ProgramArtifacts SinglePassLargeRfftR4Factory::create_program_artifacts(
    const RfftParams& operation_attributes,
    const RfftTensorArgs& tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value) {
    namespace spec = spl_rfft_r4_spec;

    const auto& in_r = tensor_args.input_real;                    // (B, N_logical)
    const auto& out_r = std::get<0>(tensor_return_value);         // (B, N_inner)
    const auto& out_i = std::get<1>(tensor_return_value);

    const auto& shape = in_r.padded_shape();
    const uint32_t N_logical = static_cast<uint32_t>(shape[-1]);
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }

    // M1-A scope: N_logical in {4096, 8192}.  At N_logical=8192 the inner
    // LOG2_N=12 is EVEN → no r2 cleanup needed (HAS_R2_CLEANUP=false in
    // reader/compute).  NUM_TILES=4 → one cross-tile r4 stage in reader.
    TT_FATAL(
        is_pow2_rfft_r4(N_logical) && (N_logical == 4096u || N_logical == 8192u),
        "SinglePassLargeRfftR4Factory: N_logical={} must be 4096 or 8192 in M1-A scope.",
        N_logical);
    TT_FATAL(is_pow2_rfft_r4(B) && B >= 1u, "SinglePassLargeRfftR4Factory: B={} must be pow-2.", B);
    TT_FATAL(
        in_r.dtype() == DataType::FLOAT32,
        "SinglePassLargeRfftR4Factory: fp32 only (got {}).",
        static_cast<int>(in_r.dtype()));
    TT_FATAL(
        in_r.buffer() && out_r.buffer() && out_i.buffer(),
        "SinglePassLargeRfftR4Factory: all tensors must be on device.");

    const uint32_t N_inner = N_logical / 2u;                      // 2048
    const uint32_t num_tiles_inner = N_inner / spec::kTileElems;  // 2
    const uint32_t log2_N_inner = log2u_rfft_r4(N_inner);         // 11
    const bool has_r2_cleanup = (log2_N_inner & 1u) == 1u;        // true

    auto* device = in_r.device();
    auto md = device->get_mesh_device();

    // BH-only guard — CB count overflows WH (see notes/18).
    TT_FATAL(
        device->arch() == tt::ARCH::BLACKHOLE,
        "SinglePassLargeRfftR4Factory: BH-only (WH CB budget overflow). Got arch={}.",
        static_cast<int>(device->arch()));

    // ── Build r4 twiddle tensors (mirrors r4 factory exactly) ──────────
    auto r4_data = fft_stockham::radix4_twiddles(N_inner);

    const ttnn::Shape tw_shape{
        ttnn::SmallVector<uint32_t>{r4_data.num_r4_stages * r4_data.tiles_per_stage, spec::kTileElems}};
    const TensorSpec tw_spec(
        tw_shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

    auto to_owned = [&](std::vector<float>&& v) -> tt::tt_metal::MeshTensor {
        ttnn::Tensor t = ttnn::Tensor::from_vector(std::move(v), tw_spec, md.get());
        return t.device_storage().release_mesh_tensor();
    };

    std::vector<tt::tt_metal::MeshTensor> op_owned_tensors;
    op_owned_tensors.reserve(8u);
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_half_r)));
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_half_i)));
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_quarter_r)));
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_quarter_i)));
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_q_nj_r)));
    op_owned_tensors.push_back(to_owned(std::move(r4_data.w_q_nj_i)));

    // r2 cleanup twiddles — always present (HAS_R2_CLEANUP=true at
    // N_inner=2048).  Pad to a whole number of tiles.
    const uint32_t r2_tile_count =
        has_r2_cleanup ? ((N_inner / 2u + spec::kTileElems - 1u) / spec::kTileElems) : 1u;
    const ttnn::Shape r2_shape{ttnn::SmallVector<uint32_t>{r2_tile_count, spec::kTileElems}};
    const TensorSpec r2_tw_spec(
        r2_shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

    if (has_r2_cleanup) {
        r4_data.r2_cleanup_r.resize(static_cast<size_t>(r2_tile_count) * spec::kTileElems, 0.0f);
        r4_data.r2_cleanup_i.resize(static_cast<size_t>(r2_tile_count) * spec::kTileElems, 0.0f);
        auto r2_r_tensor =
            ttnn::Tensor::from_vector(std::move(r4_data.r2_cleanup_r), r2_tw_spec, md.get());
        auto r2_i_tensor =
            ttnn::Tensor::from_vector(std::move(r4_data.r2_cleanup_i), r2_tw_spec, md.get());
        op_owned_tensors.push_back(r2_r_tensor.device_storage().release_mesh_tensor());
        op_owned_tensors.push_back(r2_i_tensor.device_storage().release_mesh_tensor());
    } else {
        auto dummy_r = ttnn::Tensor::from_vector(
            std::vector<float>(spec::kTileElems, 0.0f), r2_tw_spec, md.get());
        auto dummy_i = ttnn::Tensor::from_vector(
            std::vector<float>(spec::kTileElems, 0.0f), r2_tw_spec, md.get());
        op_owned_tensors.push_back(dummy_r.device_storage().release_mesh_tensor());
        op_owned_tensors.push_back(dummy_i.device_storage().release_mesh_tensor());
    }

    const tt::tt_metal::MeshTensor& wh_r_mt = op_owned_tensors[0];
    const tt::tt_metal::MeshTensor& wh_i_mt = op_owned_tensors[1];
    const tt::tt_metal::MeshTensor& wq_r_mt = op_owned_tensors[2];
    const tt::tt_metal::MeshTensor& wq_i_mt = op_owned_tensors[3];
    const tt::tt_metal::MeshTensor& wn_r_mt = op_owned_tensors[4];
    const tt::tt_metal::MeshTensor& wn_i_mt = op_owned_tensors[5];
    const tt::tt_metal::MeshTensor& r2_r_mt = op_owned_tensors[6];
    const tt::tt_metal::MeshTensor& r2_i_mt = op_owned_tensors[7];

    // ── Grid / work distribution (same as r4 / rfft factories) ──────────
    const auto grid = md->compute_with_storage_grid_size();
    const uint32_t max_cores = fft_stockham::max_cores_for_grid(grid.x, grid.y);
    const uint32_t num_cores = std::min(B, max_cores);
    TT_FATAL(
        B % num_cores == 0u,
        "SinglePassLargeRfftR4Factory: batch/core split must be exact (B={}, cores={}).",
        B,
        num_cores);
    const uint32_t batch_per_core = B / num_cores;
    const auto [grid_cols, grid_rows] = fft_stockham::pick_batch_grid(num_cores, grid.x);
    const CoreRangeSet cores({CoreRange({0, 0}, {grid_cols - 1u, grid_rows - 1u})});

    // ── Kernel specs ────────────────────────────────────────────────────
    KernelSpec reader{
        .unique_id = spec::READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_rfft_r4_reader.cpp",
        .dfb_bindings = spec::reader_bindings(),
        .tensor_bindings =
            {{.tensor_parameter_name = spec::IN_REAL, .accessor_name = "in_r"},
             {.tensor_parameter_name = spec::W_HALF_R_T,    .accessor_name = "w_half_r"},
             {.tensor_parameter_name = spec::W_HALF_I_T,    .accessor_name = "w_half_i"},
             {.tensor_parameter_name = spec::W_QUARTER_R_T, .accessor_name = "w_quarter_r"},
             {.tensor_parameter_name = spec::W_QUARTER_I_T, .accessor_name = "w_quarter_i"},
             {.tensor_parameter_name = spec::W_Q_NJ_R_T,    .accessor_name = "w_q_nj_r"},
             {.tensor_parameter_name = spec::W_Q_NJ_I_T,    .accessor_name = "w_q_nj_i"},
             {.tensor_parameter_name = spec::R2_TW_R_T,     .accessor_name = "r2_tw_r"},
             {.tensor_parameter_name = spec::R2_TW_I_T,     .accessor_name = "r2_tw_i"}},
        .compile_time_args =
            {{"N", N_inner}, {"num_tiles_per_row", num_tiles_inner}, {"log2_N", log2_N_inner}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"base_row_idx", "batch_per_core", "noc_x", "noc_y"}},
        .hw_config = ttnn::create_reader_datamovement_config(device->arch())};

    // Writer is UNCHANGED — reuses spl_writer_rfft.cpp verbatim.  Reader
    // populates STATE identically regardless of r2/r4 butterfly impl.
    KernelSpec writer{
        .unique_id = spec::WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_writer_rfft.cpp",
        .dfb_bindings = spec::writer_bindings(),
        .tensor_bindings =
            {{.tensor_parameter_name = spec::OUT_R,      .accessor_name = "out_r"},
             {.tensor_parameter_name = spec::OUT_I,      .accessor_name = "out_i"},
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
        .name = "fft_single_pass_large_rfft_r4",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = spec::make_dataflow_buffers(num_tiles_inner),
        .tensor_parameters =
            {{.unique_id = spec::IN_REAL,    .spec = in_r.tensor_spec()},
             {.unique_id = spec::OUT_R,      .spec = out_r.tensor_spec()},
             {.unique_id = spec::OUT_I,      .spec = out_i.tensor_spec()},
             {.unique_id = spec::W_HALF_R_T,    .spec = tw_spec},
             {.unique_id = spec::W_HALF_I_T,    .spec = tw_spec},
             {.unique_id = spec::W_QUARTER_R_T, .spec = tw_spec},
             {.unique_id = spec::W_QUARTER_I_T, .spec = tw_spec},
             {.unique_id = spec::W_Q_NJ_R_T,    .spec = tw_spec},
             {.unique_id = spec::W_Q_NJ_I_T,    .spec = tw_spec},
             {.unique_id = spec::R2_TW_R_T,     .spec = r2_tw_spec},
             {.unique_id = spec::R2_TW_I_T,     .spec = r2_tw_spec},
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
        {spec::IN_REAL,    in_r.mesh_tensor()},
        {spec::OUT_R,      out_r.mesh_tensor()},
        {spec::OUT_I,      out_i.mesh_tensor()},
        {spec::W_HALF_R_T,    wh_r_mt},
        {spec::W_HALF_I_T,    wh_i_mt},
        {spec::W_QUARTER_R_T, wq_r_mt},
        {spec::W_QUARTER_I_T, wq_i_mt},
        {spec::W_Q_NJ_R_T,    wn_r_mt},
        {spec::W_Q_NJ_I_T,    wn_i_mt},
        {spec::R2_TW_R_T,     r2_r_mt},
        {spec::R2_TW_I_T,     r2_i_mt},
        {spec::OUTER_TW_R, tensor_args.outer_tw_real.mesh_tensor()},
        {spec::OUTER_TW_I, tensor_args.outer_tw_imag.mesh_tensor()}};

    (void)operation_attributes;  // precision selector reserved for future use
    return {
        .spec = std::move(prog_spec),
        .run_params = std::move(run_args),
        .op_owned_tensors = std::move(op_owned_tensors)};
}

}  // namespace ttnn::experimental::prim
