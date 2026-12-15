// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_dw_conv1d_program_factory.hpp"

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

Ct2DwConv1dProgramFactory::cached_program_t Ct2DwConv1dProgramFactory::create(
    const Ct2DwConv1dParams& args,
    const Ct2DwConv1dInputs& tensor_args,
    Tensor& output) {
    Program program = CreateProgram();

    const auto& x = tensor_args.input;
    const auto& w = tensor_args.weight_packed;
    auto* device = x.device();
    const auto grid = device->compute_with_storage_grid_size();

    const uint32_t B = args.batch_size;
    const uint32_t T_tiles = args.seq_len / TILE_HEIGHT;
    const uint32_t C_tiles = x.logical_shape()[3] / TILE_WIDTH;
    const uint32_t K = args.kernel_size;
    const uint32_t pad = K / 2;

    // Split each (b, tc) sequence into chunks of 7 tiles if divisible (320 units -> ~97% util on 110 cores)
    const uint32_t chunk_tiles = (T_tiles % 7 == 0) ? 7 : T_tiles;
    const uint32_t chunks_per_seq = T_tiles / chunk_tiles;
    const uint32_t total_units = B * C_tiles * chunks_per_seq;

    auto [num_cores, all_cores, core_group_1, core_group_2, units_g1, units_g2] =
        split_work_to_cores(grid, total_units, /*row_wise=*/true);

    const tt::DataFormat bf16_fmt = tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(bf16_fmt);

    const uint32_t cb_s_id = tt::CBIndex::c_0;
    const uint32_t cb_w_id = tt::CBIndex::c_1;
    const uint32_t cb_out_id = tt::CBIndex::c_2;
    const uint32_t cb_scratch_id = tt::CBIndex::c_3;
    const uint32_t cb_w_rm_id = tt::CBIndex::c_4;
    const uint32_t cb_dw_go_id = tt::CBIndex::c_5;
    const uint32_t cb_dw_done_id = tt::CBIndex::c_6;

    // 8-slot shifted input tiles (8 * K tiles = 144 KB) so compute batches up to 4 time tiles per acquire!
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(8 * K * tile_bytes, {{cb_s_id, bf16_fmt}}).set_page_size(cb_s_id, tile_bytes));

    // Double-buffered weight+bias tiles (2 * (K + 1) tiles)
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(2 * (K + 1) * tile_bytes, {{cb_w_id, bf16_fmt}}).set_page_size(cb_w_id, tile_bytes));

    // Output CB (8 tiles)
    const tt::DataFormat out_fmt = args.out_bfp8 ? tt::DataFormat::Bfp8_b : bf16_fmt;
    const uint32_t out_tile_bytes = tt::tile_size(out_fmt);
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(8 * out_tile_bytes, {{cb_out_id, out_fmt}}).set_page_size(cb_out_id, out_tile_bytes));

    // Reader L1 scratch: 3 raw tiles + buf_L/buf_R (32 + 2*pad rows x 32 bytes each)
    const uint32_t scratch_bytes = 3 * tile_bytes + 2 * (32 + 2 * pad) * 32;
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(scratch_bytes, {{cb_scratch_id, bf16_fmt}}).set_page_size(cb_scratch_id, scratch_bytes));

    // Compact ROW_MAJOR weight read buffer: (K + 1) * 64 bytes (640 B for K=9 -> 32x less DRAM!)
    const uint32_t w_rm_bytes = (K + 1) * 64u;
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(w_rm_bytes, {{cb_w_rm_id, bf16_fmt}}).set_page_size(cb_w_rm_id, w_rm_bytes));

    // Local 64B BRISC<->NCRISC handshakes for dual-RISC local face copy split (k=0..4 NoC0, k=5..8 NoC1)
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(64u, {{cb_dw_go_id, bf16_fmt}}).set_page_size(cb_dw_go_id, 64u));
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(64u, {{cb_dw_done_id, bf16_fmt}}).set_page_size(cb_dw_done_id, 64u));

    const uint32_t is_rm_weight = (w.layout() == Layout::ROW_MAJOR) ? 1u : 0u;
    std::vector<uint32_t> reader_ct_args = {
        cb_s_id, cb_w_id, cb_scratch_id, cb_w_rm_id, T_tiles, C_tiles, K, chunk_tiles, chunks_per_seq, B, is_rm_weight,
        cb_dw_go_id, cb_dw_done_id};
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*w.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {
        cb_out_id, T_tiles, C_tiles, chunk_tiles, chunks_per_seq, out_tile_bytes, B,
        cb_scratch_id, cb_dw_go_id, cb_dw_done_id, K};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);

    std::vector<uint32_t> compute_ct_args = {
        cb_s_id, cb_w_id, cb_out_id, K, chunk_tiles, static_cast<uint32_t>(args.apply_silu ? 1 : 0),
        C_tiles, chunks_per_seq, B};

    auto reader_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_dw_conv1d/device/kernels/dataflow/reader_ct2_dw_conv1d.cpp",
        all_cores,
        ReaderDataMovementConfig(reader_ct_args));

    auto writer_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_dw_conv1d/device/kernels/dataflow/writer_ct2_dw_conv1d.cpp",
        all_cores,
        WriterDataMovementConfig(writer_ct_args));

    auto compute_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_dw_conv1d/device/kernels/compute/compute_ct2_dw_conv1d.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct_args});

    auto cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t x_addr = x.buffer()->address();
    const uint32_t w_addr = w.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    uint32_t unit_idx = 0;
    for (const auto& core : cores) {
        const uint32_t units = core_group_1.contains(core) ? units_g1 : units_g2;
        SetRuntimeArgs(program, reader_id, core, {x_addr, w_addr, unit_idx, units});
        SetRuntimeArgs(program, writer_id, core, {out_addr, unit_idx, units});
        SetRuntimeArgs(program, compute_id, core, {unit_idx, units});
        unit_idx += units;
    }

    return cached_program_t{
        std::move(program),
        shared_variables_t{
            .cores = std::move(cores),
            .reader_kernel_id = reader_id,
            .writer_kernel_id = writer_id,
            .compute_kernel_id = compute_id,
        }};
}

void Ct2DwConv1dProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2DwConv1dParams& /*args*/,
    const Ct2DwConv1dInputs& tensor_args,
    Tensor& output) {
    auto& program = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t x_addr = tensor_args.input.buffer()->address();
    const uint32_t w_addr = tensor_args.weight_packed.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();

    auto& reader_args_by_core = GetRuntimeArgs(program, sv.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, sv.writer_kernel_id);
    for (const auto& core : sv.cores) {
        auto& rargs = reader_args_by_core[core.x][core.y];
        rargs[0] = x_addr;
        rargs[1] = w_addr;
        auto& wargs = writer_args_by_core[core.x][core.y];
        wargs[0] = out_addr;
    }
}

}  // namespace ttnn::experimental::prim
