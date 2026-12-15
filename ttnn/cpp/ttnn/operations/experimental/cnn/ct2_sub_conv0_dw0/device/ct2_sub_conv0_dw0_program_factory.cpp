// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_sub_conv0_dw0_program_factory.hpp"

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

Ct2SubConv0Dw0ProgramFactory::cached_program_t Ct2SubConv0Dw0ProgramFactory::create(
    const Ct2SubConv0Dw0Params& args,
    const Ct2SubConv0Dw0Inputs& t,
    Tensor& output) {
    Program program = CreateProgram();
    auto* device = t.input.device();
    const auto grid = device->compute_with_storage_grid_size();

    const uint32_t B = args.batch_size;
    const uint32_t H0 = args.input_height;
    const uint32_t H2 = H0 / 4;
    const uint32_t total_rows = B * H2;

    // Even row-level work split across all 110 cores (e.g. 40 or 41 H2 rows/core instead of 6x8=48 ->
    // eliminates 16.7% load imbalance AND cuts redundant conv0 boundary rows from 6 down to 1-2 per core!).
    auto [num_cores, all_cores, core_group_1, core_group_2, rows_g1, rows_g2] =
        split_work_to_cores(grid, total_rows, /*row_wise=*/true);
    TT_FATAL(rows_g1 <= H2, "ct2_sub_conv0_dw0: per-core H2 rows exceeds H2");

    const tt::DataFormat bf16_fmt = tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(bf16_fmt);

    const uint32_t cb_w0_id = tt::CBIndex::c_0;
    const uint32_t cb_w1_id = tt::CBIndex::c_1;
    const uint32_t cb_e_id = tt::CBIndex::c_2;
    const uint32_t cb_patch_id = tt::CBIndex::c_3;
    const uint32_t cb_c0_0_id = tt::CBIndex::c_4;
    const uint32_t cb_c0_1_id = tt::CBIndex::c_5;
    const uint32_t cb_c0_2_id = tt::CBIndex::c_6;
    const uint32_t cb_tmp_id = tt::CBIndex::c_7;
    const uint32_t cb_out_id = tt::CBIndex::c_8;
    const uint32_t cb_r_scratch_id = tt::CBIndex::c_9;
    const uint32_t cb_w_scratch_id = tt::CBIndex::c_10;
    const uint32_t cb_pw0_w_id = tt::CBIndex::c_11;
    const uint32_t cb_pw0_b_id = tt::CBIndex::c_12;
    const uint32_t cb_dw_out_id = tt::CBIndex::c_13;

    auto make_cb = [&](uint32_t id, uint32_t n_pages, uint32_t page_sz) {
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(n_pages * page_sz, {{id, bf16_fmt}}).set_page_size(id, page_sz));
    };

    make_cb(cb_w0_id, 8, tile_bytes);
    make_cb(cb_w1_id, 80, tile_bytes);
    make_cb(cb_e_id, 6, tile_bytes);
    make_cb(cb_patch_id, 4, tile_bytes);     // double-buffered 2 tiles (zeroed ONCE at startup!)
    make_cb(cb_c0_0_id, 16, tile_bytes);
    make_cb(cb_c0_1_id, 16, tile_bytes);
    make_cb(cb_c0_2_id, 16, tile_bytes);
    make_cb(cb_tmp_id, 72, tile_bytes);      // 8 channels x 9 taps so matmul_init/copy_init/mul_init hoist out!
    make_cb(cb_out_id, 16, tile_bytes);      // double-buffered 8 tiles
    const uint32_t rows_per_page = t.input.logical_shape()[3] / args.input_width;
    const uint32_t r_scratch_bytes = (rows_per_page == 16) ? (384u + 2u * 4096u) : 1152u;
    make_cb(cb_r_scratch_id, 1, r_scratch_bytes);  // 128B lengths + 256B zero row + 2x4KB page cache (or 3x256B rows)
    make_cb(cb_w_scratch_id, 1, 2176);       // 2048B zero tile + 128B lengths (B<=16)
    make_cb(cb_pw0_w_id, 64, tile_bytes);    // resident 256x256 pw0 weights (128 KB)
    make_cb(cb_pw0_b_id, 8, tile_bytes);     // resident 32x256 broadcast pw0 bias (16 KB)
    make_cb(cb_dw_out_id, 8, tile_bytes);    // intermediate dw0 row (16 KB) -> fused pw0+SiLU in L1!

    const bool use_w_mcast = (all_cores.ranges().size() == 1u) && (num_cores > 1u);
    uint32_t w0_sem_id = 0, w1_sem_id = 0;
    uint32_t mcast_x0 = 0, mcast_y0 = 0, mcast_x1 = 0, mcast_y1 = 0, num_mcast_dests = 0;
    if (use_w_mcast) {
        w0_sem_id = CreateSemaphore(program, all_cores, 0);
        w1_sem_id = CreateSemaphore(program, all_cores, 0);
        const auto rng = *all_cores.ranges().begin();
        const auto noc_a = device->worker_core_from_logical_core(rng.start_coord);
        const auto noc_b = device->worker_core_from_logical_core(rng.end_coord);
        mcast_x0 = std::min(noc_a.x, noc_b.x);
        mcast_y0 = std::min(noc_a.y, noc_b.y);
        mcast_x1 = std::max(noc_a.x, noc_b.x);
        mcast_y1 = std::max(noc_a.y, noc_b.y);
        num_mcast_dests = num_cores - 1u;
    }

    std::vector<uint32_t> reader_ct_args = {
        cb_w0_id, cb_w1_id, cb_e_id, cb_patch_id, cb_r_scratch_id, cb_pw0_w_id, cb_pw0_b_id,
        B, H0, H2, rows_per_page,
        use_w_mcast ? 1u : 0u, w0_sem_id, w1_sem_id, mcast_x0, mcast_y0, mcast_x1, mcast_y1, num_mcast_dests};
    TensorAccessorArgs(*t.input.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.lengths.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.w0_mat.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.w1_packed.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.e_sel.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.pw0_w.buffer()).append_to(reader_ct_args);
    TensorAccessorArgs(*t.pw0_b.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {cb_out_id, cb_w_scratch_id, B, H2};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);
    TensorAccessorArgs(*t.lengths.buffer()).append_to(writer_ct_args);

    std::vector<uint32_t> compute_ct_args = {
        cb_w0_id, cb_w1_id, cb_e_id, cb_patch_id, cb_c0_0_id, cb_c0_1_id, cb_c0_2_id,
        cb_tmp_id, cb_out_id, cb_pw0_w_id, cb_pw0_b_id, cb_dw_out_id};

    auto reader_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_sub_conv0_dw0/device/kernels/dataflow/reader_ct2_sub_conv0_dw0.cpp",
        all_cores,
        ReaderDataMovementConfig(reader_ct_args));

    auto writer_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_sub_conv0_dw0/device/kernels/dataflow/writer_ct2_sub_conv0_dw0.cpp",
        all_cores,
        WriterDataMovementConfig(writer_ct_args));

    auto compute_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_sub_conv0_dw0/device/kernels/compute/compute_ct2_sub_conv0_dw0.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct_args});

    auto cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t w0_addr = t.w0_mat.buffer()->address();
    const uint32_t w1_addr = t.w1_packed.buffer()->address();
    const uint32_t e_addr = t.e_sel.buffer()->address();
    const uint32_t pw0_w_addr = t.pw0_w.buffer()->address();
    const uint32_t pw0_b_addr = t.pw0_b.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();

    uint32_t row_idx = 0;
    for (uint32_t ci = 0; ci < cores.size(); ++ci) {
        const auto& core = cores[ci];
        const uint32_t rows = core_group_1.contains(core) ? rows_g1 : rows_g2;
        uint32_t n_strips = 0;
        uint32_t b0 = 0, h0_s = 0, h0_n = 0;
        uint32_t b1 = 0, h1_s = 0, h1_n = 0;
        if (rows > 0) {
            b0 = row_idx / H2;
            h0_s = row_idx % H2;
            h0_n = std::min(rows, H2 - h0_s);
            const uint32_t rem = rows - h0_n;
            if (rem > 0) {
                n_strips = 2;
                b1 = b0 + 1;
                h1_s = 0;
                h1_n = rem;
            } else {
                n_strips = 1;
            }
        }
        const uint32_t is_sender = (ci == (cores.size() - 1u)) ? 1u : 0u;
        SetRuntimeArgs(
            program, reader_id, core,
            {x_addr, len_addr, w0_addr, w1_addr, e_addr, pw0_w_addr, pw0_b_addr,
             n_strips, b0, h0_s, h0_n, b1, h1_s, h1_n, is_sender});
        SetRuntimeArgs(
            program, writer_id, core,
            {out_addr, len_addr, n_strips, b0, h0_s, h0_n, b1, h1_s, h1_n});
        SetRuntimeArgs(program, compute_id, core, {n_strips, h0_n, h1_n});
        row_idx += rows;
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

void Ct2SubConv0Dw0ProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2SubConv0Dw0Params& /*args*/,
    const Ct2SubConv0Dw0Inputs& t,
    Tensor& output) {
    auto& program = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t w0_addr = t.w0_mat.buffer()->address();
    const uint32_t w1_addr = t.w1_packed.buffer()->address();
    const uint32_t e_addr = t.e_sel.buffer()->address();
    const uint32_t pw0_w_addr = t.pw0_w.buffer()->address();
    const uint32_t pw0_b_addr = t.pw0_b.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();

    auto& reader_args_by_core = GetRuntimeArgs(program, sv.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, sv.writer_kernel_id);
    for (const auto& core : sv.cores) {
        auto& rargs = reader_args_by_core[core.x][core.y];
        rargs[0] = x_addr;
        rargs[1] = len_addr;
        rargs[2] = w0_addr;
        rargs[3] = w1_addr;
        rargs[4] = e_addr;
        rargs[5] = pw0_w_addr;
        rargs[6] = pw0_b_addr;
        auto& wargs = writer_args_by_core[core.x][core.y];
        wargs[0] = out_addr;
        wargs[1] = len_addr;
    }
}

}  // namespace ttnn::experimental::prim
