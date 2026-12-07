// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_l1_resident_program_factory.hpp"

#include <map>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ozaki_common.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

OzakiMatmulL1ResidentProgramFactory::cached_program_t OzakiMatmulL1ResidentProgramFactory::create(
    const OzakiMatmulParams& operation_attributes,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& a = tensor_args.input_tensor;
    const auto& b = tensor_args.weight_sliced_tensor;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool has_resid = tensor_args.residual_tensor.has_value();
    const bool has_gelu = (operation_attributes.activation == OzakiActivation::GELU);
    const bool bias_is_1row =
        has_bias &&
        (tensor_args.bias_tensor->logical_shape().rank() == 1 || tensor_args.bias_tensor->logical_shape()[-2] == 1);

    const auto batch_info = compute_broadcast_batch_info(a.logical_shape(), b.logical_shape());
    const uint32_t Mt = tt::div_up(a.logical_shape()[-2], TILE_HEIGHT);
    const uint32_t Kt = tt::div_up(a.logical_shape()[-1], TILE_WIDTH);
    const uint32_t Nt = tt::div_up(b.logical_shape()[-1], TILE_WIDTH);
    const uint32_t Mt_total = batch_info.total_batches * Mt;

    const uint32_t NA = operation_attributes.num_slices_a;
    const uint32_t NB = operation_attributes.num_slices_b;
    const auto pairs = make_ozaki_pairs(NA, NB, operation_attributes.max_bit_sum, kDefaultBitsA, kDefaultBitsB);
    const uint32_t P = static_cast<uint32_t>(pairs.size());

    const auto all_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const auto plan = plan_l1_resident_grid(
        Mt_total,
        Kt,
        Nt,
        NA,
        NB,
        P,
        has_bias,
        bias_is_1row,
        has_gelu,
        has_resid,
        static_cast<uint32_t>(all_cores.size()));

    TT_FATAL(plan.feasible, "OzakiMatmulL1ResidentProgramFactory selected for infeasible L1 plan");

    const uint32_t num_active = plan.row_groups * plan.ng;
    std::vector<CoreCoord> active_cores(all_cores.begin(), all_cores.begin() + num_active);
    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(active_cores.size());
    for (const auto& c : active_cores) {
        active_ranges.emplace_back(c, c);
    }
    CoreRangeSet active_core_set(active_ranges);

    // Circular buffers (same sizes on all active cores so cb_s has identical L1 address across row-group peers).
    const uint32_t fp32_tile = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile = tile_size(tt::DataFormat::Bfp8_b);

    auto make_cb = [&](uint32_t idx, uint32_t num_pages, uint32_t page_bytes, tt::DataFormat df) {
        CircularBufferConfig cfg(num_pages * page_bytes, {{idx, df}});
        cfg.set_page_size(idx, page_bytes);
        CreateCircularBuffer(program, active_core_set, cfg);
    };

    make_cb(0, 2 * plan.ks, fp32_tile, tt::DataFormat::Float32);                          // cb_a
    make_cb(1, NB * Kt * plan.nt_max, bf16_tile, tt::DataFormat::Float16_b);              // cb_w
    make_cb(2, (plan.use_ksplit ? 2u : 1u) * NA * Kt, bfp8_tile, tt::DataFormat::Bfp8_b); // cb_s
    make_cb(12, 4, bfp8_tile, tt::DataFormat::Bfp8_b);                                    // cb_q
    make_cb(16, 2 * plan.nt_max, fp32_tile, tt::DataFormat::Float32);                     // cb_o
    if (plan.use_ksplit) {
        make_cb(11, 2 * NA * plan.ks, bfp8_tile, tt::DataFormat::Bfp8_b);                 // cb_x
        CreateSemaphore(program, active_core_set, 0);  // sem 0: free_sem
        CreateSemaphore(program, active_core_set, 0);  // sem 1: data_sem
    }
    if (has_bias) {
        make_cb(3, plan.nt_max, fp32_tile, tt::DataFormat::Float32);                      // cb_b_raw
        if (bias_is_1row) {
            make_cb(4, plan.nt_max, fp32_tile, tt::DataFormat::Float32);                  // cb_b_bcast
        }
    }
    if (has_resid) {
        make_cb(10, 2 * plan.nt_max, fp32_tile, tt::DataFormat::Float32);                 // cb_re
    }

    std::map<std::string, std::string> defines = {
        {"HAS_BIAS", has_bias ? "1" : "0"},
        {"BIAS_IS_1ROW", bias_is_1row ? "1" : "0"},
        {"HAS_GELU", has_gelu ? "1" : "0"},
        {"HAS_RESID", has_resid ? "1" : "0"},
        {"USE_KSPLIT", plan.use_ksplit ? "1" : "0"},
        {"USE_LINOVL", plan.use_linovl ? "1" : "0"},
        {"LINOVL_NCH", std::to_string(plan.linovl_nch)},
    };

    // Reader kernel
    std::vector<uint32_t> reader_ct = {Kt, Nt, NA, NB, plan.ks};
    TensorAccessorArgs(*a.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*b.buffer()).append_to(reader_ct);
    if (has_bias) {
        TensorAccessorArgs(*tensor_args.bias_tensor->buffer()).append_to(reader_ct);
    }
    if (has_resid) {
        TensorAccessorArgs(*tensor_args.residual_tensor->buffer()).append_to(reader_ct);
    }
    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_l1_reader.cpp",
        active_core_set,
        ReaderDataMovementConfig(reader_ct, defines));

    // Writer kernel
    std::vector<uint32_t> writer_ct = {Kt, Nt, NA, plan.ks};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_ct);
    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_l1_writer.cpp",
        active_core_set,
        WriterDataMovementConfig(writer_ct, defines));

    // Compute kernel
    std::vector<uint32_t> compute_ct;
    compute_ct.reserve(4 + 64);
    compute_ct.push_back(Kt);
    compute_ct.push_back(P);
    compute_ct.push_back(NA);
    compute_ct.push_back(plan.ks);
    for (uint32_t p = 0; p < 32; ++p) {
        compute_ct.push_back(p < P ? pairs[p].a_idx : 0u);
    }
    for (uint32_t p = 0; p < 32; ++p) {
        compute_ct.push_back(p < P ? pairs[p].b_idx : 0u);
    }
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;   // cb_a
    unpack_to_dest_mode[3] = UnpackToDestMode::UnpackToDestFp32;   // cb_b_raw
    unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;   // cb_b_bcast
    unpack_to_dest_mode[10] = UnpackToDestMode::UnpackToDestFp32;  // cb_re

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_mm_l1_compute.cpp",
        active_core_set,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args = compute_ct,
            .defines = defines,
        });

    // Runtime arguments per core: group cores into `row_groups` groups of `ng` cores.
    const uint32_t a_addr = a.buffer()->address();
    const uint32_t b_addr = b.buffer()->address();
    const uint32_t bi_addr = has_bias ? tensor_args.bias_tensor->buffer()->address() : 0u;
    const uint32_t re_addr = has_resid ? tensor_args.residual_tensor->buffer()->address() : 0u;
    const uint32_t o_addr = output_tensor.buffer()->address();

    auto* device = a.device();

    uint32_t row_cursor = 0;
    const uint32_t base_rows = Mt_total / plan.row_groups;
    const uint32_t extra_rows = Mt_total % plan.row_groups;
    const uint32_t base_cols = Nt / plan.ng;
    const uint32_t extra_cols = Nt % plan.ng;

    for (uint32_t rg = 0; rg < plan.row_groups; ++rg) {
        const uint32_t nrows = base_rows + (rg < extra_rows ? 1u : 0u);
        const uint32_t row0 = row_cursor;
        row_cursor += nrows;

        // Precompute NoC physical coordinates of all `ng` cores in this row-group for KSPLIT.
        std::vector<uint32_t> group_phys_xy;
        group_phys_xy.reserve(2 * plan.ng);
        for (uint32_t m = 0; m < plan.ng; ++m) {
            const auto phys = device->worker_core_from_logical_core(active_cores[rg * plan.ng + m]);
            group_phys_xy.push_back(phys.x);
            group_phys_xy.push_back(phys.y);
        }

        uint32_t col_cursor = 0;
        for (uint32_t m = 0; m < plan.ng; ++m) {
            const uint32_t nt = base_cols + (m < extra_cols ? 1u : 0u);
            const uint32_t col0 = col_cursor;
            col_cursor += nt;

            const auto& core = active_cores[rg * plan.ng + m];

            std::vector<uint32_t> r_args = {a_addr, b_addr, bi_addr, re_addr, row0, nrows, col0, nt, m, plan.ng};
            r_args.insert(r_args.end(), group_phys_xy.begin(), group_phys_xy.end());
            SetRuntimeArgs(program, reader_kernel_id, core, r_args);

            std::vector<uint32_t> w_args = {o_addr, row0, nrows, col0, nt, m, plan.ng};
            w_args.insert(w_args.end(), group_phys_xy.begin(), group_phys_xy.end());
            SetRuntimeArgs(program, writer_kernel_id, core, w_args);

            SetRuntimeArgs(program, compute_kernel_id, core, {nrows, nt});
        }
    }

    return cached_program_t{
        std::move(program),
        shared_variables_t{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .active_cores = std::move(active_cores),
        }};
}

void OzakiMatmulL1ResidentProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiMatmulParams& /*operation_attributes*/,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;

    const uint32_t a_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t b_addr = tensor_args.weight_sliced_tensor.buffer()->address();
    const uint32_t bi_addr = tensor_args.bias_tensor.has_value() ? tensor_args.bias_tensor->buffer()->address() : 0u;
    const uint32_t re_addr =
        tensor_args.residual_tensor.has_value() ? tensor_args.residual_tensor->buffer()->address() : 0u;
    const uint32_t o_addr = output_tensor.buffer()->address();

    auto& reader_args_by_core = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.active_cores) {
        auto& r = reader_args_by_core[core.x][core.y];
        r[0] = a_addr;
        r[1] = b_addr;
        r[2] = bi_addr;
        r[3] = re_addr;
        writer_args_by_core[core.x][core.y][0] = o_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
