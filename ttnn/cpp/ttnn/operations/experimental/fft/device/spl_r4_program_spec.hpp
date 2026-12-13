// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_r4_program_spec.hpp — ProgramSpec names for the radix-4 fused-r2
// Stockham FFT compute kernel (Phase 2e).
//
// Why a parallel file instead of extending spl_program_spec.hpp:
//   The radix-2 path is proven and shipping in Phase 2c.  Keeping the
//   r4 names in a separate namespace / file lets us A/B compare on WH
//   and roll back trivially if r4 underperforms.
//
// CB BUDGET (hard cap: NUM_DFBS=32 on WH):
//
//   Inputs from reader  (single-slot each):
//     X0_R, X0_I, X1_R, X1_I, X2_R, X2_I, X3_R, X3_I            = 8
//     W_HALF_R, W_HALF_I, W_QUARTER_R, W_QUARTER_I,
//     W_Q_NJ_R, W_Q_NJ_I                                         = 6
//
//   Outputs to reader (multi-slot, 4 tiles each — reader gathers 4
//   output tiles per butterfly in one go via default pack_tile<false>
//   auto-advance semantics):
//     Y_OUT_R, Y_OUT_I                                           = 2
//
//   Compute-local scratch (single-slot each):
//     A1_R, A1_I, B1_R, B1_I, C1_R, C1_I, D1_R, D1_I             = 8
//     TW_R, TW_I       (cmul output, reused for bw/dw/c1w/d1w)   = 2
//     TMP_R, TMP_I     (cmul internal scratch)                   = 2
//
//   System:
//     STATE_R, STATE_I (double-buffered row holder)              = 2
//     SYNC                                                        = 1
//
//   TOTAL: 31  (vs cap 32)
//
// Butterfly consumes/produces per iteration:
//   Reader push : 8 (X0..X3 r+i) + 6 (3 twiddles r+i)              = 14 tiles pushed
//   Reader wait : 8 (Y0..Y3 r+i via Y_OUT multi-slot)              = 2 waits of 4 slots
//   vs r2 per butterfly: 6 push + 4 wait  (and 2x stage count for same N)

#pragma once

#include <cstdint>

#include <tt-metalium/experimental/metal2_host_api/compute_hardware_config.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

namespace ttnn::experimental::prim::spl_r4_spec {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

inline constexpr uint32_t kTileElems = 1024u;
inline constexpr uint32_t kTileBytesFp32 = 4096u;
inline constexpr uint32_t kMaxInTileR4Stages = 5u;  // log4(kTileElems) = 5

inline const KernelSpecName READER{"spl_r4_reader"};
inline const KernelSpecName WRITER{"spl_r4_writer"};
inline const KernelSpecName COMPUTE{"spl_r4_compute"};

inline const TensorParamName IN_R{"in_real"};
inline const TensorParamName IN_I{"in_imag"};
inline const TensorParamName OUT_R{"out_real"};
inline const TensorParamName OUT_I{"out_imag"};
// 3 twiddle components per r4 stage:
inline const TensorParamName W_HALF_R_T{"w_half_real"};
inline const TensorParamName W_HALF_I_T{"w_half_imag"};
inline const TensorParamName W_QUARTER_R_T{"w_quarter_real"};
inline const TensorParamName W_QUARTER_I_T{"w_quarter_imag"};
inline const TensorParamName W_Q_NJ_R_T{"w_q_nj_real"};
inline const TensorParamName W_Q_NJ_I_T{"w_q_nj_imag"};
// Optional r2 cleanup twiddle (used only when log2(N) is odd):
inline const TensorParamName R2_TW_R_T{"r2_tw_real"};
inline const TensorParamName R2_TW_I_T{"r2_tw_imag"};

inline const DFBSpecName STATE_R{"spl_r4_state_r"};
inline const DFBSpecName STATE_I{"spl_r4_state_i"};
inline const DFBSpecName X0_R{"spl_r4_x0_r"};
inline const DFBSpecName X0_I{"spl_r4_x0_i"};
inline const DFBSpecName X1_R{"spl_r4_x1_r"};
inline const DFBSpecName X1_I{"spl_r4_x1_i"};
inline const DFBSpecName X2_R{"spl_r4_x2_r"};
inline const DFBSpecName X2_I{"spl_r4_x2_i"};
inline const DFBSpecName X3_R{"spl_r4_x3_r"};
inline const DFBSpecName X3_I{"spl_r4_x3_i"};
inline const DFBSpecName W_HALF_R{"spl_r4_w_half_r"};
inline const DFBSpecName W_HALF_I{"spl_r4_w_half_i"};
inline const DFBSpecName W_QUARTER_R{"spl_r4_w_q_r"};
inline const DFBSpecName W_QUARTER_I{"spl_r4_w_q_i"};
inline const DFBSpecName W_Q_NJ_R{"spl_r4_w_qnj_r"};
inline const DFBSpecName W_Q_NJ_I{"spl_r4_w_qnj_i"};
inline const DFBSpecName Y_OUT_R{"spl_r4_y_r"};   // 4-slot CB
inline const DFBSpecName Y_OUT_I{"spl_r4_y_i"};   // 4-slot CB
inline const DFBSpecName A1_R{"spl_r4_a1_r"};
inline const DFBSpecName A1_I{"spl_r4_a1_i"};
inline const DFBSpecName B1_R{"spl_r4_b1_r"};
inline const DFBSpecName B1_I{"spl_r4_b1_i"};
inline const DFBSpecName C1_R{"spl_r4_c1_r"};
inline const DFBSpecName C1_I{"spl_r4_c1_i"};
inline const DFBSpecName D1_R{"spl_r4_d1_r"};
inline const DFBSpecName D1_I{"spl_r4_d1_i"};
inline const DFBSpecName TW_R{"spl_r4_tw_r"};
inline const DFBSpecName TW_I{"spl_r4_tw_i"};
inline const DFBSpecName TMP_R{"spl_r4_tmp_r"};
inline const DFBSpecName TMP_I{"spl_r4_tmp_i"};
inline const DFBSpecName SYNC{"spl_r4_sync"};

// Compute-side name mapping that the kernel will pull from `dfb::`:
//   dfb::x0_r / x0_i / ... / w_half_r / ... / a1_r / ... / tw_r / tmp_r / y_out_r
// (DFBSpecName <-> dfb:: identifier is wired by the ProgramSpec factory;
// the kernel uses the short names via `dfb::` namespacing.)

inline Group<DFBBinding> reader_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X0_R, .accessor_name = "x0_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X0_I, .accessor_name = "x0_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X1_R, .accessor_name = "x1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X1_I, .accessor_name = "x1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X2_R, .accessor_name = "x2_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X2_I, .accessor_name = "x2_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X3_R, .accessor_name = "x3_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X3_I, .accessor_name = "x3_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_HALF_R, .accessor_name = "w_half_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_HALF_I, .accessor_name = "w_half_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_QUARTER_R, .accessor_name = "w_quarter_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_QUARTER_I, .accessor_name = "w_quarter_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_Q_NJ_R, .accessor_name = "w_q_nj_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_Q_NJ_I, .accessor_name = "w_q_nj_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Y_OUT_R, .accessor_name = "y_out_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = Y_OUT_I, .accessor_name = "y_out_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = SYNC, .accessor_name = "sync", .endpoint_type = DFBEndpointType::PRODUCER},
    };
}

inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = SYNC, .accessor_name = "sync", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

inline Group<DFBBinding> compute_bindings() {
    // Compute consumes X0..X3 and 3 twiddles, produces Y_OUT, and uses
    // A1..D1 + TW + TMP as internal scratch (both producer and consumer).
    return Group<DFBBinding>{
        {.dfb_spec_name = X0_R, .accessor_name = "x0_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X0_I, .accessor_name = "x0_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X1_R, .accessor_name = "x1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X1_I, .accessor_name = "x1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X2_R, .accessor_name = "x2_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X2_I, .accessor_name = "x2_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X3_R, .accessor_name = "x3_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X3_I, .accessor_name = "x3_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_HALF_R, .accessor_name = "w_half_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_HALF_I, .accessor_name = "w_half_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_QUARTER_R, .accessor_name = "w_quarter_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_QUARTER_I, .accessor_name = "w_quarter_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_Q_NJ_R, .accessor_name = "w_q_nj_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = W_Q_NJ_I, .accessor_name = "w_q_nj_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = Y_OUT_R, .accessor_name = "y_out_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Y_OUT_I, .accessor_name = "y_out_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = A1_R, .accessor_name = "a1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = A1_R, .accessor_name = "a1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = A1_I, .accessor_name = "a1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = A1_I, .accessor_name = "a1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = B1_R, .accessor_name = "b1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = B1_R, .accessor_name = "b1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = B1_I, .accessor_name = "b1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = B1_I, .accessor_name = "b1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = C1_R, .accessor_name = "c1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = C1_R, .accessor_name = "c1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = C1_I, .accessor_name = "c1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = C1_I, .accessor_name = "c1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = D1_R, .accessor_name = "d1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = D1_R, .accessor_name = "d1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = D1_I, .accessor_name = "d1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = D1_I, .accessor_name = "d1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TW_R, .accessor_name = "tw_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TW_R, .accessor_name = "tw_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TW_I, .accessor_name = "tw_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TW_I, .accessor_name = "tw_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TMP_R, .accessor_name = "tmp_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TMP_R, .accessor_name = "tmp_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TMP_I, .accessor_name = "tmp_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TMP_I, .accessor_name = "tmp_i", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

inline KernelSpec make_compute(uint32_t log2_N, uint32_t num_tiles) {
    ComputeGen1Config gen1{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true};
    for (const auto& name : {X0_R, X0_I, X1_R, X1_I, X2_R, X2_I, X3_R, X3_I,
                             W_HALF_R, W_HALF_I, W_QUARTER_R, W_QUARTER_I,
                             W_Q_NJ_R, W_Q_NJ_I,
                             A1_R, A1_I, B1_R, B1_I, C1_R, C1_I, D1_R, D1_I,
                             TW_R, TW_I, TMP_R, TMP_I}) {
        gen1.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
    }
    ComputeHardwareConfig compute_hw = std::move(gen1);
    return KernelSpec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_r4_compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = compute_bindings(),
        .compile_time_args = {{"log2_N", log2_N}, {"num_tiles_per_row", num_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"batch_per_core"}},
        .hw_config = std::move(compute_hw)};
}

inline Group<DataflowBufferSpec> make_dataflow_buffers(uint32_t num_tiles) {
    const auto fp32 = [](const DFBSpecName& name, uint32_t entries, uint32_t bytes = kTileBytesFp32) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = bytes,
            .num_entries = entries,
            .data_format_metadata = tt::DataFormat::Float32};
    };
    const uint32_t row_bytes = num_tiles * kTileBytesFp32;
    return Group<DataflowBufferSpec>{
        fp32(STATE_R, 2, row_bytes),  // double-buffered
        fp32(STATE_I, 2, row_bytes),
        fp32(X0_R, 2), fp32(X0_I, 2),
        fp32(X1_R, 2), fp32(X1_I, 2),
        fp32(X2_R, 2), fp32(X2_I, 2),
        fp32(X3_R, 2), fp32(X3_I, 2),
        fp32(W_HALF_R, 2),    fp32(W_HALF_I, 2),
        fp32(W_QUARTER_R, 2), fp32(W_QUARTER_I, 2),
        fp32(W_Q_NJ_R, 2),    fp32(W_Q_NJ_I, 2),
        // Y_OUT is multi-slot: 4 tiles per butterfly, 2x for pipeline overlap = 8.
        fp32(Y_OUT_R, 8),
        fp32(Y_OUT_I, 8),
        fp32(A1_R, 2), fp32(A1_I, 2),
        fp32(B1_R, 2), fp32(B1_I, 2),
        fp32(C1_R, 2), fp32(C1_I, 2),
        fp32(D1_R, 2), fp32(D1_I, 2),
        fp32(TW_R, 2),  fp32(TW_I, 2),
        fp32(TMP_R, 2), fp32(TMP_I, 2),
        fp32(SYNC, 2, 16u),
    };
}

}  // namespace ttnn::experimental::prim::spl_r4_spec
