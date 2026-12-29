// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_rfft_r4_program_spec.hpp — ProgramSpec names and helpers for the
// Phase 2f-C rfft-r4 BH path.
//
// Combines CBs from:
//   - spl_rfft_spec (PASS B: Z_K/Z_MK/UNSCR/OUTER_TW/CONST_HALF/INT_A/D)
//   - spl_r4_spec   (PASS A: X0..X3/W_HALF/W_QUARTER/W_Q_NJ/Y_OUT/A1..D1)
//   - base SPL      (STATE, STAGING, TW/TMP via PASS A, SYNC dropped)
//
// Target CB count: ~42, fits BH's 64-slot limit (overflows WH's 32 — hence
// this spec is BH-only).  See notes/18 for the CB budget argument.
//
// Status: UNTESTED — first build on BH will catch typos / naming mismatches.

#pragma once

#include <algorithm>
#include <cstdint>

#include <tt-metalium/workload/specification/compute_hardware_config.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "spl_program_spec.hpp"

namespace ttnn::experimental::prim::spl_rfft_r4_spec {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

// Reuse SPL tile constants.
using spl_spec::kTileElems;
using spl_spec::kTileBytesFp32;

// ── Kernel names (distinct namespace so JIT cache doesn't collide) ──
inline const KernelSpecName READER{"spl_rfft_r4_reader"};
inline const KernelSpecName WRITER{"spl_rfft_r4_writer"};
inline const KernelSpecName COMPUTE{"spl_rfft_r4_compute"};

// ── Tensor parameter names ──────────────────────────────────────────
inline const TensorParamName IN_REAL{"rfft_r4_in_real"};
inline const TensorParamName OUT_R{"rfft_r4_out_real"};
inline const TensorParamName OUT_I{"rfft_r4_out_imag"};
// r4 twiddles (3 per stage) for the inner complex FFT.
inline const TensorParamName W_HALF_R_T{"rfft_r4_w_half_real"};
inline const TensorParamName W_HALF_I_T{"rfft_r4_w_half_imag"};
inline const TensorParamName W_QUARTER_R_T{"rfft_r4_w_quarter_real"};
inline const TensorParamName W_QUARTER_I_T{"rfft_r4_w_quarter_imag"};
inline const TensorParamName W_Q_NJ_R_T{"rfft_r4_w_q_nj_real"};
inline const TensorParamName W_Q_NJ_I_T{"rfft_r4_w_q_nj_imag"};
// r2 cleanup twiddles (consumed only when inner LOG2_N is odd — N_inner=2048).
inline const TensorParamName R2_TW_R_T{"rfft_r4_r2_tw_real"};
inline const TensorParamName R2_TW_I_T{"rfft_r4_r2_tw_imag"};
// Outer rfft unscramble twiddles (W^k = exp(-2πik/N_logical)).
inline const TensorParamName OUTER_TW_R{"rfft_r4_outer_tw_real"};
inline const TensorParamName OUTER_TW_I{"rfft_r4_outer_tw_imag"};

// ── DataflowBuffer names (all unique, prefixed "spl_rfft_r4_") ──────
// State (reader writes, writer reads).
inline const DFBSpecName STATE_R{"spl_rfft_r4_state_r"};
inline const DFBSpecName STATE_I{"spl_rfft_r4_state_i"};
// Staging for raw real row pack.
inline const DFBSpecName STAGING_RFFT{"spl_rfft_r4_staging"};

// r4 butterfly inputs (reader produces, compute consumes).
inline const DFBSpecName X0_R{"spl_rfft_r4_x0_r"};
inline const DFBSpecName X0_I{"spl_rfft_r4_x0_i"};
inline const DFBSpecName X1_R{"spl_rfft_r4_x1_r"};
inline const DFBSpecName X1_I{"spl_rfft_r4_x1_i"};
inline const DFBSpecName X2_R{"spl_rfft_r4_x2_r"};
inline const DFBSpecName X2_I{"spl_rfft_r4_x2_i"};
inline const DFBSpecName X3_R{"spl_rfft_r4_x3_r"};
inline const DFBSpecName X3_I{"spl_rfft_r4_x3_i"};

// r4 butterfly twiddles (reader produces per-stage, compute consumes).
inline const DFBSpecName W_HALF_R{"spl_rfft_r4_w_half_r"};
inline const DFBSpecName W_HALF_I{"spl_rfft_r4_w_half_i"};
inline const DFBSpecName W_QUARTER_R{"spl_rfft_r4_w_quarter_r"};
inline const DFBSpecName W_QUARTER_I{"spl_rfft_r4_w_quarter_i"};
inline const DFBSpecName W_Q_NJ_R{"spl_rfft_r4_w_q_nj_r"};
inline const DFBSpecName W_Q_NJ_I{"spl_rfft_r4_w_q_nj_i"};

// r4 butterfly outputs (compute produces 4-slot per butterfly, reader gathers).
inline const DFBSpecName Y_OUT_R{"spl_rfft_r4_y_out_r"};
inline const DFBSpecName Y_OUT_I{"spl_rfft_r4_y_out_i"};

// r4 butterfly compute scratch.
inline const DFBSpecName A1_R{"spl_rfft_r4_a1_r"};
inline const DFBSpecName A1_I{"spl_rfft_r4_a1_i"};
inline const DFBSpecName B1_R{"spl_rfft_r4_b1_r"};
inline const DFBSpecName B1_I{"spl_rfft_r4_b1_i"};
inline const DFBSpecName C1_R{"spl_rfft_r4_c1_r"};
inline const DFBSpecName C1_I{"spl_rfft_r4_c1_i"};
inline const DFBSpecName D1_R{"spl_rfft_r4_d1_r"};
inline const DFBSpecName D1_I{"spl_rfft_r4_d1_i"};

// Shared scratch (compute self-loops; used by both PASS A r4 and PASS B unscramble).
inline const DFBSpecName TW_R{"spl_rfft_r4_tw_r"};
inline const DFBSpecName TW_I{"spl_rfft_r4_tw_i"};
inline const DFBSpecName TMP_R{"spl_rfft_r4_tmp_r"};
inline const DFBSpecName TMP_I{"spl_rfft_r4_tmp_i"};

// PASS B rfft CBs.
inline const DFBSpecName OUTER_TW_R_CB{"spl_rfft_r4_outer_tw_r_cb"};
inline const DFBSpecName OUTER_TW_I_CB{"spl_rfft_r4_outer_tw_i_cb"};
inline const DFBSpecName Z_K_R{"spl_rfft_r4_z_k_r"};
inline const DFBSpecName Z_K_I{"spl_rfft_r4_z_k_i"};
inline const DFBSpecName Z_MK_R{"spl_rfft_r4_z_mk_r"};
inline const DFBSpecName Z_MK_I{"spl_rfft_r4_z_mk_i"};
inline const DFBSpecName UNSCR_K_R{"spl_rfft_r4_unscr_k_r"};
inline const DFBSpecName UNSCR_K_I{"spl_rfft_r4_unscr_k_i"};
inline const DFBSpecName UNSCR_MK_R{"spl_rfft_r4_unscr_mk_r"};
inline const DFBSpecName UNSCR_MK_I{"spl_rfft_r4_unscr_mk_i"};
inline const DFBSpecName CONST_HALF{"spl_rfft_r4_const_half"};
inline const DFBSpecName INT_A_R{"spl_rfft_r4_int_a_r"};
inline const DFBSpecName INT_A_I{"spl_rfft_r4_int_a_i"};
inline const DFBSpecName INT_D_R{"spl_rfft_r4_int_d_r"};
inline const DFBSpecName INT_D_I{"spl_rfft_r4_int_d_i"};

// ── DataflowBuffer specs ────────────────────────────────────────────
// num_tiles refers to the INNER FFT (N_inner = N_logical / 2):
//   N_logical = 4096 → N_inner = 2048 → num_tiles = 2 → half_tiles = 1
// Phase 2f-C scope: num_tiles=2 only.
inline Group<DataflowBufferSpec> make_dataflow_buffers(uint32_t num_tiles) {
    const auto fp32 = [](const DFBSpecName& name, uint32_t entries, uint32_t bytes = kTileBytesFp32) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = bytes,
            .num_entries = entries,
            .data_format_metadata = tt::DataFormat::Float32};
    };

    const uint32_t row_bytes = num_tiles * kTileBytesFp32;
    const uint32_t raw_row_bytes = 2u * num_tiles * kTileBytesFp32;
    const uint32_t half_tiles = num_tiles / 2u;

    Group<DataflowBufferSpec> buffers;

    // STATE (double-buffered row holder).
    buffers.push_back(fp32(STATE_R, 2, row_bytes));
    buffers.push_back(fp32(STATE_I, 2, row_bytes));
    buffers.push_back(fp32(STAGING_RFFT, 1, raw_row_bytes));

    // r4 inputs (double-buffered).
    buffers.push_back(fp32(X0_R, 2)); buffers.push_back(fp32(X0_I, 2));
    buffers.push_back(fp32(X1_R, 2)); buffers.push_back(fp32(X1_I, 2));
    buffers.push_back(fp32(X2_R, 2)); buffers.push_back(fp32(X2_I, 2));
    buffers.push_back(fp32(X3_R, 2)); buffers.push_back(fp32(X3_I, 2));

    // r4 twiddles (double-buffered).
    buffers.push_back(fp32(W_HALF_R, 2));    buffers.push_back(fp32(W_HALF_I, 2));
    buffers.push_back(fp32(W_QUARTER_R, 2)); buffers.push_back(fp32(W_QUARTER_I, 2));
    buffers.push_back(fp32(W_Q_NJ_R, 2));    buffers.push_back(fp32(W_Q_NJ_I, 2));

    // Y_OUT: 4-slot per butterfly, 2x pipeline overlap = 8.  The r2 cleanup
    // also moves whole 4-slot groups (2 used), so every group is contiguous.
    buffers.push_back(fp32(Y_OUT_R, 8));
    buffers.push_back(fp32(Y_OUT_I, 8));

    // r4 compute scratch (double-buffered).
    buffers.push_back(fp32(A1_R, 2)); buffers.push_back(fp32(A1_I, 2));
    buffers.push_back(fp32(B1_R, 2)); buffers.push_back(fp32(B1_I, 2));
    buffers.push_back(fp32(C1_R, 2)); buffers.push_back(fp32(C1_I, 2));
    buffers.push_back(fp32(D1_R, 2)); buffers.push_back(fp32(D1_I, 2));

    // Shared scratch.
    buffers.push_back(fp32(TW_R, 2));  buffers.push_back(fp32(TW_I, 2));
    buffers.push_back(fp32(TMP_R, 2)); buffers.push_back(fp32(TMP_I, 2));

    // PASS B rfft CBs (half_tiles=1 for N_logical=4096).
    buffers.push_back(fp32(OUTER_TW_R_CB, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(OUTER_TW_I_CB, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_K_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_K_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_MK_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_MK_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_K_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_K_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_MK_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_MK_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(CONST_HALF, 1, kTileBytesFp32));
    buffers.push_back(fp32(INT_A_R, 2)); buffers.push_back(fp32(INT_A_I, 2));
    buffers.push_back(fp32(INT_D_R, 2)); buffers.push_back(fp32(INT_D_I, 2));

    return buffers;
}

// ── Bindings ────────────────────────────────────────────────────────

// Reader is a hybrid of spl_reader_rfft.cpp (raw row pack preamble) and
// spl_r4_reader.cpp (r4 scatter/gather + r2 cleanup).
// Produces: STATE, STAGING, X0..X3, W_*, CONST_HALF.
// Consumes: Y_OUT, STAGING (self-loop for pack).
inline Group<DFBBinding> reader_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R,      .accessor_name = "state_r",      .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STATE_I,      .accessor_name = "state_i",      .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STAGING_RFFT, .accessor_name = "staging",      .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STAGING_RFFT, .accessor_name = "staging",      .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = X0_R,         .accessor_name = "x0_r",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X0_I,         .accessor_name = "x0_i",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X1_R,         .accessor_name = "x1_r",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X1_I,         .accessor_name = "x1_i",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X2_R,         .accessor_name = "x2_r",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X2_I,         .accessor_name = "x2_i",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X3_R,         .accessor_name = "x3_r",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = X3_I,         .accessor_name = "x3_i",         .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_HALF_R,     .accessor_name = "w_half_r",     .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_HALF_I,     .accessor_name = "w_half_i",     .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_QUARTER_R,  .accessor_name = "w_quarter_r",  .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_QUARTER_I,  .accessor_name = "w_quarter_i",  .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_Q_NJ_R,     .accessor_name = "w_q_nj_r",     .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = W_Q_NJ_I,     .accessor_name = "w_q_nj_i",     .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Y_OUT_R,      .accessor_name = "y_out_r",      .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = Y_OUT_I,      .accessor_name = "y_out_i",      .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = CONST_HALF,   .accessor_name = "const_half",   .endpoint_type = DFBEndpointType::PRODUCER},
    };
}

// Writer is the EXISTING spl_writer_rfft.cpp — reads STATE, builds Z_K/Z_MK,
// consumes UNSCR_K/MK, DMAs output.  Unchanged from r2 rfft writer.
inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R,       .accessor_name = "state_r",     .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I,       .accessor_name = "state_i",     .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUTER_TW_R_CB, .accessor_name = "outer_tw_r",  .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUTER_TW_I_CB, .accessor_name = "outer_tw_i",  .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_K_R,         .accessor_name = "z_k_r",       .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_K_I,         .accessor_name = "z_k_i",       .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_MK_R,        .accessor_name = "z_mk_r",      .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_MK_I,        .accessor_name = "z_mk_i",      .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = UNSCR_K_R,     .accessor_name = "unscr_k_r",   .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_K_I,     .accessor_name = "unscr_k_i",   .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_MK_R,    .accessor_name = "unscr_mk_r",  .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_MK_I,    .accessor_name = "unscr_mk_i",  .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

// Compute consumes r4 butterfly inputs + PASS B inputs; produces r4 outputs,
// PASS B outputs; uses scratch self-loops.
inline Group<DFBBinding> compute_bindings() {
    Group<DFBBinding> b;

    // r4 PASS A consumers.
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {X0_R, "x0_r"}, {X0_I, "x0_i"}, {X1_R, "x1_r"}, {X1_I, "x1_i"},
        {X2_R, "x2_r"}, {X2_I, "x2_i"}, {X3_R, "x3_r"}, {X3_I, "x3_i"},
        {W_HALF_R, "w_half_r"}, {W_HALF_I, "w_half_i"},
        {W_QUARTER_R, "w_quarter_r"}, {W_QUARTER_I, "w_quarter_i"},
        {W_Q_NJ_R, "w_q_nj_r"},     {W_Q_NJ_I, "w_q_nj_i"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // r4 PASS A producer (Y_OUT).
    b.push_back({.dfb_spec_name = Y_OUT_R, .accessor_name = "y_out_r", .endpoint_type = DFBEndpointType::PRODUCER});
    b.push_back({.dfb_spec_name = Y_OUT_I, .accessor_name = "y_out_i", .endpoint_type = DFBEndpointType::PRODUCER});

    // r4 PASS A scratch (self-loops).
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {A1_R, "a1_r"}, {A1_I, "a1_i"}, {B1_R, "b1_r"}, {B1_I, "b1_i"},
        {C1_R, "c1_r"}, {C1_I, "c1_i"}, {D1_R, "d1_r"}, {D1_I, "d1_i"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::PRODUCER});
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // Shared scratch (TW/TMP — used by both PASS A and PASS B via cmul).
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {TW_R, "tw_r"}, {TW_I, "tw_i"}, {TMP_R, "tmp_r"}, {TMP_I, "tmp_i"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::PRODUCER});
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // PASS B consumers.
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {Z_K_R, "z_k_r"}, {Z_K_I, "z_k_i"}, {Z_MK_R, "z_mk_r"}, {Z_MK_I, "z_mk_i"},
        {OUTER_TW_R_CB, "outer_tw_r"}, {OUTER_TW_I_CB, "outer_tw_i"},
        {CONST_HALF, "const_half"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // PASS B producers.
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {UNSCR_K_R, "unscr_k_r"}, {UNSCR_K_I, "unscr_k_i"},
        {UNSCR_MK_R, "unscr_mk_r"}, {UNSCR_MK_I, "unscr_mk_i"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::PRODUCER});
    }

    // PASS B scratch (self-loops).
    for (const auto& [name, acc] : std::vector<std::pair<DFBSpecName, std::string>>{
        {INT_A_R, "int_a_r"}, {INT_A_I, "int_a_i"},
        {INT_D_R, "int_d_r"}, {INT_D_I, "int_d_i"},
    }) {
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::PRODUCER});
        b.push_back({.dfb_spec_name = name, .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    return b;
}

// Compute kernel spec.
inline KernelSpec make_compute(uint32_t log2_N_inner, uint32_t num_tiles_inner) {
    ComputeHardwareConfig gen1{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true};
    // All CBs read via copy_tile need UnpackToDest.
    for (const auto& name : {X0_R, X0_I, X1_R, X1_I, X2_R, X2_I, X3_R, X3_I,
                             W_HALF_R, W_HALF_I, W_QUARTER_R, W_QUARTER_I,
                             W_Q_NJ_R, W_Q_NJ_I,
                             A1_R, A1_I, B1_R, B1_I, C1_R, C1_I, D1_R, D1_I,
                             TW_R, TW_I, TMP_R, TMP_I,
                             Z_K_R, Z_K_I, Z_MK_R, Z_MK_I,
                             OUTER_TW_R_CB, OUTER_TW_I_CB,
                             CONST_HALF,
                             INT_A_R, INT_A_I, INT_D_R, INT_D_I}) {
        gen1.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
    }
    ComputeHardwareConfig compute_hw = std::move(gen1);

    const uint32_t half_tiles = num_tiles_inner / 2u;
    return KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_rfft_r4_compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = compute_bindings(),
        .compile_time_args =
            {{"log2_N", log2_N_inner},
             {"num_tiles_per_row", num_tiles_inner},
             {"half_tiles", half_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"batch_per_core"}},
        .hw_config = std::move(compute_hw),
    };
}

}  // namespace ttnn::experimental::prim::spl_rfft_r4_spec
