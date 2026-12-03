// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_rfft_program_spec.hpp — ProgramSpec names and helpers for the
// SinglePassLarge rfft path (real input, half-length inner FFT, scipy
// output layout).
//
// Builds on top of spl_program_spec.hpp — reuses STATE_R/I, EVEN/ODD,
// OUT0/1, TWIDDLE_R/I, TW_ODD_R/I, TMP_R/I, SYNC — and adds:
//
//   STAGING_RFFT         : holds the raw real row (2N_inner · 4 B per core)
//   OUTER_TW_R/I         : outer unscramble twiddles W^k = exp(-2πik/N_logical)
//                          — one tile worth (N_inner elements) per core,
//                          reused across all batch rows handled by that core
//
// Tensor parameter names:
//   IN_REAL              : (B, N_logical) real fp32 ROW_MAJOR, user input
//   OUT_R, OUT_I         : (B, N_inner) fp32 ROW_MAJOR, scipy layout
//   TW_R, TW_I           : inner SPL twiddles (same as SPL — shape
//                          (log2_N_inner × TILES_PER_STAGE_inner, 1024))
//   OUTER_TW_R/I         : outer rfft twiddles, shape (N_inner,) fp32
//
// Kept separate from spl_program_spec.hpp so the complex SPL path stays
// untouched and the two can evolve independently.

#pragma once

#include <cstdint>

#include <tt-metalium/experimental/metal2_host_api/compute_hardware_config.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

#include "spl_program_spec.hpp"

namespace ttnn::experimental::prim::spl_rfft_spec {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

// Reuse SPL tile constants.
using spl_spec::kTileElems;
using spl_spec::kTileBytesFp32;
using spl_spec::kMaxInTileStages;

// ── Kernel names (distinct from SPL so JIT cache doesn't collide) ──
inline const KernelSpecName READER{"spl_rfft_reader"};
inline const KernelSpecName WRITER{"spl_rfft_writer"};
inline const KernelSpecName COMPUTE{"spl_rfft_compute"};

// ── Tensor parameter names ─────────────────────────────────────────
inline const TensorParamName IN_REAL{"rfft_in_real"};
inline const TensorParamName OUT_R{"rfft_out_real"};
inline const TensorParamName OUT_I{"rfft_out_imag"};
inline const TensorParamName TW_R{"rfft_tw_real"};       // inner SPL twiddles
inline const TensorParamName TW_I{"rfft_tw_imag"};
inline const TensorParamName OUTER_TW_R{"rfft_outer_tw_real"};  // outer unscramble twiddles
inline const TensorParamName OUTER_TW_I{"rfft_outer_tw_imag"};

// ── DataflowBuffer names ───────────────────────────────────────────
// Reuse the SPL names for the shared CBs so the kernel code can use
// the same dfb::state_r / dfb::even_r / etc. identifiers.  Add our own
// for the rfft-specific staging CB.
using spl_spec::STATE_R;
using spl_spec::STATE_I;
using spl_spec::EVEN_R;
using spl_spec::EVEN_I;
using spl_spec::ODD_R;
using spl_spec::ODD_I;
using spl_spec::OUT0_R;
using spl_spec::OUT0_I;
using spl_spec::OUT1_R;
using spl_spec::OUT1_I;
using spl_spec::TWIDDLE_R;
using spl_spec::TWIDDLE_I;
using spl_spec::TW_ODD_R;
using spl_spec::TW_ODD_I;
using spl_spec::TMP_R;
using spl_spec::TMP_I;
using spl_spec::SYNC;

// rfft-specific additions.
inline const DFBSpecName STAGING_RFFT{"rfft_staging"};           // raw real row, 2N_inner · 4 B
inline const DFBSpecName OUTER_TW_R_CB{"rfft_outer_tw_r_cb"};    // outer twiddles (N_inner fp32)
inline const DFBSpecName OUTER_TW_I_CB{"rfft_outer_tw_i_cb"};

// STAGING holds the full raw real row (2 · N_inner · 4 B).  STATE still
// holds N_inner tiles after pack.  OUTER_TW CBs hold one tile of outer
// unscramble twiddles each (N_inner fp32 = num_tiles_inner · 4 KB).
//
// num_tiles refers to the INNER FFT (N_inner / 1024):
//   N_logical = 2048 → N_inner = 1024 → num_tiles = 1
//   N_logical = 4096 → N_inner = 2048 → num_tiles = 2
//   N_logical = 8192 → N_inner = 4096 → num_tiles = 4
inline Group<DataflowBufferSpec> make_dataflow_buffers(uint32_t num_tiles) {
    // Start with the full SPL set (reusing all shared CBs unchanged).
    auto buffers = spl_spec::make_dataflow_buffers(num_tiles);

    const auto fp32 = [](const DFBSpecName& name, uint32_t entries, uint32_t bytes) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = bytes,
            .num_entries = entries,
            .data_format_metadata = tt::DataFormat::Float32};
    };
    const uint32_t raw_row_bytes = 2u * num_tiles * kTileBytesFp32;
    const uint32_t outer_tw_bytes = num_tiles * kTileBytesFp32;

    // Append rfft-specific CBs.
    buffers.push_back(fp32(STAGING_RFFT, 1, raw_row_bytes));
    buffers.push_back(fp32(OUTER_TW_R_CB, 1, outer_tw_bytes));
    buffers.push_back(fp32(OUTER_TW_I_CB, 1, outer_tw_bytes));

    return buffers;
}

// Reader bindings — producer of STATE and STAGING; consumer of OUT0/1
// (unchanged from SPL except: no IN_I tensor, STAGING is new).
inline Group<DFBBinding> reader_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STAGING_RFFT, .accessor_name = "staging", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STAGING_RFFT, .accessor_name = "staging", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = EVEN_R, .accessor_name = "even_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = EVEN_I, .accessor_name = "even_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = ODD_R, .accessor_name = "odd_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = ODD_I, .accessor_name = "odd_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUT0_R, .accessor_name = "out0_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUT0_I, .accessor_name = "out0_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUT1_R, .accessor_name = "out1_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUT1_I, .accessor_name = "out1_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TWIDDLE_R, .accessor_name = "tw_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TWIDDLE_I, .accessor_name = "tw_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = SYNC, .accessor_name = "sync", .endpoint_type = DFBEndpointType::PRODUCER},
    };
}

// Writer bindings — writer is both PRODUCER and CONSUMER of the OUTER_TW
// CBs because it DMA-reads them from DRAM at kernel start (producer) and
// then reads the values during the per-row unscramble loop (consumer).
// Same pattern the SPL reader uses for the inner TWIDDLE CBs.
inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUTER_TW_R_CB, .accessor_name = "outer_tw_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUTER_TW_I_CB, .accessor_name = "outer_tw_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUTER_TW_R_CB, .accessor_name = "outer_tw_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUTER_TW_I_CB, .accessor_name = "outer_tw_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = SYNC, .accessor_name = "sync", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

// Compute bindings — identical to SPL (inner FFT is unchanged).
inline Group<DFBBinding> compute_bindings() {
    return spl_spec::compute_bindings();
}

// Compute kernel spec — identical to SPL, reuses the same source file.
// We only change the kernel name so JIT cache is distinct.
inline KernelSpec make_compute(uint32_t log2_N_inner, uint32_t num_tiles_inner) {
    KernelSpec k = spl_spec::make_compute(log2_N_inner, num_tiles_inner);
    k.unique_id = COMPUTE;
    return k;
}

}  // namespace ttnn::experimental::prim::spl_rfft_spec
