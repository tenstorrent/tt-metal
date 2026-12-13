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
// PHASE 2c additions — compute-side SFPU unscramble:
//
//   Z_K_R/I, Z_MK_R/I    : writer builds from STATE (integer memcpy, NO FP
//                          on NCRISC).  Compute reads these tiles instead
//                          of STATE because Metal 2.0 Gen2 forbids
//                          multi-consumer per node.
//                            Z_K  holds Z[0..HALF-1]        (direct order)
//                            Z_MK holds Z[N-1..HALF+1]      (REVERSED so
//                              Z_MK[i] = Z[N-i], aligned with Z_K[i] on
//                              SFPU tile lanes).
//   UNSCR_K_R/I          : compute writes X[k] for k ∈ [0, HALF-1].
//   UNSCR_MK_R/I         : compute writes X[mk] for mk ∈ [HALF+1, N-1],
//                          in REVERSED layout (UNSCR_MK[i] = X[N-i]).
//                          Writer re-reverses in-place before DMA.
//   CONST_HALF           : all-0.5f tile, preloaded by reader ONCE per
//                          kernel lifetime; compute wait_front's but
//                          never pops.  Used for the 0.5× scale in the
//                          final X_k / X_mk SFPU multiplies.
//   INT_A_R/I, INT_D_R/I : compute-only scratch CBs for the A and D
//                          intermediates. These must NOT reuse TMP_R/I
//                          because the existing `cmul()` primitive
//                          clobbers TMP_R/I internally and we need to
//                          call cmul() with D as an input.  W·D goes
//                          into TW_ODD_R/I (already in base SPL,
//                          self-loop on compute, empty after the
//                          butterfly loop — saves 2 DFB slots).
//
// Sign of X_mk_i: compute produces +0.5·(A_i + WD_r) into UNSCR_MK_I and
// the writer flips the sign bit (uint32 XOR with 0x80000000) during the
// re-reversal pass.  This saves a dedicated CONST_NEG_HALF tile and is
// bit-exact for all finite IEEE-754 floats.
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

#include <algorithm>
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
// for the rfft-specific staging CB and the Phase 2c unscramble CBs.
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

// Phase 2c: writer → compute input tiles (built by writer via integer memcpy).
inline const DFBSpecName Z_K_R{"rfft_z_k_r"};     // Z[0..HALF-1] (direct)
inline const DFBSpecName Z_K_I{"rfft_z_k_i"};
inline const DFBSpecName Z_MK_R{"rfft_z_mk_r"};   // Z[N-i] reversed (Z_MK[i] = Z[N-i])
inline const DFBSpecName Z_MK_I{"rfft_z_mk_i"};

// Phase 2c: compute → writer unscramble outputs.
inline const DFBSpecName UNSCR_K_R{"rfft_unscr_k_r"};    // X[k] direct
inline const DFBSpecName UNSCR_K_I{"rfft_unscr_k_i"};
inline const DFBSpecName UNSCR_MK_R{"rfft_unscr_mk_r"};  // X[N-i] reversed
inline const DFBSpecName UNSCR_MK_I{"rfft_unscr_mk_i"};

// Phase 2c: compute-side constants preloaded by reader (1 tile each,
// lifetime-persistent — wait_front but never pop_front).
inline const DFBSpecName CONST_HALF{"rfft_const_half"};        // all-0.5f tile
// NOTE on dropped CBs (Gen1 32-slot limit — see commit history):
//   CONST_ZERO / CONST_NEG_HALF were dropped.  X_mk_i sign flip is now
//   done in the writer via uint32 sign-bit XOR during the re-reversal
//   pass (same cycle cost as the swap itself).
//   INT_WD_R/I were dropped — compute reuses TW_ODD_R/I (self-loop, empty
//   after the butterfly loop finishes) as scratch for the W·D product.

// Phase 2c: compute-only scratch (self-loop: compute is both PRODUCER and
// CONSUMER).  These avoid the TMP_R/I race inside cmul().
inline const DFBSpecName INT_A_R{"rfft_int_a_r"};
inline const DFBSpecName INT_A_I{"rfft_int_a_i"};
inline const DFBSpecName INT_D_R{"rfft_int_d_r"};
inline const DFBSpecName INT_D_I{"rfft_int_d_i"};
// INT_WD_R/I intentionally absent — compute reuses TW_ODD_R/I as scratch.

// STAGING holds the full raw real row (2 · N_inner · 4 B).  STATE still
// holds N_inner tiles after pack.  OUTER_TW CBs hold one tile of outer
// unscramble twiddles each (N_inner fp32 = num_tiles_inner · 4 KB).
//
// num_tiles refers to the INNER FFT (N_inner / 1024):
//   N_logical = 2048 → N_inner = 1024 → num_tiles = 1
//   N_logical = 4096 → N_inner = 2048 → num_tiles = 2
//   N_logical = 8192 → N_inner = 4096 → num_tiles = 4
//
// Phase 2c-2: Z_K/Z_MK/UNSCR CBs are sized as HALF_TILES single-tile
// entries (NOT 1 multi-tile entry), so reserve_back / wait_front /
// push_back / pop_front all operate unambiguously at the tile level —
// matches what LLK pack_tile / copy_tile expect for multi-tile I/O.
inline Group<DataflowBufferSpec> make_dataflow_buffers(uint32_t num_tiles) {
    // Start with the full SPL set (reusing all shared CBs unchanged).
    auto buffers = spl_spec::make_dataflow_buffers(num_tiles);

    // Filter out SYNC — the base SPL reader/writer use it for a start-of-row
    // handshake, but the rfft reader/writer have their own handshake via the
    // STATE/Z_K/UNSCR chain and don't reference dfb::sync.  Dropping it buys
    // back one of the 32 Gen1 slot limit.
    buffers.erase(
        std::remove_if(
            buffers.begin(),
            buffers.end(),
            [](const DataflowBufferSpec& s) { return s.unique_id == SYNC; }),
        buffers.end());

    const auto fp32 = [](const DFBSpecName& name, uint32_t entries, uint32_t bytes) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = bytes,
            .num_entries = entries,
            .data_format_metadata = tt::DataFormat::Float32};
    };
    const uint32_t raw_row_bytes = 2u * num_tiles * kTileBytesFp32;

    // Phase 2c-2 sizing: half_tiles always == num_tiles / 2.
    const uint32_t half_tiles = num_tiles / 2u;  // 1 for N=4096, 2 for N=8192

    // Append rfft-specific CBs.
    buffers.push_back(fp32(STAGING_RFFT, 1, raw_row_bytes));
    // OUTER_TW is loaded ONCE at kernel startup by the writer and read with
    // copy_tile(outer_tw_r, t, dst) for t ∈ [0, HALF_TILES-1] by compute
    // across many batch rows.  Same tile-level reasoning as Z_K/UNSCR: make
    // it HALF_TILES single-tile entries so all tiles are LLK-visible after
    // push_back.  (The outer-twiddle tensor on host has num_tiles_inner
    // pages; we only DMA the first HALF_TILES.  Tiles HALF..NUM_TILES-1 are
    // never used by the rfft formula.)
    buffers.push_back(fp32(OUTER_TW_R_CB, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(OUTER_TW_I_CB, half_tiles, kTileBytesFp32));

    // Phase 2c compute-input tiles: HALF_TILES single-tile entries.
    //
    // Why not "1 entry of HALF_TILES tiles"?  Metal 2.0 → LLK bridge is
    // inconsistent about whether reserve_back(1)/push_back(1) advances
    // by 1 entry or 1 LLK-tile on multi-tile-entry CBs.  DMA-driven CBs
    // (STATE) work via raw get_write_ptr() + byte-level fills and don't
    // care; but pack_tile / copy_tile go through the LLK tile-counter
    // path and need per-tile reserve/push.  Making the entry = 1 tile
    // sidesteps the ambiguity entirely.  The writer still does one big
    // DMA for Z_K (HALF_TILES tiles are contiguous across entries in L1)
    // and one scalar loop for Z_MK; just wrapped in reserve_back(HALF_TILES)
    // + push_back(HALF_TILES).
    buffers.push_back(fp32(Z_K_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_K_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_MK_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(Z_MK_I, half_tiles, kTileBytesFp32));

    // Phase 2c compute-output tiles: HALF_TILES single-tile entries.
    buffers.push_back(fp32(UNSCR_K_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_K_I, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_MK_R, half_tiles, kTileBytesFp32));
    buffers.push_back(fp32(UNSCR_MK_I, half_tiles, kTileBytesFp32));

    // Phase 2c constant tiles (1 tile each, persistent).
    buffers.push_back(fp32(CONST_HALF, 1, kTileBytesFp32));

    // Phase 2c scratch CBs (single-tile, compute self-loop).
    // WD_R/I live in TW_ODD_R/I (already in base SPL, empty after butterfly).
    buffers.push_back(fp32(INT_A_R, 1, kTileBytesFp32));
    buffers.push_back(fp32(INT_A_I, 1, kTileBytesFp32));
    buffers.push_back(fp32(INT_D_R, 1, kTileBytesFp32));
    buffers.push_back(fp32(INT_D_I, 1, kTileBytesFp32));

    return buffers;
}

// Reader bindings — producer of STATE, STAGING, CONST_HALF; consumer of
// OUT0/1 (unchanged from SPL except: no IN_I tensor, STAGING + CONST_HALF
// are new, SYNC is dropped).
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
        // SYNC not bound — rfft reader doesn't use it (handshake flows
        // through STATE/Z_K/UNSCR CBs instead), and dropping it frees one
        // of the 32 Gen1 slots.
        // Phase 2c: reader preloads CONST_HALF once (persistent).
        {.dfb_spec_name = CONST_HALF, .accessor_name = "const_half", .endpoint_type = DFBEndpointType::PRODUCER},
    };
}

// Writer bindings — Phase 2c:
//   - CONSUMER of STATE_R/I (for integer mirror-copy to Z_K/Z_MK + scalar
//     DC/Nyquist/HALF patches).
//   - PRODUCER of OUTER_TW (DMA-reads from DRAM at start) + self CONSUMER
//     for the compute-side read.
//   - PRODUCER of Z_K_R/I, Z_MK_R/I (writer builds, compute consumes).
//   - CONSUMER of UNSCR_K_R/I, UNSCR_MK_R/I (writer DMAs out).
inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUTER_TW_R_CB, .accessor_name = "outer_tw_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUTER_TW_I_CB, .accessor_name = "outer_tw_i", .endpoint_type = DFBEndpointType::PRODUCER},
        // SYNC not bound — see rfft reader_bindings for explanation.
        // Phase 2c: writer → compute input tiles.
        {.dfb_spec_name = Z_K_R, .accessor_name = "z_k_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_K_I, .accessor_name = "z_k_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_MK_R, .accessor_name = "z_mk_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = Z_MK_I, .accessor_name = "z_mk_i", .endpoint_type = DFBEndpointType::PRODUCER},
        // Phase 2c: compute → writer unscramble outputs.
        {.dfb_spec_name = UNSCR_K_R, .accessor_name = "unscr_k_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_K_I, .accessor_name = "unscr_k_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_MK_R, .accessor_name = "unscr_mk_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = UNSCR_MK_I, .accessor_name = "unscr_mk_i", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

// Compute bindings — base SPL (EVEN/ODD/TW/OUT/TW_ODD/TMP) plus Phase 2c:
//   - CONSUMER of Z_K_R/I, Z_MK_R/I, OUTER_TW_R/I, CONST_HALF
//   - PRODUCER of UNSCR_K_R/I, UNSCR_MK_R/I
//   - self (both PRODUCER + CONSUMER) of INT_A_R/I, INT_D_R/I
//     — same pattern as TW_ODD / TMP in spl_spec::compute_bindings().
//   - TW_ODD_R/I (from base SPL self-loop) is REUSED as scratch for the
//     W·D complex-mul output during the unscramble pass.
inline Group<DFBBinding> compute_bindings() {
    Group<DFBBinding> b = spl_spec::compute_bindings();

    // Phase 2c compute-input CBs.
    b.push_back({.dfb_spec_name = Z_K_R, .accessor_name = "z_k_r", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = Z_K_I, .accessor_name = "z_k_i", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = Z_MK_R, .accessor_name = "z_mk_r", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = Z_MK_I, .accessor_name = "z_mk_i", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = OUTER_TW_R_CB, .accessor_name = "outer_tw_r", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = OUTER_TW_I_CB, .accessor_name = "outer_tw_i", .endpoint_type = DFBEndpointType::CONSUMER});
    b.push_back({.dfb_spec_name = CONST_HALF, .accessor_name = "const_half", .endpoint_type = DFBEndpointType::CONSUMER});

    // Phase 2c compute-output CBs.
    b.push_back({.dfb_spec_name = UNSCR_K_R, .accessor_name = "unscr_k_r", .endpoint_type = DFBEndpointType::PRODUCER});
    b.push_back({.dfb_spec_name = UNSCR_K_I, .accessor_name = "unscr_k_i", .endpoint_type = DFBEndpointType::PRODUCER});
    b.push_back({.dfb_spec_name = UNSCR_MK_R, .accessor_name = "unscr_mk_r", .endpoint_type = DFBEndpointType::PRODUCER});
    b.push_back({.dfb_spec_name = UNSCR_MK_I, .accessor_name = "unscr_mk_i", .endpoint_type = DFBEndpointType::PRODUCER});

    // Phase 2c scratch CBs — self-loop (PRODUCER + CONSUMER on the same
    // compute kernel).  Same pattern as TW_ODD_R/I and TMP_R/I in SPL.
    // WD_R/I live in TW_ODD_R/I (already bound self-loop in base SPL).
    const DFBSpecName int_names[] = {INT_A_R, INT_A_I, INT_D_R, INT_D_I};
    const char* int_accessors[] = {"int_a_r", "int_a_i", "int_d_r", "int_d_i"};
    for (size_t i = 0; i < 4; ++i) {
        b.push_back({.dfb_spec_name = int_names[i], .accessor_name = int_accessors[i], .endpoint_type = DFBEndpointType::PRODUCER});
        b.push_back({.dfb_spec_name = int_names[i], .accessor_name = int_accessors[i], .endpoint_type = DFBEndpointType::CONSUMER});
    }
    return b;
}

// Compute kernel spec — Phase 2c uses a NEW source (spl_rfft_compute.cpp)
// that runs the inner butterfly loop AND the SFPU unscramble pass.  The
// inner butterfly code is copied from spl_compute.cpp verbatim.  A new
// compile-time arg `half_tiles` is added (= num_tiles_inner / 2).
//
// hw_config: extend the SPL unpack_modes with all Phase 2c CBs that the
// compute kernel reads via copy_tile — Z_K/Z_MK, OUTER_TW, CONST_HALF/ZERO,
// and the INT scratch CBs.  UNSCR outputs are packed via pack_tile and
// don't need unpack mode set.
inline KernelSpec make_compute(uint32_t log2_N_inner, uint32_t num_tiles_inner) {
    ComputeGen1Config gen1{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true};
    // Match spl_spec::make_compute for the butterfly CBs.
    for (const auto& name : {EVEN_R, EVEN_I, ODD_R, ODD_I, TWIDDLE_R, TWIDDLE_I,
                             TW_ODD_R, TW_ODD_I, TMP_R, TMP_I}) {
        gen1.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
    }
    // Phase 2c compute-input CBs (read via copy_tile in sfpu_binop_push).
    for (const auto& name : {Z_K_R, Z_K_I, Z_MK_R, Z_MK_I,
                             OUTER_TW_R_CB, OUTER_TW_I_CB,
                             CONST_HALF,
                             INT_A_R, INT_A_I, INT_D_R, INT_D_I}) {
        gen1.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
    }
    ComputeHardwareConfig compute_hw = std::move(gen1);

    const uint32_t half_tiles = num_tiles_inner / 2u;
    return KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_rfft_compute.cpp",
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

}  // namespace ttnn::experimental::prim::spl_rfft_spec
