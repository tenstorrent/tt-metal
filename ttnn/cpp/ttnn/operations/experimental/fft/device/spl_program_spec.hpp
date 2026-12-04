// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_program_spec.hpp — DataflowBuffer + KernelSpec names and helpers
// for the SinglePassLarge (SPL) Stockham FFT path.
//
// Kept separate from stockham_program_spec.hpp so the single-tile code
// path is untouched and the two can evolve independently.
//
// Phase 5a: in-tile stages only.  Each tile gets 10 Stockham stages
// (indices 0..9); cross-tile stages 10..log2_N-1 come in Phase 5b.
// Output per tile = FFT_1024(input tile), NOT the true N-point FFT
// of the full row.
//
// CB layout mirrors batch_fft_* but operates per-tile within a row:
//   STATE_R/I       : 1 slot per tile, holds current working tile
//   EVEN_R/I ODD_R/I: scatter targets for butterfly inputs
//   OUT0_R/I OUT1_R/I: butterfly outputs, gathered back into STATE
//   TWIDDLE_R/I     : stage s's twiddle tile (one per in-tile stage)
//   TW_ODD_R/I      : tw * odd (complex), temporary for the butterfly
//   TMP_R/I         : scratch for the complex-multiply decomposition
//   SYNC            : reader → writer handshake per output tile

#pragma once

#include <cstdint>

#include <tt-metalium/experimental/metal2_host_api/compute_hardware_config.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

namespace ttnn::experimental::prim::spl_spec {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

inline constexpr uint32_t kTileElems = 1024u;
inline constexpr uint32_t kTileBytesFp32 = 4096u;
inline constexpr uint32_t kTileBytesBf16 = 2048u;
inline constexpr uint32_t kMaxInTileStages = 10u;  // log2(kTileElems)

inline const KernelSpecName READER{"spl_reader"};
inline const KernelSpecName WRITER{"spl_writer"};
inline const KernelSpecName COMPUTE{"spl_compute"};

inline const TensorParamName IN_R{"in_real"};
inline const TensorParamName IN_I{"in_imag"};
inline const TensorParamName OUT_R{"out_real"};
inline const TensorParamName OUT_I{"out_imag"};
inline const TensorParamName TW_R{"tw_real"};
inline const TensorParamName TW_I{"tw_imag"};

inline const DFBSpecName STATE_R{"spl_state_r"};
inline const DFBSpecName STATE_I{"spl_state_i"};
inline const DFBSpecName EVEN_R{"spl_even_r"};
inline const DFBSpecName EVEN_I{"spl_even_i"};
inline const DFBSpecName ODD_R{"spl_odd_r"};
inline const DFBSpecName ODD_I{"spl_odd_i"};
inline const DFBSpecName OUT0_R{"spl_out0_r"};
inline const DFBSpecName OUT0_I{"spl_out0_i"};
inline const DFBSpecName OUT1_R{"spl_out1_r"};
inline const DFBSpecName OUT1_I{"spl_out1_i"};
inline const DFBSpecName TWIDDLE_R{"spl_twiddle_r"};
inline const DFBSpecName TWIDDLE_I{"spl_twiddle_i"};
inline const DFBSpecName TW_ODD_R{"spl_tw_odd_r"};
inline const DFBSpecName TW_ODD_I{"spl_tw_odd_i"};
inline const DFBSpecName TMP_R{"spl_tmp_r"};
inline const DFBSpecName TMP_I{"spl_tmp_i"};
inline const DFBSpecName SYNC{"spl_sync"};

// STATE holds the full row (NUM_TILES tiles) in one slot so cross-tile
// stages can access data from any tile without separate CB pops.  All
// other CBs are tile-sized (one butterfly pair at a time).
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
        fp32(STATE_R, 2, row_bytes),  // double-buffered for reader↔writer overlap
        fp32(STATE_I, 2, row_bytes),
        fp32(EVEN_R, 2),
        fp32(EVEN_I, 2),
        fp32(ODD_R, 2),
        fp32(ODD_I, 2),
        fp32(OUT0_R, 2),
        fp32(OUT0_I, 2),
        fp32(OUT1_R, 2),
        fp32(OUT1_I, 2),
        fp32(TWIDDLE_R, 2),
        fp32(TWIDDLE_I, 2),
        fp32(TW_ODD_R, 2),
        fp32(TW_ODD_I, 2),
        fp32(TMP_R, 2),
        fp32(TMP_I, 2),
        // SYNC retained for forward-compat but not used by Phase 5b.1 kernels.
        fp32(SYNC, 2, 16u),
    };
}

inline Group<DFBBinding> reader_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::PRODUCER},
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

inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = SYNC, .accessor_name = "sync", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

inline Group<DFBBinding> compute_bindings() {
    // Compute both PRODUCES and CONSUMES TW_ODD and TMP within the
    // butterfly / cmul pipeline, so both ends must be bound.  Metal 2.0
    // ProgramSpec validation rejects any CB without at least one
    // declared consumer (see apply_twiddles_shared.hpp for the same
    // pattern).
    return Group<DFBBinding>{
        {.dfb_spec_name = EVEN_R, .accessor_name = "even_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = EVEN_I, .accessor_name = "even_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = ODD_R, .accessor_name = "odd_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = ODD_I, .accessor_name = "odd_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TWIDDLE_R, .accessor_name = "twiddle_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TWIDDLE_I, .accessor_name = "twiddle_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = OUT0_R, .accessor_name = "out0_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUT0_I, .accessor_name = "out0_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUT1_R, .accessor_name = "out1_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = OUT1_I, .accessor_name = "out1_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TW_ODD_R, .accessor_name = "tw_odd_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TW_ODD_R, .accessor_name = "tw_odd_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TW_ODD_I, .accessor_name = "tw_odd_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TW_ODD_I, .accessor_name = "tw_odd_i", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TMP_R, .accessor_name = "tmp_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TMP_R, .accessor_name = "tmp_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = TMP_I, .accessor_name = "tmp_i", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = TMP_I, .accessor_name = "tmp_i", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

inline KernelSpec make_compute(uint32_t log2_N, uint32_t num_tiles, uint32_t use_subtile_sfpu = 0u) {
    ComputeGen1Config gen1{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true};
    // Match batch_fft_compute: unpack the per-stage CBs to DEST for the SFPU.
    for (const auto& name : {EVEN_R, EVEN_I, ODD_R, ODD_I, TWIDDLE_R, TWIDDLE_I, TW_ODD_R, TW_ODD_I, TMP_R, TMP_I}) {
        gen1.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
    }
    ComputeHardwareConfig compute_hw = std::move(gen1);
    return KernelSpec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = compute_bindings(),
        .compile_time_args =
            {{"log2_N", log2_N},
             {"num_tiles_per_row", num_tiles},
             {"use_subtile_sfpu", use_subtile_sfpu}},
        .runtime_arg_schema = {.runtime_arg_names = {"batch_per_core"}},
        .hw_config = std::move(compute_hw)};
}

}  // namespace ttnn::experimental::prim::spl_spec
