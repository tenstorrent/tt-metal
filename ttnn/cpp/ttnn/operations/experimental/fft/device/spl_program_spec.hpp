// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_program_spec.hpp — DataflowBuffer + KernelSpec names and helpers
// for the SinglePassLarge (SPL) Stockham FFT path.
//
// Kept separate from stockham_program_spec.hpp so the single-tile code
// path is untouched and the two can evolve independently.
//
// Phase 3c: minimal CB layout for identity passthrough
//   - state_r / state_i   (NUM_TILES per row, double-buffered)
//   - Reader pulls input tiles into state CBs
//   - Writer drains state CBs to output tiles
//   - Compute is a no-op
//
// Phase 5 will add twiddle CBs and the butterfly stages.

#pragma once

#include <cstdint>

#include <tt-metalium/experimental/metal2_host_api/compute_hardware_config.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>

namespace ttnn::experimental::prim::spl_spec {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

inline constexpr uint32_t kTileElems = 1024u;
inline constexpr uint32_t kTileBytesFp32 = 4096u;

inline const KernelSpecName READER{"spl_reader"};
inline const KernelSpecName WRITER{"spl_writer"};
inline const KernelSpecName COMPUTE{"spl_compute"};

inline const TensorParamName IN_R{"in_real"};
inline const TensorParamName IN_I{"in_imag"};
inline const TensorParamName OUT_R{"out_real"};
inline const TensorParamName OUT_I{"out_imag"};

inline const DFBSpecName STATE_R{"spl_state_r"};
inline const DFBSpecName STATE_I{"spl_state_i"};

// For N=2048, num_tiles=2; N=4096, num_tiles=4; N=8192, num_tiles=8.
// Double-buffered so reader can start the next batch row while writer is
// still draining the current one.
//
// Each "entry" in the CB is one 1024-element tile.  Reader pushes
// num_tiles_per_row entries per batch row, writer pops num_tiles_per_row.
inline Group<DataflowBufferSpec> make_dataflow_buffers(uint32_t num_tiles) {
    const auto fp32 = [](const DFBSpecName& name, uint32_t entries) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = kTileBytesFp32,
            .num_entries = entries,
            .data_format_metadata = tt::DataFormat::Float32};
    };
    return Group<DataflowBufferSpec>{
        fp32(STATE_R, num_tiles * 2u),  // double-buffered
        fp32(STATE_I, num_tiles * 2u),
    };
}

inline Group<DFBBinding> reader_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::PRODUCER},
    };
}

inline Group<DFBBinding> writer_bindings() {
    return Group<DFBBinding>{
        {.dfb_spec_name = STATE_R, .accessor_name = "state_r", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = STATE_I, .accessor_name = "state_i", .endpoint_type = DFBEndpointType::CONSUMER},
    };
}

// Phase 3c compute kernel: empty body, but we still need a KernelSpec
// to register it with the ProgramSpec.  Phase 5 will replace the kernel
// body with the real butterfly code and add TWIDDLE_R/TWIDDLE_I CBs.
inline KernelSpec make_compute(uint32_t log2_N) {
    ComputeGen1Config gen1{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true};
    ComputeHardwareConfig compute_hw = std::move(gen1);
    return KernelSpec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {},  // Phase 3c: compute touches no CBs (no-op).
        .compile_time_args = {{"log2_N", log2_N}},
        .runtime_arg_schema = {.runtime_arg_names = {"batch_per_core"}},
        .hw_config = std::move(compute_hw)};
}

}  // namespace ttnn::experimental::prim::spl_spec
