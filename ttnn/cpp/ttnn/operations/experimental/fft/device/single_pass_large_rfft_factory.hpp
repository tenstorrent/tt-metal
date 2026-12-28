// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeRfftFactory — Metal 2.0 ProgramSpec factory for the
// HALF-LENGTH rfft path built on top of the SPL Stockham kernel.
//
// Motivation: real-valued input (cryo-EM frames, audio, etc.) through the
// existing ttnn.experimental.fft(x_real) does a full COMPLEX FFT with a
// zero-imag tensor — half the work is wasted.  This factory implements the
// standard rfft trick:
//
//   z[n] = x[2n] + i*x[2n+1]   (pack real into N/2 complex, in reader)
//   Z[k] = FFT_{N/2}(z)        (inner engine: existing SPL compute)
//   X[k] = unscramble(Z)       (in writer, in-place within STATE)
//
// Expected end-to-end speedup over complex SPL: ~1.9-2.0x (Phase 1 prototype
// measured 1.02x at N=4096, 1.19x at N=8192 with host pack/unscramble;
// moving pack + unscramble onto device eliminates ~750-1100 us of per-call
// host round-trip overhead).
//
// Scope v1 (initial PR):
//   - Forward rfft only (irfft is a separate follow-up)
//   - fp32 real input
//   - N_logical ∈ {4096, 8192}, pow-2 (inner N ∈ {2048, 4096})
//     NB: N_logical ≤ 2048 is NOT covered here — the inner FFT would be at
//     N ≤ 1024 which uses the single-tile batch FFT engine, not SPL.  Users
//     still call ttnn.experimental.fft for N≤1024 or N=2048.
//   - Batch B ≥ 16
//   - ROW_MAJOR
//
// Output shape convention (scipy RFFT): (B, N_logical/2) complex fp32.
//   output[0].re = X[0].re             (DC term, always real)
//   output[0].im = X[N_logical/2].re   (Nyquist, always real — packed here)
//   output[k]    = X[k]  for k ∈ [1, N_logical/2 − 1]
//
// This keeps the output tile-friendly (pow-2 shape).  Caller unpacks the DC
// and Nyquist slots trivially.  Full (B, N_logical/2 + 1) torch-style output
// would require non-pow-2 padding and is not supported in v1.

#pragma once

#include <tuple>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "rfft_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct SinglePassLargeRfftFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const RfftParams& operation_attributes,
        const RfftTensorArgs& tensor_args,
        std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
