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
    10|//
//   z[n] = x[2n] + i*x[2n+1]   (pack real into N/2 complex)
//   Z[k] = FFT_{N/2}(z)        (inner engine: existing SPL)
//   X[k] = unscramble(Z)       (half-length decomposition recovery)
//
// Expected end-to-end speedup over complex SPL: ~1.9-2.0x (Phase 1 prototype
// measured 1.02x at N=4096, 1.19x at N=8192 with host pack/unscramble;
// moving pack + unscramble onto device eliminates ~750-1100 us of per-call
// host round-trip overhead).
//
    20|// Scope v1 (initial PR):
//   - Forward rfft only (irfft is a separate follow-up)
//   - fp32 real input
//   - N_logical ∈ {2048, 4096, 8192}, pow-2 (inner N ∈ {1024, 2048, 4096})
//     NB: N_logical = 1024 is NOT covered here (would need single-tile batch
//     FFT as inner engine); users still call ttnn.experimental.fft for N≤1024.
//   - Batch B ≥ 16
//   - ROW_MAJOR
//
// Output shape convention (scipy RFFT): (B, N_logical/2) complex fp32.
//   output[0].re = X[0].re   (DC term, always real)
//   output[0].im = X[N_logical/2].re  (Nyquist, always real) — packed here
//   output[k]    = X[k]  for k ∈ [1, N_logical/2 − 1]
//
// This keeps the output tile-friendly (pow-2 shape).  Caller unpacks the DC
// and Nyquist slots trivially.  Full (B, N_logical/2 + 1) torch-style output
// would require non-pow-2 padding and is not supported in v1.
//
// Phase status (updated as work progresses):
//   Phase 1 (done):  Python prototype verified correctness (test_rfft_prototype.py)
    40|//   Phase 2a (this scaffold): reader pack kernel + program spec + factory stub
//   Phase 2b (next): writer unscramble kernel + outer twiddle table
//   Phase 2c (next): public ttnn.experimental.rfft op + nanobind binding
//
// Dispatch: NOT yet wired into ttnn.experimental.fft/rfft.  This factory
// currently throws TT_FATAL if invoked — it exists so the build system knows
// about the new files and the symbol is available for Phase 2b/c to wire up.

#pragma once

    50|#include <tuple>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "fft_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct SinglePassLargeRfftFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
    60|        const FFTParams& operation_attributes,
        const FFTTensorArgs& tensor_args,
        std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
