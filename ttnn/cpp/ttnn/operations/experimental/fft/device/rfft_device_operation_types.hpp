// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Op-attributes + tensor-args types for the rfft (half-length real-input)
// device operation.  Kept separate from fft_device_operation_types.hpp so
// the existing complex-fft struct stays untouched and the two paths can
// evolve independently.

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "fft_device_operation_types.hpp"  // for FFTPrecision reuse

namespace ttnn::experimental::prim {

// Reuse FFTPrecision — identical semantics (precise = SFPU fp32).
struct RfftParams {
    FFTPrecision precision = FFTPrecision::Precise;
    // Future: bool inverse = false;   (irfft)
};

// Tensor inputs to the rfft device op.  Everything is required and
// resolved by ttnn::prim::rfft before launch:
//   - input_real         : (B, N_logical) fp32 ROW_MAJOR
//   - tw_real / tw_imag  : inner SPL twiddles, shape
//                          (log2_N_inner × TILES_PER_STAGE_inner, 1024)
//   - outer_tw_real/imag : outer unscramble twiddles, shape
//                          (num_tiles_inner, 1024) — W[k] = exp(-2πik/N_logical)
struct RfftTensorArgs {
    Tensor input_real;
    Tensor tw_real;
    Tensor tw_imag;
    Tensor outer_tw_real;
    Tensor outer_tw_imag;
};

}  // namespace ttnn::experimental::prim
