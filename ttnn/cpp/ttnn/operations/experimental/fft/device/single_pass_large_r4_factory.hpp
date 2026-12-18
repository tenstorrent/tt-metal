// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeR4Factory — Metal 2.0 ProgramSpec factory for the
// radix-4 fused-r2 Stockham FFT path (Phase 2e).
//
// Signature matches SinglePassLargeStockhamFactory so it can slot into
// FFTDeviceOperation::select_program_factory() as a sibling variant.
// Takes the same FFTParams + FFTTensorArgs; the r4-specific twiddle
// tensors are built inside create_program_artifacts via
// fft_stockham::get_cached_radix4_plan — the caller does not need to
// supply them, and the r2 twiddles in FFTTensorArgs are ignored.
//
// Scope v1 (this commit):
//   - Forward FFT only
//   - fp32 complex input
//   - N == 4096 only (matches spl_r4_reader static_assert)
//   - NUM_TILES == 4 only
//
// Opt-in: see fft_device_operation.cpp — selects this factory when
// FFTParams.large_single_pass && env TT_FFT_USE_R4=1 && N==4096.

#pragma once

#include <tuple>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "fft_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct SinglePassLargeR4Factory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const FFTParams& operation_attributes,
        const FFTTensorArgs& tensor_args,
        std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
