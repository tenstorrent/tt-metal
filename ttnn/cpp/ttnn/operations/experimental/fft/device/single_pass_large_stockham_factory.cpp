// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeStockhamFactory — PHASE 1 SCAFFOLDING (no-op).
//
// This file compiles and links but intentionally refuses to produce a
// program.  Wiring from fft.cpp dispatcher comes in Phase 2; the
// program-build (host + CBs + twiddle upload) comes in Phase 3; reader +
// writer + compute kernels come in Phases 4-5.
//
// See notes/04-single-pass-large.txt (TODO) for the running design doc.

#include "single_pass_large_stockham_factory.hpp"

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts SinglePassLargeStockhamFactory::create_program_artifacts(
    const FFTParams& /*operation_attributes*/,
    const FFTTensorArgs& /*tensor_args*/,
    std::tuple<ttnn::Tensor, ttnn::Tensor>& /*tensor_return_value*/) {
    TT_FATAL(
        false,
        "SinglePassLargeStockhamFactory: Phase 1 scaffolding only — no program has been built yet. "
        "This factory is not yet wired into the dispatcher; the two-pass path should have handled "
        "this call. If you see this, the dispatcher was hooked up prematurely.");
    // Unreachable; silences compiler warning about missing return.
    return {};
}

}  // namespace ttnn::experimental::prim
