// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeRfftR4Factory — Phase 2f-D BH-only rfft-r4 factory.
//
// Combines:
//   - PASS A: r4 butterflies (from spl_r4_* kernels) with r2 cleanup for
//     odd LOG2_N_inner (N_logical=4096 → N_inner=2048 → LOG2_N=11 odd).
//   - PASS B: rfft unscramble (from spl_writer_rfft.cpp) — UNCHANGED writer.
//
// Scope v1 (Phase 2f-D):
//   - N_logical = 4096 only (N_inner=2048, NUM_TILES=2, HALF_TILES=1)
//   - BH only — CB count (~42) overflows WH's 32-slot limit (see notes/18)
//
// Expected end-to-end speedup over r2 rfft: ~1.25-1.4x (matches Phase 2f-A
// canary at N=2048 r2→r4).
//
// UNTESTED — first build will catch wiring errors.

#pragma once

#include <tuple>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "rfft_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct SinglePassLargeRfftR4Factory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const RfftParams& operation_attributes,
        const RfftTensorArgs& tensor_args,
        std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
