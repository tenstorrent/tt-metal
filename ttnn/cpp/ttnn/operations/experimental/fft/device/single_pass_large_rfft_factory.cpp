// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeRfftFactory — PHASE 2a scaffolding STUB.
//
// The actual factory implementation comes in Phase 2b (after the writer
// unscramble kernel is written).  For now, this file exists so:
//   1. The symbol `SinglePassLargeRfftFactory::create_program_artifacts`
//      is defined and the build succeeds.
//   2. CMake picks up the new file and the companion files
    10|//      (spl_rfft_program_spec.hpp, spl_reader_rfft.cpp) are JIT-discoverable.
//   3. A caller that accidentally wires up rfft dispatch before Phase 2b
//      is complete gets a clear error instead of a crash.
//
// Nothing in the codebase dispatches to this factory yet; it is
// unreachable until Phase 2c wires up ttnn.experimental.rfft.

#include "single_pass_large_rfft_factory.hpp"

#include <tt-metalium/assert.hpp>
    20|
namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts SinglePassLargeRfftFactory::create_program_artifacts(
    const FFTParams& operation_attributes,
    const FFTTensorArgs& tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value) {
    (void)operation_attributes;
    (void)tensor_args;
    (void)tensor_return_value;
    30|    TT_FATAL(
        false,
        "SinglePassLargeRfftFactory: Phase 2a scaffolding only — this factory is not yet "
        "wired up to a dispatch path.  Routing to rfft comes in Phase 2c.  If you hit this, "
        "something in fft.cpp / fft_device_operation.cpp is prematurely invoking the rfft "
        "factory.");
    __builtin_unreachable();
}

}  // namespace ttnn::experimental::prim
