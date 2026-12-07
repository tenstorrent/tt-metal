// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>
#include <tt_stl/assert.hpp>

namespace ttml::core::distributed {

// Which kernels run ring attention's backward.
//
// TwoPass: ring_sdpa_bw, a dQ pass and a dK/dV pass that each recompute the scores, with bf16 per-step grads the
// host upcasts and adds. Under zig-zag: two calls a step (the cross block, then the ZigZag chunk).
//
// Cyclic: ring_cyclic_sdpa_bw, one fused kernel over the cyclic schedule. A step is one launch on every chip (both
// zig-zag pairs together), adding into the FP32 accumulators on device, and K/V and dK/dV shift as whole tensors.
enum class CpBackwardKernel : uint8_t { TwoPass = 0, Cyclic = 1 };

inline CpBackwardKernel read_cp_backward_kernel(std::string_view name) {
    if (name == "two_pass") {
        return CpBackwardKernel::TwoPass;
    }
    if (name == "cyclic") {
        return CpBackwardKernel::Cyclic;
    }
    TT_THROW("Unknown CP backward kernel '{}', expected 'two_pass' or 'cyclic'", name);
}

}  // namespace ttml::core::distributed
