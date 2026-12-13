// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <stdexcept>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_mm {

// What the caller chose and the public entry resolved, as scalars. The compute settings are the caller's
// ComputeConfigDescriptor (or default_compute_kernel_config(): HiFi4, exact math, fp32 DEST, half-sync DEST)
// unpacked field by field. fp32_dest_acc_en is checked true by validation and the kernel always runs fp32 DEST,
// so it is not an attribute. Every attribute changes the program, so the op keeps the default program hash
// (attributes + tensor specs): the plan is a pure function of these, the tensor specs and the device grid.
// The output's activation, applied to the product (+ bias) before its single rounding (the epilogue): gelu as torch's
// erf form, gelu_tanh as torch's approximate='tanh', silu, relu. The values are the kernels' compute_ct::ACTIVATION.
enum class AtenMmActivation : uint32_t { NONE = 0, GELU = 1, GELU_TANH = 2, SILU = 3, RELU = 4 };

struct AtenMmParams {
    bool transpose_a = false;
    bool transpose_b = false;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool math_approx_mode = false;
    bool dst_full_sync_en = false;
    AtenMmActivation activation = AtenMmActivation::NONE;
};

struct AtenMmInputs {
    const Tensor& a;
    const Tensor& b;
    // (N,) or (1, N) row bias of a's dtype, DRAM interleaved; absent: no bias.
    const std::optional<Tensor>& bias;
    // Preallocated output; must equal the spec the op would allocate. In place (sharing a's / b's / bias's
    // buffer) is refused.
    const std::optional<Tensor>& output;
    // The epilogue's residual: a tensor of the output's shape, a's dtype (bfloat16), TILE, DRAM interleaved, added to
    // the product (+ bias) before the activation; absent: none.
    const std::optional<Tensor>& residual;
};

// The one way the support contract refuses (SUPPORTED: dtype, layout). EXCLUSIONS is empty in the Python, so there
// is no ExcludedCell. Contract violations (shapes, devices, memory configs, fp32_dest_acc_en=False) are
// std::invalid_argument (Python ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_mm
