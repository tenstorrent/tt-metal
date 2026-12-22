// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "autograd/tensor.hpp"
#include "metal/common/glu/glu_activation.hpp"

namespace ttml::ops {

// Canonical SwiGLU: weights use LinearLayer convention [out_features, in_features].
// Composite forward (ttnn matmul + glu_forward), fused swiglu_elemwise_bw kernel
// for backward, in-place ops, 3 saved tensors. `activation` is SiLU gating by default, or swigluoai.
autograd::TensorPtr swiglu(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& w1,
    const autograd::TensorPtr& w2,
    const autograd::TensorPtr& w3,
    float dropout_prob = 0.0F,
    const metal::GluActivation& activation = {});

// h = act(gate, up) over whole tensors: ttnn's multiply with SiLU fused on `gate`, or ttml::metal's swigluoai op.
ttnn::Tensor glu_forward(const ttnn::Tensor& gate, const ttnn::Tensor& up, const metal::GluActivation& activation);

// Baseline composite SwiGLU path (matmul + silu + mul + matmul + dropout), SiLU only.
// Keep this only as a benchmark/reference baseline for A/B measurements.
// Production model paths should call fused `swiglu(...)`.
autograd::TensorPtr swiglu_composite(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& w1,
    const autograd::TensorPtr& w2,
    const autograd::TensorPtr& w3,
    float dropout_prob = 0.0F);

}  // namespace ttml::ops
