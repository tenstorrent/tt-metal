// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/common/thread_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

// Attributes of the Quasar softmax, over the last dimension or (dim_h) over dim -2.
struct SoftmaxParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    bool dim_h = false;
    DeviceComputeKernelConfig compute_kernel_config;
    bool numeric_stable = true;
    bool fast_and_approximate_mode = false;
    ThreadPlan threads;
};

struct SoftmaxInputs {
    Tensor input;
};

}  // namespace ttnn::prim::qsr
