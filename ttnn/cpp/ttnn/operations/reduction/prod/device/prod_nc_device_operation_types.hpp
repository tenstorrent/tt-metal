// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct ProdNcParams {
    int64_t dim;
    DeviceComputeKernelConfig compute_kernel_config;
    // Selects the FPU path; the default multiplies on the SFPU.
    bool fast_and_approximate_mode = false;
};

struct ProdNcInputs {
    Tensor input;
    Tensor output;  // Note: output is passed as input (inplace pattern)
};

}  // namespace ttnn::prim
