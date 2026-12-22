// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct ProdAllParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
    // Selects the FPU path; the default multiplies on the SFPU.
    bool fast_and_approximate_mode = false;
};

struct ProdAllInputs {
    Tensor input;
};

}  // namespace ttnn::prim
