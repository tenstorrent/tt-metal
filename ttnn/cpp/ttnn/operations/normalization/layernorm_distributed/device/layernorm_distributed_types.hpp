// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::prim {

enum class LayerNormDistributedType { LAYERNORM, RMSNORM };

// packer_l1_acc is not forwarded to the kernels by these factories, so clear it (for the interleaved path only)
// before hashing to avoid duplicate program cache entries. Remove if a factory ever honors packer_l1_acc.
inline DeviceComputeKernelConfig without_unsupported_packer_l1_acc(DeviceComputeKernelConfig config) {
    config.packer_l1_acc = false;
    return config;
}

}  // namespace ttnn::prim
